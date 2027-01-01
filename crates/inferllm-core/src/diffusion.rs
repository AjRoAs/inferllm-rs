//! Models that write by diffusion, such as LLaDA and Dream: the answer starts as tokens that stand for nothing, all its
//! positions see each other, and at each step the model fills those that it is surest of.

use crate::{Model, Sampler, Tokenizer};
use forja::{DType, Device, Error, Result, Tensor};

/// Tokens of an answer if nobody says how many, as in LLaDA's own code.
pub const LENGTH: usize = 128;
/// Positions whose logits are in memory at once: each one takes a row as long as the vocabulary.
const ROWS: usize = 64;

/// What the model of a file needs to write so.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Masked {
    /// The token that stands for those to fill.
    pub mask: u32,
    /// The state of a position says which token goes in the next one, and not in its own.
    pub shift: bool,
}

impl Masked {
    /// An error if a text cannot be written so: with a grammar, with what needs to know the tokens before (penalties,
    /// Mirostat, a limit to thinking or log-probabilities), or after a prompt with [`Masked::mask`].
    pub fn check(&self, sampler: &Sampler, grammar: bool, prompt: &[u32]) -> Result<()> {
        if let Some(what) = sampler.looks_back().or(grammar.then_some("a grammar")) {
            return bad(format!("{what} cannot go with a model that writes by diffusion: it does not write in order"));
        }
        if prompt.contains(&self.mask) {
            return bad(format!("token {}, which stands for what has to be written, cannot be in the prompt", self.mask));
        }
        Ok(())
    }
}

/// Which positions a step fills first.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Order {
    /// Those whose token is the most likely.
    #[default]
    Confidence,
    /// Those whose probabilities have the least entropy.
    Entropy,
    /// Those whose two best tokens are the furthest apart.
    Margin,
    /// Any of them.
    Random,
    /// Any, and each position by itself, so that how many also changes.
    Independent,
}

/// How a model writes by diffusion.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Options {
    /// Times that the model runs at most, for all the blocks. By default as many as tokens: with fewer it is faster, and
    /// worse.
    pub steps: Option<usize>,
    /// Tokens of each block: one is filled before the next one starts. By default all go in one.
    pub block: Option<usize>,
    pub order: Order,
    /// Where the time of Dream's schedule ends, over 0 and below 1. By default every step fills as many tokens.
    pub eps: Option<f32>,
    /// Over 0, draws the positions with what `order` says over this, and does not take the best ones.
    pub order_temperature: f32,
    /// Over 0, moves away from what the model would write without the prompt (classifier-free guidance). Each step runs it
    /// twice.
    pub guidance: f32,
}

impl Options {
    pub fn check(&self) -> Result<()> {
        let why = match self {
            Options { steps: Some(0), .. } | Options { block: Some(0), .. } => "the steps and the tokens of a block must be 1 or more",
            Options { eps: Some(eps), .. } if !(*eps > 0.0 && *eps < 1.0) => "the end of the schedule must be between 0 and 1",
            o if ![o.order_temperature, o.guidance].iter().all(|v| v.is_finite() && *v >= 0.0) => {
                "the temperature of the order and the guidance must be 0 or more"
            }
            _ => return Ok(()),
        };
        bad(why)
    }
}

fn bad<T>(why: impl Into<String>) -> Result<T> {
    Err(Error::Format(why.into()))
}

/// An answer that is being written. Its tokens come in order, each one when all those before it are there.
pub struct Canvas {
    tokens: Vec<u32>,
    prompt: usize,
    /// Tokens that have been given, with the prompt.
    told: usize,
    /// Steps that have been done in the block where it is, and that block.
    done: usize,
    block: usize,
    sampler: Sampler,
    options: Options,
    how: Masked,
    /// What goes on the logits: what the sampler adds to some tokens, and never the one that stands for nothing.
    bias: Tensor,
}

impl Canvas {
    /// `prompt` and up to `max` tokens after it, as many as the context leaves. An error if the model does not write so, and
    /// where [`Masked::check`] gives one.
    pub fn new(model: &Model, sampler: &Sampler, prompt: &[u32], max: usize, options: &Options) -> Result<Canvas> {
        let Some(how) = model.config.diffusion else {
            return bad(format!("this model ({}) does not write by diffusion", model.config.arch));
        };
        options.check()?;
        let (context, vocabulary) = (model.config.context, model.vocabulary());
        if prompt.is_empty() || max == 0 {
            return bad("nothing to read or to generate");
        }
        if prompt.len() >= context {
            return bad(format!("the prompt has {} tokens and the context {context}", prompt.len()));
        }
        if let Some(id) = prompt.iter().chain([&how.mask]).find(|&&id| id as usize >= vocabulary) {
            return bad(format!("the model has no token {id}"));
        }
        how.check(sampler, false, prompt)?;
        let mut bias = vec![0.0; vocabulary];
        for (&id, &more) in &sampler.logit_bias {
            if let Some(b) = bias.get_mut(id as usize) {
                *b = more;
            }
        }
        bias[how.mask as usize] = f32::NEG_INFINITY;
        let mut sampler = sampler.clone();
        sampler.logit_bias.clear();
        (sampler.top_logprobs, sampler.chain_logprobs) = (Some(usize::MAX), true);
        let mut tokens = prompt.to_vec();
        tokens.resize(prompt.len().saturating_add(max).min(context), how.mask);
        let bias = Tensor::from_vec(bias, &[vocabulary], &Device::cpu());
        Ok(Canvas { tokens, prompt: prompt.len(), told: prompt.len(), done: 0, block: 0, sampler, options: options.clone(), how, bias })
    }

    /// The prompt and the answer, where those that are not filled yet are the token [`Masked::mask`].
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// Tokens of the prompt.
    pub fn prompt(&self) -> usize {
        self.prompt
    }

    /// Tokens of the answer that [`Canvas::step`] has given.
    pub fn told(&self) -> usize {
        self.told - self.prompt
    }

    pub fn is_over(&self) -> bool {
        self.told == self.tokens.len()
    }

    /// Runs the model once and returns the tokens that can be read now after those of before, often none.
    pub fn step(&mut self, model: &Model) -> Result<&[u32]> {
        let Some((blank, count)) = self.next() else { return Ok(&[]) };
        let picks = forja::no_grad(|| self.guess(model, &blank))?;
        // Those that are as sure go in the order of the text.
        let mut order: Vec<usize> = (0..blank.len()).collect();
        order.sort_by(|&a, &b| picks[b].1.total_cmp(&picks[a].1));
        for &i in &order[..count] {
            self.tokens[blank[i]] = picks[i].0;
        }
        let from = self.told;
        self.told += self.tokens[from..].iter().take_while(|&&t| t != self.how.mask).count();
        Ok(&self.tokens[from..self.told])
    }

    /// The positions to fill in the block where it is, and how many of them this step fills.
    fn next(&mut self) -> Option<(Vec<usize>, usize)> {
        let length = self.tokens.len() - self.prompt;
        let size = self.options.block.unwrap_or(length).min(length);
        let blocks = length.div_ceil(size);
        let all = self.options.steps.unwrap_or(length);
        while self.block < blocks {
            let from = self.prompt + self.block * size;
            let to = (from + size).min(self.tokens.len());
            let blank: Vec<usize> = (from..to).filter(|&i| self.tokens[i] == self.how.mask).collect();
            if blank.is_empty() {
                (self.block, self.done) = (self.block + 1, 0);
                continue;
            }
            let steps = (all / blocks + usize::from(self.block < all % blocks)).max(1);
            let (i, left) = (self.done, blank.len());
            self.done += 1;
            let part = match self.options.eps {
                _ if i + 1 >= steps => return Some((blank, left)),
                Some(eps) => 1.0 - time(i + 1, steps, eps) / time(i, steps, eps),
                None => ((to - from) / steps + usize::from(i < (to - from) % steps)) as f32 / left as f32,
            };
            let count = match (self.options.order, self.options.eps) {
                (Order::Independent, _) => (0..left).filter(|_| self.sampler.uniform() < part).count(),
                (_, Some(_)) => (left as f32 * part) as usize,
                (_, None) => ((to - from) / steps + usize::from(i < (to - from) % steps)).min(left),
            };
            // Without running the model for nothing.
            if count > 0 {
                return Some((blank, count));
            }
        }
        None
    }

    /// A token for each position of `blank`, and how soon it should be filled: more is before.
    fn guess(&mut self, model: &Model, blank: &[usize]) -> Result<Vec<(u32, f32)>> {
        let rows: Vec<u32> = blank.iter().map(|&i| (i - usize::from(self.how.shift)) as u32).collect();
        let states = model.states_at(&self.tokens, &rows)?;
        let blind = match self.options.guidance > 0.0 {
            true => {
                let mut tokens = self.tokens.clone();
                tokens[..self.prompt].fill(self.how.mask);
                Some(model.states_at(&tokens, &rows)?)
            }
            false => None,
        };
        let mut out = Vec::with_capacity(rows.len());
        for at in (0..rows.len()).step_by(ROWS) {
            let count = ROWS.min(rows.len() - at);
            let of = |states: &Tensor| model.output(&states.narrow(0, at, count)).to_dtype(DType::F32);
            let mut logits = of(&states);
            if let Some(blind) = &blind {
                let without = of(blind);
                logits = &without + &(&(&logits - &without) * (1.0 + self.options.guidance));
            }
            self.bias = self.bias.to_device(logits.device());
            let logits = &logits + &self.bias;
            if self.sampler.only_best() {
                self.best(&logits, &mut out);
            } else {
                let vocabulary = model.vocabulary();
                out.extend(logits.to_vec().chunks_exact(vocabulary).map(|row| self.draw(row)));
            }
        }
        let heat = self.options.order_temperature;
        if matches!(self.options.order, Order::Random | Order::Independent) {
            out.iter_mut().for_each(|x| x.1 = self.sampler.uniform());
        } else if heat > 0.0 {
            // The best ones with this noise are as drawn one by one without putting them back (Gumbel).
            out.iter_mut().for_each(|x| x.1 = x.1 / heat - (-self.sampler.uniform().max(f32::MIN_POSITIVE).ln()).ln());
        }
        Ok(out)
    }

    /// The best token of each row, without taking them all out of the device.
    fn best(&self, logits: &Tensor, out: &mut Vec<(u32, f32)>) {
        let p = logits.softmax(-1);
        let (values, ids) = p.topk(2, -1, true);
        let (values, ids) = (values.to_vec(), ids.to_dtype(DType::F32).to_vec());
        let sure = match self.options.order {
            Order::Entropy => (&p * &(&p + 1e-10).ln()).sum_axis(-1).to_vec(),
            Order::Margin => values.as_chunks().0.iter().map(|[a, b]| a - b).collect(),
            _ => values.iter().step_by(2).copied().collect(),
        };
        out.extend(ids.iter().step_by(2).map(|&id| id as u32).zip(sure));
    }

    fn draw(&mut self, logits: &[f32]) -> (u32, f32) {
        let (id, all) = self.sampler.sample_with(logits, &[], 0, None);
        let all = all.expect("it was asked for");
        let sure = match self.options.order {
            Order::Entropy => all.top.iter().map(|x| x.1.exp() * x.1).sum(),
            Order::Margin => all.top[0].1.exp() - all.top.get(1).map_or(0.0, |x| x.1.exp()),
            _ => all.logprob.exp(),
        };
        (id, sure)
    }
}

/// Time `i` of the `steps + 1` from 1 to `eps`, with the rounding of PyTorch's `linspace`: a token more or less in a step
/// depends on it.
fn time(i: usize, steps: usize, eps: f32) -> f32 {
    let step = (eps - 1.0) / steps as f32;
    if i < steps.div_ceil(2) { 1.0 + step * i as f32 } else { eps - step * (steps - i) as f32 }
}

/// [`generate_until`](crate::generate_until) for a model that writes by diffusion: `each` gets every token when all those
/// before it are there. It stops at a token that ends the text, without filling what is after it.
#[allow(clippy::too_many_arguments)]
pub fn diffuse(
    model: &Model,
    tokenizer: &Tokenizer,
    sampler: &Sampler,
    prompt: &[u32],
    max: usize,
    options: &Options,
    mut each: impl FnMut(u32) -> bool,
) -> Result<Vec<u32>> {
    let (mut canvas, mut out) = (Canvas::new(model, sampler, prompt, max, options)?, Vec::new());
    while !canvas.is_over() {
        for &id in canvas.step(model)? {
            if tokenizer.is_end(id) {
                return Ok(out);
            }
            out.push(id);
            if !each(id) {
                return Ok(out);
            }
        }
    }
    Ok(out)
}
