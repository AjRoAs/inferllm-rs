//! Choosing the next token from logits, on the host.

use crate::{Thinking, Tokenizer};
use forja::{Error, Result};
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

/// What a [`Sampler`] does by default, in order and by llama.cpp's names.
pub const CHAIN: [&str; 9] =
    ["penalties", "dry", "top_n_sigma", "top_k", "typ_p", "top_p", "min_p", "xtc", "temperature"];
/// The numbers that [`Sampler::set`] takes, by the names of llama.cpp's requests and of its command line.
pub const NUMBERS: [(&str, &str); 14] = [
    ("min_keep", "--min-keep"),
    ("top_n_sigma", "--top-nsigma"),
    ("typical_p", "--typical"),
    ("xtc_probability", "--xtc-probability"),
    ("xtc_threshold", "--xtc-threshold"),
    ("dynatemp_range", "--dynatemp-range"),
    ("dynatemp_exponent", "--dynatemp-exp"),
    ("dry_multiplier", "--dry-multiplier"),
    ("dry_base", "--dry-base"),
    ("dry_allowed_length", "--dry-allowed-length"),
    ("dry_penalty_last_n", "--dry-penalty-last-n"),
    ("mirostat", "--mirostat"),
    ("mirostat_tau", "--mirostat-ent"),
    ("mirostat_eta", "--mirostat-lr"),
];
/// The texts where [`Dry`] stops looking for repetitions.
pub const BREAKERS: [&str; 4] = ["\n", ":", "\"", "*"];
/// llama.cpp's limits: how many of them, their bytes, and the tokens of one after the first.
const MOST_BREAKERS: usize = 64;
const LONGEST_BREAKER: usize = 40;
const LONGEST_TAIL: usize = 20;

/// "Don't repeat yourself": lowers the tokens that would go on repeating what the text already says, more the
/// longer the repetition is.
#[derive(Clone, Debug)]
pub struct Dry {
    /// 0 turns it off.
    pub multiplier: f32,
    /// What each token of the repetition multiplies by.
    pub base: f32,
    /// Repetitions shorter than this are free.
    pub allowed: usize,
    /// How many of the last tokens of the text it sees, prompt included.
    pub last: usize,
    /// The tokens that can start a breaker, and those that have to follow each one.
    breakers: HashMap<u32, Vec<Vec<u32>>>,
}

impl Dry {
    fn active(&self) -> bool {
        self.multiplier != 0.0 && self.base >= 1.0 && self.last > 0
    }

    /// How much each token goes down after `text`.
    fn penalties(&self, text: &[u32]) -> Vec<(u32, f32)> {
        // From the last one backwards.
        let back: Vec<u32> = text.iter().rev().take(self.last).copied().collect();
        if !self.active() || back.len() <= self.allowed {
            return Vec::new();
        }
        // A repetition does not go through the last breaker.
        let ends = |i: usize| {
            let tails = self.breakers.get(&back[i])?;
            let fits = |t: &&Vec<u32>| t.len() <= i && t.iter().enumerate().all(|(j, id)| *id == back[i - 1 - j]);
            tails.iter().filter(fits).map(|t| i - t.len()).min()
        };
        let limit = (0..back.len()).find_map(ends).unwrap_or(back.len());
        if limit < self.allowed {
            return Vec::new();
        }
        // The Z algorithm: `z[k]` tokens before the last `k` are the same as the last ones.
        let mut z = vec![0; back.len()];
        let (mut from, mut to) = (0, 0);
        let mut longest: HashMap<u32, usize> = HashMap::new();
        for k in 1..back.len() {
            if k < to {
                z[k] = z[k - from].min(to - k);
            }
            while k + z[k] < back.len() && back[z[k]] == back[k + z[k]] {
                z[k] += 1;
            }
            if k + z[k] > to {
                (from, to) = (k, k + z[k]);
            }
            let same = z[k].min(limit);
            if same >= self.allowed {
                let most = longest.entry(back[k - 1]).or_insert(0);
                *most = same.max(*most);
            }
        }
        let alone = |id: &u32| self.breakers.get(id).is_some_and(|tails| tails.iter().any(Vec::is_empty));
        longest.retain(|id, _| !alone(id));
        // Or the power would not fit in an `f32`.
        let most = if self.base > 1.000001 { (f32::MAX.ln() / self.base.ln()) as usize } else { usize::MAX };
        let penalty = |same: usize| self.multiplier * self.base.powf((same - self.allowed).min(most) as f32);
        longest.into_iter().map(|(id, same)| (id, penalty(same))).collect()
    }
}

/// How the candidates are sorted.
#[derive(Clone, Copy, PartialEq)]
enum Order {
    Id,
    Logit,
    Other,
}

fn by_logit(c: &mut [(u32, f32)], order: &mut Order) {
    if *order != Order::Logit {
        // Equal logits go in the order of their ids.
        c.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        *order = Order::Logit;
    }
}

/// The probabilities of some candidates, in any order.
fn softmax(c: &[(u32, f32)]) -> Vec<f32> {
    let m = c.iter().fold(f32::NEG_INFINITY, |m, x| m.max(x.1));
    // All may have been forbidden: then they are equal.
    let e: Vec<f32> = c.iter().map(|x| if x.1 == m { 1.0 } else { (x.1 - m).exp() }).collect();
    let s: f32 = e.iter().sum();
    e.into_iter().map(|x| x / s).collect()
}

fn entropy(p: &[f32]) -> f32 {
    p.iter().filter(|&&p| p > 0.0).map(|p| -p * p.ln()).sum()
}

/// Log-probability of a chosen token and the top candidates at that step.
#[derive(Clone, Debug, PartialEq)]
pub struct TokenLogprob {
    pub id: u32,
    pub logprob: f32,
    pub top: Vec<(u32, f32)>,
}

/// `temperature <= 0` is greedy: the first token with the largest logit, as llama.cpp picks it.
/// Otherwise the steps of [`Sampler::order`] run as in llama.cpp, whose defaults are those of
/// [`Sampler::new`], and a token is drawn with the seeded generator.
#[derive(Clone, Debug)]
pub struct Sampler {
    pub temperature: f32,
    /// 0 keeps every token.
    pub top_k: usize,
    /// 1 keeps every token.
    pub top_p: f32,
    /// 0 keeps every token.
    pub min_p: f32,
    /// The filters that cut by probability leave at least these.
    pub min_keep: usize,
    /// Keeps the logits within these standard deviations of the largest. 0 or less keeps every token.
    pub top_n_sigma: f32,
    /// Locally typical sampling: keeps those whose surprise is nearest to the mean one, up to this probability.
    /// 1 keeps every token.
    pub typical_p: f32,
    /// How often XTC removes all the tokens that reach `xtc_threshold` but the least likely of them.
    pub xtc_probability: f32,
    pub xtc_threshold: f32,
    /// The temperature goes from `temperature - dynatemp_range` to `temperature + dynatemp_range`, with the
    /// entropy raised to `dynatemp_exponent`. 0 or less leaves it as it is.
    pub dynatemp_range: f32,
    pub dynatemp_exponent: f32,
    pub dry: Dry,
    /// 1 or 2: the version of Mirostat that takes the place of all the steps but the temperature. 0 is none.
    pub mirostat: u8,
    /// The surprise that Mirostat looks for, in bits, and how fast.
    pub mirostat_tau: f32,
    pub mirostat_eta: f32,
    /// OpenAI presence penalty (`-2.0..=2.0`): subtracted once from tokens seen in generated output.
    pub presence_penalty: f32,
    /// OpenAI frequency penalty (`-2.0..=2.0`): subtracted per occurrence in generated output.
    pub frequency_penalty: f32,
    /// llama.cpp's: divides the logits over zero of the tokens seen, and multiplies the others. 1 does nothing.
    pub repeat_penalty: f32,
    /// Which tokens the penalties see: the last ones of the text, prompt included, or `None` for all
    /// the generated ones and no other. See [`Sampler::sees`].
    pub last: Option<usize>,
    /// Additive per-token logit bias.
    pub logit_bias: HashMap<u32, f32>,
    /// When `Some(k)`, [`Sampler::sample_with`] computes the chosen token's logprob and top `k`.
    pub top_logprobs: Option<usize>,
    /// Whether those are the ones of the model, without bias, penalties or grammar.
    pub raw_logprobs: bool,
    /// Whether they are the ones with which the token was drawn, after all the steps, whatever `raw_logprobs` says. The
    /// tokens that cannot come are not among the best.
    pub chain_logprobs: bool,
    /// Whether [`Batch`](crate::batch::Batch) gives the ones of the prompt too, always those of the model. All of it is
    /// read then, whatever the caches have.
    pub prompt_logprobs: bool,
    /// How long the model can think, without limit by default.
    pub thinking: Option<Thinking>,
    /// The names of [`CHAIN`] that run, in their order.
    chain: Vec<&'static str>,
    /// The most surprise that Mirostat takes now. It starts at twice `mirostat_tau`.
    mu: Option<f32>,
    state: u64,
}

impl Sampler {
    pub fn greedy() -> Sampler {
        Sampler::new(0.0, 0, 1.0, 0.0, 0)
    }

    pub fn new(temperature: f32, top_k: usize, top_p: f32, min_p: f32, seed: u64) -> Sampler {
        Sampler {
            temperature,
            top_k,
            top_p,
            min_p,
            min_keep: 0,
            top_n_sigma: -1.0,
            typical_p: 1.0,
            xtc_probability: 0.0,
            xtc_threshold: 0.1,
            dynatemp_range: 0.0,
            dynatemp_exponent: 1.0,
            dry: Dry { multiplier: 0.0, base: 1.75, allowed: 2, last: 64, breakers: HashMap::new() },
            mirostat: 0,
            mirostat_tau: 5.0,
            mirostat_eta: 0.1,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repeat_penalty: 1.0,
            last: None,
            logit_bias: HashMap::new(),
            top_logprobs: None,
            raw_logprobs: false,
            chain_logprobs: false,
            prompt_logprobs: false,
            thinking: None,
            chain: CHAIN.to_vec(),
            mu: None,
            state: 0,
        }
        .seeded(seed)
    }

    /// The same with another seed.
    pub fn seeded(mut self, seed: u64) -> Sampler {
        self.state = seed.wrapping_mul(0x9E3779B97F4A7C15) | 1;
        self
    }

    /// Runs only the steps of `names`, in their order, and returns them. Takes every name that llama.cpp gives
    /// them. Another one is an error.
    pub fn order(&mut self, names: &[&str]) -> Result<Vec<&'static str>> {
        let mut chain = Vec::new();
        for name in names {
            chain.push(match name.to_lowercase().replace(['-', '_'], "").as_str() {
                "penalties" => "penalties",
                "dry" => "dry",
                "topnsigma" => "top_n_sigma",
                "topk" => "top_k",
                "typ" | "typp" | "typicalp" => "typ_p",
                "topp" | "nucleus" => "top_p",
                "minp" => "min_p",
                "xtc" => "xtc",
                "temp" | "temperature" => "temperature",
                // Without a target it only draws the token, and with one it is refused.
                "adaptivep" => continue,
                _ => return Err(Error::Format(format!("there is no sampler {name:?}, only {}", CHAIN.join(", ")))),
            });
        }
        self.chain.clone_from(&chain);
        Ok(chain)
    }

    /// Changes one of [`NUMBERS`]. As llama.cpp, takes the nearest value to a probability out of range.
    pub fn set(&mut self, name: &str, value: f64) -> Result<()> {
        let v = value as f32;
        if !v.is_finite() {
            return Err(Error::Format(format!("{name} must be a number")));
        }
        let whole = |least: f64| match value.fract() == 0.0 && value >= least {
            true => Ok(value as usize),
            false => Err(Error::Format(format!("{name} must be a whole number from {least} on"))),
        };
        match name {
            "min_keep" => self.min_keep = whole(0.0)?,
            "top_n_sigma" => self.top_n_sigma = v,
            "typical_p" => self.typical_p = v,
            "xtc_probability" => self.xtc_probability = v.clamp(0.0, 1.0),
            "xtc_threshold" => self.xtc_threshold = v.clamp(0.0, 1.0),
            "dynatemp_range" => self.dynatemp_range = v,
            "dynatemp_exponent" if v < 0.0 => return Err(Error::Format(format!("{name} must be 0 or more"))),
            "dynatemp_exponent" => self.dynatemp_exponent = v,
            "dry_multiplier" => self.dry.multiplier = v,
            "dry_base" => self.dry.base = if v < 1.0 { 1.75 } else { v },
            "dry_allowed_length" => self.dry.allowed = whole(0.0)?,
            // -1 is the whole text, as in `repeat_last_n`.
            "dry_penalty_last_n" => {
                whole(-1.0)?;
                self.dry.last = if value < 0.0 { usize::MAX } else { value as usize };
            }
            "mirostat" => self.mirostat = whole(0.0)?.min(2) as u8,
            "mirostat_tau" => self.mirostat_tau = v,
            "mirostat_eta" => self.mirostat_eta = v,
            _ => return Err(Error::Format(format!("there is no option {name:?}"))),
        }
        Ok(())
    }

    /// The texts where DRY stops looking for repetitions, such as [`BREAKERS`], in the tokens of `tokenizer`:
    /// they can start or end inside of one. Goes through the whole vocabulary, but not if DRY is off.
    pub fn set_breakers(&mut self, tokenizer: &Tokenizer, texts: &[impl AsRef<str>]) -> Result<()> {
        let texts: HashSet<&str> = texts.iter().map(AsRef::as_ref).filter(|t| !t.is_empty()).collect();
        if texts.len() > MOST_BREAKERS {
            return Err(Error::Format(format!("more than {MOST_BREAKERS} breakers of DRY")));
        }
        self.dry.breakers.clear();
        if !self.dry.active() {
            return Ok(());
        }
        let words: Vec<Vec<u8>> = (0..tokenizer.vocab_size() as u32).map(|id| tokenizer.bytes(id, true)).collect();
        for text in texts {
            let text = &text[..text.floor_char_boundary(LONGEST_BREAKER)];
            // What comes after the first `i` bytes. `None` if no tokens start there: it is inside a character.
            let tail = |i: usize| {
                let mut ids = match text.get(i..) {
                    Some(rest) => tokenizer.encode_raw(rest, false),
                    None => {
                        let (all, mut at) = (tokenizer.encode_raw(text, false), 0);
                        let start = all.iter().position(|&id| {
                            at += words[id as usize].len();
                            at >= i
                        })?;
                        (at == i).then(|| all[start + 1..].to_vec())?
                    }
                };
                ids.truncate(LONGEST_TAIL);
                Some(ids)
            };
            let tails: Vec<_> = (1..text.len()).map(|i| (&text.as_bytes()[..i], tail(i))).collect();
            for (id, word) in words.iter().enumerate() {
                if word.windows(text.len()).any(|part| part == text.as_bytes()) {
                    self.dry.breakers.entry(id as u32).or_default().push(Vec::new());
                    continue;
                }
                for (start, tail) in &tails {
                    if let Some(tail) = tail
                        && word.ends_with(start)
                    {
                        self.dry.breakers.entry(id as u32).or_default().push(tail.clone());
                    }
                }
            }
        }
        Ok(())
    }

    /// Whether only the best token is left at the end.
    pub(crate) fn is_greedy(&self) -> bool {
        let heated = self.mirostat != 0 || self.chain.contains(&"temperature");
        heated && self.temperature <= 0.0 && (self.mirostat != 0 || self.dynatemp_range <= 0.0)
    }

    /// The tokens of a text that the penalties see, when its first `prompt` ones were not generated.
    fn sees<'a>(&self, tokens: &'a [u32], prompt: usize) -> &'a [u32] {
        &tokens[self.last.map_or(prompt, |last| tokens.len().saturating_sub(last))..]
    }

    fn penalizes(&self) -> bool {
        self.presence_penalty != 0.0 || self.frequency_penalty != 0.0 || self.repeat_penalty != 1.0
    }

    /// Whether only the best token matters: no filter that is on removes it.
    pub(crate) fn only_best(&self) -> bool {
        self.is_greedy() && self.mirostat == 0 && self.typical_p >= 1.0 && self.xtc_probability <= 0.0
    }

    /// What it has that depends on the tokens before, if there is something.
    pub(crate) fn looks_back(&self) -> Option<&'static str> {
        match self {
            s if s.penalizes() || s.dry.active() => Some("a penalty for repeating"),
            s if s.mirostat != 0 => Some("Mirostat"),
            s if s.thinking.is_some() => Some("a limit to thinking"),
            s if s.top_logprobs.is_some() => Some("the log-probabilities of its tokens"),
            _ => None,
        }
    }

    /// The steps that run now.
    fn steps(&self) -> Vec<&'static str> {
        if self.mirostat != 0 { vec!["temperature"] } else { self.chain.clone() }
    }

    /// Gives `each` the tokens that the penalties or DRY change after `text`, whose first `prompt` tokens
    /// were not generated, and how.
    fn penalize(&self, step: &str, text: &[u32], prompt: usize, mut each: impl FnMut(u32, &dyn Fn(f32) -> f32)) {
        if step == "dry" {
            self.dry.penalties(text).into_iter().for_each(|(id, down)| each(id, &|l| l - down));
        } else if self.penalizes() {
            let mut counts: HashMap<u32, u32> = HashMap::new();
            for &id in self.sees(text, prompt) {
                *counts.entry(id).or_insert(0) += 1;
            }
            for (id, count) in counts {
                let down = self.presence_penalty + self.frequency_penalty * count as f32;
                each(id, &|l| (if l <= 0.0 { l * self.repeat_penalty } else { l / self.repeat_penalty }) - down);
            }
        }
    }

    /// Uniform in `[0, 1)` from xorshift64*.
    pub(crate) fn uniform(&mut self) -> f32 {
        self.state ^= self.state >> 12;
        self.state ^= self.state << 25;
        self.state ^= self.state >> 27;
        (self.state.wrapping_mul(0x2545F4914F6CDD1D) >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Applies `logit_bias` and an optional allowed-token mask to `logits`. Before the penalties, as llama.cpp:
    /// the one for repeating depends on the sign.
    fn adjust(&self, logits: &[f32], mask: Option<&[bool]>) -> Vec<f32> {
        let mut adjusted = logits.to_vec();
        for (&id, &bias) in &self.logit_bias {
            if let Some(l) = adjusted.get_mut(id as usize) {
                *l += bias;
            }
        }
        if let Some(allowed) = mask {
            assert_eq!(allowed.len(), adjusted.len(), "a mask of another vocabulary");
            for (l, &ok) in adjusted.iter_mut().zip(allowed) {
                if !ok {
                    *l = f32::NEG_INFINITY;
                }
            }
        }
        adjusted
    }

    /// The tokens that `logits` leave after `text`, and their probabilities.
    fn candidates(&mut self, logits: &[f32], text: &[u32], prompt: usize) -> Vec<(u32, f32)> {
        let finite = logits.iter().enumerate().filter(|(_, l)| l.is_finite());
        let mut c: Vec<(u32, f32)> = finite.map(|(i, &l)| (i as u32, l)).collect();
        if c.is_empty() {
            return vec![(0, 1.0)];
        }
        let mut order = Order::Id;
        let best = self.only_best();
        for step in self.steps() {
            match step {
                "penalties" | "dry" => {
                    if order != Order::Id && (self.penalizes() || self.dry.active()) {
                        c.sort_unstable_by_key(|x| x.0);
                        order = Order::Id;
                    }
                    self.penalize(step, text, prompt, |id, change| {
                        if let Ok(i) = c.binary_search_by_key(&id, |x| x.0) {
                            c[i].1 = change(c[i].1);
                        }
                    });
                }
                "top_n_sigma" | "top_k" | "top_p" | "min_p" if best => {}
                "top_n_sigma" if self.top_n_sigma > 0.0 && c.len() > 1 => {
                    // llama.cpp leaves the removed ones without probability, and they still count for the
                    // dynamic temperature.
                    let known = || c.iter().map(|x| x.1).filter(|l| l.is_finite());
                    let n = known().count().max(1) as f32;
                    let mean = known().sum::<f32>() / n;
                    let deviation = (known().map(|l| (l - mean) * (l - mean)).sum::<f32>() / n).sqrt();
                    let floor = known().fold(f32::NEG_INFINITY, f32::max) - self.top_n_sigma * deviation;
                    c.iter_mut().filter(|x| x.1 < floor).for_each(|x| x.1 = f32::NEG_INFINITY);
                }
                "top_k" if (1..c.len()).contains(&self.top_k) => {
                    if order != Order::Logit {
                        // Sorting the whole vocabulary would take longer than the rest of a step.
                        c.select_nth_unstable_by(self.top_k, |a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                    }
                    c.truncate(self.top_k);
                    by_logit(&mut c, &mut order);
                }
                "typ_p" if self.typical_p < 1.0 => {
                    by_logit(&mut c, &mut order);
                    let p = softmax(&c);
                    let mean = entropy(&p);
                    let mut all: Vec<_> = c.iter().zip(&p).map(|(&x, &p)| ((-p.ln() - mean).abs(), p, x)).collect();
                    all.sort_by(|a, b| a.0.total_cmp(&b.0));
                    let mut sum = 0.0;
                    let end = all.iter().zip(1..).position(|(x, kept)| {
                        sum += x.1;
                        sum > self.typical_p && kept >= self.min_keep
                    });
                    all.truncate(end.map_or(all.len(), |i| i + 1));
                    c = all.into_iter().map(|x| x.2).collect();
                    order = Order::Other;
                }
                "top_p" if self.top_p < 1.0 => {
                    by_logit(&mut c, &mut order);
                    let mut sum = 0.0;
                    let end = softmax(&c).iter().zip(1..).position(|(p, kept)| {
                        sum += p;
                        sum >= self.top_p && kept >= self.min_keep
                    });
                    c.truncate(end.map_or(c.len(), |i| i + 1));
                }
                "min_p" if self.min_p > 0.0 => {
                    let floor = c.iter().fold(f32::NEG_INFINITY, |m, x| m.max(x.1)) + self.min_p.ln();
                    let left = c.iter().filter(|x| x.1 >= floor).count();
                    if left >= self.min_keep {
                        c.retain(|x| x.1 >= floor);
                    } else {
                        by_logit(&mut c, &mut order);
                        c.truncate(self.min_keep);
                    }
                }
                "xtc" if self.xtc_probability > 0.0 && self.xtc_threshold <= 0.5 && c.len() > 1 => {
                    if self.uniform() > self.xtc_probability {
                        continue;
                    }
                    by_logit(&mut c, &mut order);
                    let p = softmax(&c);
                    let over = p.iter().take_while(|&&p| p > 0.0 && p >= self.xtc_threshold).count();
                    if over > 1 && c.len() - (over - 1) >= self.min_keep {
                        c.drain(..over - 1);
                    }
                }
                "temperature" => {
                    let mut heat = self.temperature;
                    if self.dynatemp_range > 0.0 && self.mirostat == 0 {
                        if c.len() < 2 {
                            continue;
                        }
                        let (low, high) = ((heat - self.dynatemp_range).max(0.0), heat + self.dynatemp_range);
                        let spread = entropy(&softmax(&c)) / (c.len() as f32).ln();
                        heat = low + (high - low) * spread.powf(self.dynatemp_exponent);
                    }
                    if heat <= 0.0 {
                        let better = |a: &(u32, f32), b: &(u32, f32)| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0));
                        return vec![(c.into_iter().max_by(better).expect("not empty").0, 1.0)];
                    }
                    c.iter_mut().for_each(|x| x.1 /= heat);
                }
                _ => {}
            }
        }
        let mu = self.mu.unwrap_or(2.0 * self.mirostat_tau);
        match self.mirostat {
            0 => {}
            1 => {
                by_logit(&mut c, &mut order);
                let p = softmax(&c);
                // The exponent of Zipf's law that fits the most likely ones.
                let (mut tb, mut tt) = (0.0, 0.0);
                for (i, two) in p.windows(2).take(99).enumerate().filter(|(_, two)| two[1] > 0.0) {
                    let t = ((i + 2) as f32 / (i + 1) as f32).ln();
                    tb += t * (two[0] / two[1]).ln();
                    tt += t * t;
                }
                let s = tb / tt;
                let k = (((s - 1.0) * mu.exp2()) / (1.0 - (logits.len() as f32).powf(1.0 - s))).powf(1.0 / s);
                c.truncate((k as usize).max(1));
            }
            _ => {
                by_logit(&mut c, &mut order);
                let left = softmax(&c).iter().take_while(|p| -p.log2() <= mu).count();
                c.truncate(left.max(1));
            }
        }
        let p = softmax(&c);
        c.into_iter().zip(p).map(|((id, _), pi)| (id, pi)).collect()
    }

    /// The probabilities of the whole vocabulary after `generated`.
    pub fn probs(&mut self, logits: &[f32], generated: &[u32]) -> Vec<f32> {
        let adjusted = self.adjust(logits, None);
        let mut out = vec![0.0; logits.len()];
        for (id, p) in self.candidates(&adjusted, generated, 0) {
            if let Some(place) = out.get_mut(id as usize) {
                *place = p;
            }
        }
        out
    }

    /// Samples the token that comes after `text`, whose first `prompt` tokens were not generated, with an
    /// optional grammar `mask`. Returns log-probabilities when [`Sampler::top_logprobs`] is set. Without any
    /// token that is both possible and in `mask`, the one returned is not in it: whoever gives one has to look.
    pub fn sample_with(
        &mut self,
        logits: &[f32],
        text: &[u32],
        prompt: usize,
        mask: Option<&[bool]>,
    ) -> (u32, Option<TokenLogprob>) {
        let next = self.thinking.as_mut().and_then(|t| t.next(text, prompt, mask.is_some()));
        // A grammar goes before.
        if let Some(id) = next.filter(|&id| mask.is_none_or(|mask| mask.get(id as usize) == Some(&true))) {
            let raw = self.raw_logprobs && !self.chain_logprobs;
            let sure = || TokenLogprob { id, logprob: 0.0, top: vec![(id, 0.0)] };
            return (id, self.top_logprobs.map(|k| if raw { compute_logprob(logits, id, k) } else { sure() }));
        }
        let mut active = Cow::Borrowed(logits);
        if !self.logit_bias.is_empty() || mask.is_some() {
            active = Cow::Owned(self.adjust(logits, mask));
        }
        let steps = self.steps();
        let lowers = |step: &&str| matches!(*step, "penalties" | "dry");
        let changes = (self.penalizes() || self.dry.active()) && steps.iter().any(lowers);
        // Without going through the candidates, if no filter comes before a penalty.
        let late = changes && steps.iter().skip_while(|step| lowers(step)).any(lowers);
        let best = self.only_best() && !late;
        // The logits with all the penalties.
        let mut seen = active.clone();
        if changes && (best || (self.top_logprobs.is_some() && !self.raw_logprobs)) {
            let seen = seen.to_mut();
            for step in steps.iter().filter(|step| lowers(step)) {
                self.penalize(step, text, prompt, |id, change| {
                    if let Some(l) = seen.get_mut(id as usize) {
                        *l = change(*l);
                    }
                });
            }
        }
        let mut drawn = None;
        let chosen = if best {
            argmax(&seen)
        } else {
            let dist = self.candidates(&active, text, prompt);
            let mut r = self.uniform();
            // Rounding may leave a bit over, but never for one that cannot come.
            let mut pick = *dist.iter().rfind(|x| x.1 > 0.0).unwrap_or(&dist[0]);
            for &(id, pi) in &dist {
                if r < pi {
                    pick = (id, pi);
                    break;
                }
                r -= pi;
            }
            if self.mirostat != 0 {
                self.learn(pick.1);
            }
            drawn = Some((pick.1, dist));
            pick.0
        };

        if let (true, Some(k)) = (self.chain_logprobs, self.top_logprobs) {
            let (p, mut top) = drawn.unwrap_or_else(|| (1.0, vec![(chosen, 1.0)]));
            top.retain(|x| x.1 > 0.0);
            top.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            top.truncate(k);
            top.iter_mut().for_each(|x| x.1 = x.1.ln());
            return (chosen, Some(TokenLogprob { id: chosen, logprob: p.ln(), top }));
        }
        let seen = if self.raw_logprobs { logits } else { &seen };
        let logprob = self.top_logprobs.map(|k| compute_logprob(seen, chosen, k));
        (chosen, logprob)
    }

    /// Mirostat's step after a token of probability `p`.
    fn learn(&mut self, p: f32) {
        let mu = self.mu.unwrap_or(2.0 * self.mirostat_tau);
        self.mu = Some(mu - self.mirostat_eta * (-p.log2() - self.mirostat_tau));
    }

    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        self.sample_with(logits, &[], 0, None).0
    }
}

pub(crate) fn compute_logprob(logits: &[f32], chosen: u32, top_k: usize) -> TokenLogprob {
    let max = logits
        .iter()
        .copied()
        .filter(|x| x.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    let log_sum_exp = if max.is_finite() {
        let sum: f64 = logits
            .iter()
            .filter(|x| x.is_finite())
            .map(|&x| ((x - max) as f64).exp())
            .sum();
        max as f64 + sum.ln()
    } else {
        0.0
    };
    let lp_of = |i: usize| -> f32 {
        let v = logits[i];
        if v.is_finite() { (v as f64 - log_sum_exp) as f32 } else { f32::NEG_INFINITY }
    };
    let top = if top_k == 0 {
        Vec::new()
    } else {
        let mut order: Vec<(u32, f32)> = logits
            .iter()
            .enumerate()
            .filter(|(_, x)| x.is_finite())
            .map(|(i, &x)| (i as u32, x))
            .collect();
        let cmp = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
        if top_k < order.len() {
            order.select_nth_unstable_by(top_k, cmp);
            order.truncate(top_k);
        }
        order.sort_unstable_by(cmp);
        order.into_iter().map(|(id, _)| (id, lp_of(id as usize))).collect()
    };
    TokenLogprob {
        id: chosen,
        logprob: lp_of(chosen as usize),
        top,
    }
}

/// A seed for who gives none: the keys of every hasher are random.
pub fn random_seed() -> u64 {
    std::hash::BuildHasher::hash_one(&std::hash::RandomState::new(), 0)
}

/// Index of the first largest value.
pub fn argmax(v: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_takes_first_maximum() {
        assert_eq!(argmax(&[1.0, 3.0, 3.0, 2.0]), 1);
        assert_eq!(Sampler::greedy().sample(&[0.0, -1.0, 5.0]), 2);
    }

    #[test]
    fn filters_leave_only_allowed_tokens() {
        let logits = [5.0, 4.0, 0.0, -3.0, 4.5];
        let mut s = Sampler::new(1.0, 2, 1.0, 0.0, 7);
        for _ in 0..200 {
            assert!(matches!(s.sample(&logits), 0 | 4));
        }
        // min-p 0.5 keeps tokens with at least half the probability of the best one.
        let mut s = Sampler::new(1.0, 0, 1.0, 0.5, 7);
        for _ in 0..200 {
            assert!(matches!(s.sample(&logits), 0 | 4));
        }
        // Draws follow the probabilities: token 0 is e^0.5 = 1.65 times as likely as token 4.
        let mut s = Sampler::new(1.0, 2, 1.0, 0.0, 3);
        let zeros = (0..20000).filter(|_| s.sample(&logits) == 0).count() as f32 / 20000.0;
        assert!((zeros - 1.6487 / 2.6487).abs() < 0.02, "{zeros}");
    }

    #[test]
    fn chains_of_samplers() {
        let mut s = Sampler::new(0.5, 7, 0.8, 0.1, 1);
        // Any order, and every name of llama.cpp.
        assert_eq!(s.order(&["temp", "top-k", "Nucleus", "typical_p", "adaptive_p"]).unwrap(), ["temperature", "top_k", "top_p", "typ_p"]);
        assert!(s.order(&["top_k", "other"]).is_err() && s.order(&["infill"]).is_err());
        assert_eq!(s.order(&[]).unwrap(), [""; 0]);
        assert!((s.probs(&[1.0, 1.0, 1.0], &[])[2] - 1.0 / 3.0).abs() < 1e-6);
        // Without a window, only what was generated.
        assert_eq!(s.sees(&[1, 2, 3], 2), [3]);
        s.last = Some(2);
        assert_eq!((s.sees(&[1, 2, 3], 2), s.sees(&[1], 1)), (&[2, 3][..], &[1][..]));
        for (name, wrong) in [("mirostat", 0.5), ("min_keep", -1.0), ("dynatemp_exponent", -1.0), ("typical_p", f64::NAN), ("other", 0.0)] {
            assert!(s.set(name, wrong).is_err(), "{name}");
        }
    }

    /// The candidates that llama.cpp leaves and their probabilities: scripts/gen_samplers.py writes them.
    #[test]
    fn samplers_are_those_of_llama_cpp() {
        use forja::io::gguf::Value;
        use serde_json::Value as Json;
        let file: Json = serde_json::from_str(include_str!("../../../tests/data/samplers.json")).unwrap();
        let of = |v: &Json| -> Vec<f32> { serde_json::from_value(v.clone()).unwrap() };
        let texts = |v: &Json| -> Vec<String> { serde_json::from_value(v.clone()).unwrap() };
        let ids = |v: &Json| -> Vec<u32> { serde_json::from_value(v.clone()).unwrap() };
        let strings = |v: &Json| Value::Array(texts(v).into_iter().map(Value::String).collect());
        let entries = [
            ("model", Value::String("gpt2".into())),
            ("pre", Value::String("qwen2".into())),
            ("tokens", strings(&file["tokens"])),
            ("merges", strings(&file["merges"])),
        ];
        let metadata = entries.map(|(k, v)| (format!("tokenizer.ggml.{k}"), v));
        let tokenizer = Tokenizer::from_metadata(&metadata.into()).unwrap();
        for case in file["cases"].as_array().unwrap() {
            let about = &case["options"];
            let number = |name: &str, default: f64| about[name].as_f64().unwrap_or(default);
            let mut s = Sampler::new(
                number("temperature", 1.0) as f32,
                number("top_k", 0.0) as usize,
                number("top_p", 1.0) as f32,
                number("min_p", 0.0) as f32,
                1,
            );
            for (name, _) in NUMBERS {
                if let Some(v) = about[name].as_f64() {
                    s.set(name, v).unwrap();
                }
            }
            s.repeat_penalty = number("repeat_penalty", 1.0) as f32;
            s.last = Some(64);
            if about["samplers"].is_array() {
                let names = texts(&about["samplers"]);
                s.order(&names.iter().map(String::as_str).collect::<Vec<_>>()).unwrap();
            }
            s.set_breakers(&tokenizer, &texts(&case["breakers"])).unwrap();
            for step in case["steps"].as_array().unwrap() {
                let mut got = s.candidates(&of(&file["logits"][step["logits"].as_u64().unwrap() as usize]), &ids(&case["text"]), 0);
                got.retain(|x| x.1 > 0.0);
                got.sort_by_key(|x| x.0);
                let (left, want) = (ids(&step["ids"]), of(&step["p"]));
                assert_eq!(got.iter().map(|x| x.0).collect::<Vec<_>>(), left, "{about}");
                // llama.cpp adds and exponentiates in f32 too, in other orders: some rounding steps of 1.2e-7 each.
                for (x, want) in got.iter().zip(want) {
                    assert!((x.1 - want).abs() < 2e-6, "{about}: {x:?} {want}");
                }
                if s.is_greedy() {
                    let logits = of(&file["logits"][step["logits"].as_u64().unwrap() as usize]);
                    let one = s.clone().sample_with(&logits, &ids(&case["text"]), 0, None).0;
                    assert_eq!(Some(u64::from(one)), step["chosen"].as_u64(), "{about}");
                }
                if let Some(chosen) = step["chosen"].as_u64() {
                    s.learn(got.iter().find(|x| u64::from(x.0) == chosen).unwrap().1);
                }
            }
        }
    }

    /// A breaker whose first character takes several tokens. llama.cpp does not find it: it reads what follows the
    /// first byte as text, which it is not.
    #[test]
    fn breakers_of_several_bytes() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/small-qwen3moe");
        let tokenizer = crate::Source::open(dir, &Default::default()).unwrap().tokenizer().unwrap();
        let text = tokenizer.encode_raw("qrñstqrñst", false);
        let mut s = Sampler::greedy();
        s.dry.multiplier = 1.0;
        for (breaker, free) in [("ñs", true), ("ñz", false), ("s", true), ("t", true), ("r", false)] {
            s.set_breakers(&tokenizer, &[breaker]).unwrap();
            assert_eq!(s.dry.penalties(&text).is_empty(), free, "{breaker}");
        }
        assert!(s.set_breakers(&tokenizer, &(0..65).map(|i| i.to_string()).collect::<Vec<_>>()).is_err());
    }

    /// XTC runs as often as it is asked to, and Mirostat keeps the surprise near its target.
    #[test]
    fn chance_and_feedback() {
        let mut s = Sampler::new(1.0, 0, 1.0, 0.0, 5);
        (s.xtc_probability, s.xtc_threshold) = (0.25, 0.3);
        // Two tokens reach the threshold: the best one comes only when it is not removed.
        let kept = (0..20000).filter(|_| s.candidates(&[1.0, 0.9, 0.0], &[], 0).len() == 3).count();
        assert!((kept as f32 / 20000.0 - 0.75).abs() < 0.02, "{kept}");
        let logits: Vec<f32> = (0..200).map(|i| -1.1 * (i as f32 + 1.0).ln()).collect();
        for version in [1, 2] {
            let mut s = Sampler::new(1.0, 0, 1.0, 0.0, 5);
            (s.mirostat, s.mirostat_tau) = (version, 3.0);
            let mut sum = 0.0;
            for _ in 0..4000 {
                let before = s.mu.unwrap_or(6.0);
                s.sample(&logits);
                sum += (before - s.mu.unwrap()) / s.mirostat_eta + 3.0;
            }
            assert!((sum / 4000.0 - 3.0).abs() < 0.05, "{version}: {}", sum / 4000.0);
        }
    }

    #[test]
    fn penalties_bias_mask_and_logprobs() {
        let logits = [3.0, 2.5, 2.0, 1.0];
        let mut s = Sampler::greedy();
        s.presence_penalty = 1.0;
        // Token 0 seen once -> 3.0 - 1.0 = 2.0 < 2.5 -> picks token 1.
        assert_eq!(s.sample_with(&logits, &[0], 0, None).0, 1);

        let mut s = Sampler::greedy();
        s.frequency_penalty = 0.6;
        // Token 0 seen twice -> 3.0 - 1.2 = 1.8 < 2.5 -> picks token 1.
        assert_eq!(s.sample_with(&logits, &[0, 0], 0, None).0, 1);

        let mut s = Sampler::greedy();
        s.logit_bias.insert(3, 5.0);
        s.top_logprobs = Some(2);
        let (id, lp) = s.sample_with(&logits, &[], 0, None);
        assert_eq!(id, 3);
        let lp = lp.unwrap();
        assert_eq!(lp.id, 3);
        assert_eq!(lp.top.len(), 2);
        assert_eq!(lp.top[0].0, 3);
        assert!((lp.top[0].1 - lp.logprob).abs() < 1e-6);

        // The model's own ones do not see the bias.
        s.raw_logprobs = true;
        let raw = s.sample_with(&logits, &[], 0, None).1.unwrap();
        assert_eq!((raw.id, raw.top[0].0), (3, 0));
        assert!(raw.logprob < raw.top[0].1);

        // Of the greedy one, all the probability. Of another, what is left: 3.0 and 2.5, at temperature 0.5.
        s.chain_logprobs = true;
        let drawn = s.sample_with(&logits, &[], 0, None).1.unwrap();
        assert_eq!((drawn.logprob, drawn.top), (0.0, vec![(3, 0.0)]));
        let mut s = Sampler::new(0.5, 2, 1.0, 0.0, 1);
        (s.top_logprobs, s.chain_logprobs) = (Some(5), true);
        let drawn = s.sample_with(&logits, &[], 0, None).1.unwrap();
        let want = [(0, 1.0 / (1.0 + (-1.0f32).exp())), (1, 1.0 / (1.0 + 1.0f32.exp()))];
        assert_eq!(drawn.top.len(), 2);
        for ((id, p), want) in drawn.top.iter().zip(want) {
            assert!(*id == want.0 && (p.exp() - want.1).abs() < 1e-6, "{:?}", drawn.top);
        }
        assert!(drawn.top.contains(&(drawn.id, drawn.logprob)));

        let mut s = Sampler::greedy();
        s.repeat_penalty = 2.0;
        // Over zero it divides: 3.0 / 2 < 2.5. Under zero it multiplies: -1.0 * 2 < -1.5.
        assert_eq!(s.sample_with(&logits, &[0], 0, None).0, 1);
        assert_eq!(s.sample_with(&[-1.0, -1.5], &[0, 0], 0, None).0, 1);

        let mut s = Sampler::greedy();
        let (id, _) = s.sample_with(&logits, &[], 0, Some(&[false, false, true, true]));
        assert_eq!(id, 2);
    }
}
