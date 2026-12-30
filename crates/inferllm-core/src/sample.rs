//! Choosing the next token from logits, on the host.

use forja::{Error, Result};
use std::collections::HashMap;

/// What a [`Sampler`] does, in its order, by llama.cpp's names.
pub const CHAIN: [&str; 5] = ["penalties", "top_k", "top_p", "min_p", "temperature"];
/// Samplers of llama.cpp that are not here. In its default chain, where they do nothing until an
/// option turns them on.
const IDLE: [&str; 6] = ["dry", "top_n_sigma", "typ_p", "typical_p", "xtc", "adaptive_p"];

/// Log-probability of a chosen token and the top candidates at that step.
#[derive(Clone, Debug, PartialEq)]
pub struct TokenLogprob {
    pub id: u32,
    pub logprob: f32,
    pub top: Vec<(u32, f32)>,
}

/// `temperature <= 0` is greedy: the first token with the largest logit, as llama.cpp picks it.
/// Otherwise the filters run in llama.cpp's default order (top-k, top-p, min-p, temperature)
/// and a token is drawn with the seeded generator.
#[derive(Clone, Debug)]
pub struct Sampler {
    pub temperature: f32,
    /// 0 keeps every token.
    pub top_k: usize,
    /// 1 keeps every token.
    pub top_p: f32,
    /// 0 keeps every token.
    pub min_p: f32,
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
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repeat_penalty: 1.0,
            last: None,
            logit_bias: HashMap::new(),
            top_logprobs: None,
            raw_logprobs: false,
            state: 0,
        }
        .seeded(seed)
    }

    /// The same with another seed.
    pub fn seeded(mut self, seed: u64) -> Sampler {
        self.state = seed.wrapping_mul(0x9E3779B97F4A7C15) | 1;
        self
    }

    /// Turns off what is not in `names`, a chain of samplers of llama.cpp, and returns what stays. The
    /// order cannot change: another one is an error.
    pub fn keep(&mut self, names: &[&str]) -> Result<Vec<&'static str>> {
        let (mut chain, mut next) = (Vec::new(), 0);
        for name in names.iter().filter(|name| !IDLE.contains(name)) {
            let Some(i) = CHAIN[next..].iter().position(|known| known == name) else {
                let order = CHAIN.join(", ");
                return Err(Error::Format(format!("sampler {name:?} is not supported there: the order is {order}")));
            };
            chain.push(CHAIN[next + i]);
            next += i + 1;
        }
        let gone = |name: &str| !chain.contains(&name);
        if gone("penalties") {
            (self.repeat_penalty, self.presence_penalty, self.frequency_penalty) = (1.0, 0.0, 0.0);
        }
        if gone("top_k") {
            self.top_k = 0;
        }
        if gone("top_p") {
            self.top_p = 1.0;
        }
        if gone("min_p") {
            self.min_p = 0.0;
        }
        if gone("temperature") {
            self.temperature = 1.0;
        }
        Ok(chain)
    }

    /// The tokens of a text that the penalties see, when its first `prompt` ones were not generated.
    pub fn sees<'a>(&self, tokens: &'a [u32], prompt: usize) -> &'a [u32] {
        &tokens[self.last.map_or(prompt, |last| tokens.len().saturating_sub(last))..]
    }

    fn penalizes(&self) -> bool {
        self.presence_penalty != 0.0 || self.frequency_penalty != 0.0 || self.repeat_penalty != 1.0
    }

    /// Uniform in `[0, 1)` from xorshift64*.
    pub(crate) fn uniform(&mut self) -> f32 {
        self.state ^= self.state >> 12;
        self.state ^= self.state << 25;
        self.state ^= self.state >> 27;
        (self.state.wrapping_mul(0x2545F4914F6CDD1D) >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Applies `logit_bias`, penalties, and an optional allowed-token mask to `logits`.
    fn adjust(&self, logits: &[f32], generated: &[u32], mask: Option<&[bool]>) -> Vec<f32> {
        let mut adjusted = logits.to_vec();
        // Before the penalties, as llama.cpp: the one for repeating depends on the sign.
        for (&id, &bias) in &self.logit_bias {
            if let Some(l) = adjusted.get_mut(id as usize) {
                *l += bias;
            }
        }
        if self.penalizes() && !generated.is_empty() {
            let mut counts: HashMap<u32, u32> = HashMap::new();
            for &id in generated {
                *counts.entry(id).or_insert(0) += 1;
            }
            for (id, count) in counts {
                if let Some(l) = adjusted.get_mut(id as usize) {
                    *l = if *l <= 0.0 { *l * self.repeat_penalty } else { *l / self.repeat_penalty };
                    *l -= self.presence_penalty + self.frequency_penalty * count as f32;
                }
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

    /// Filters and normalizes `adjusted` into `(token_id, probability)` pairs matching [`Self::sample`].
    fn candidates(&self, adjusted: &[f32]) -> Vec<(u32, f32)> {
        let mut c: Vec<(u32, f32)> = adjusted
            .iter()
            .enumerate()
            .filter(|(_, l)| l.is_finite())
            .map(|(i, &l)| (i as u32, l))
            .collect();
        if c.is_empty() {
            return vec![(0, 1.0)];
        }
        // Equal logits go in the order of their ids.
        let order = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
        if (1..c.len()).contains(&self.top_k) {
            // Sorting the whole vocabulary would take longer than the rest of a step.
            c.select_nth_unstable_by(self.top_k, order);
            c.truncate(self.top_k);
        }
        c.sort_unstable_by(order);
        let softmax = |c: &[(u32, f32)], t: f32| {
            let m = c[0].1;
            let e: Vec<f32> = c.iter().map(|x| ((x.1 - m) / t).exp()).collect();
            let s: f32 = e.iter().sum();
            e.into_iter().map(|x| x / s).collect::<Vec<f32>>()
        };
        if self.top_p < 1.0 {
            let p = softmax(&c, 1.0);
            let mut acc = 0.0;
            let keep = p.iter().position(|&x| {
                acc += x;
                acc >= self.top_p
            });
            c.truncate(keep.map_or(c.len(), |k| k + 1));
        }
        if self.min_p > 0.0 {
            let floor = c[0].1 + self.min_p.ln();
            c.retain(|x| x.1 >= floor);
        }
        let p = softmax(&c, self.temperature);
        c.into_iter().zip(p).map(|((id, _), pi)| (id, pi)).collect()
    }

    /// Full probability vector over the vocabulary used by stochastic sampling.
    pub fn probs(&self, logits: &[f32], generated: &[u32]) -> Vec<f32> {
        let adjusted = self.adjust(logits, generated, None);
        let mut out = vec![0.0; logits.len()];
        if self.temperature <= 0.0 {
            let id = argmax(&adjusted) as usize;
            if id < out.len() {
                out[id] = 1.0;
            }
            return out;
        }
        for (id, p) in self.candidates(&adjusted) {
            out[id as usize] = p;
        }
        out
    }

    /// Samples a token taking `generated` (for penalties) and an optional grammar `mask` into account,
    /// returning log-probabilities when [`Sampler::top_logprobs`] is set. Without any token that is
    /// both possible and in `mask`, the one returned is not in it: whoever gives one has to look.
    pub fn sample_with(
        &mut self,
        logits: &[f32],
        generated: &[u32],
        mask: Option<&[bool]>,
    ) -> (u32, Option<TokenLogprob>) {
        let fast = !self.penalizes() && self.logit_bias.is_empty() && mask.is_none();
        let owned;
        let active: &[f32] = if fast {
            logits
        } else {
            owned = self.adjust(logits, generated, mask);
            &owned
        };

        let chosen = if self.temperature <= 0.0 {
            argmax(active)
        } else {
            let dist = self.candidates(active);
            let mut r = self.uniform();
            let mut pick = dist.last().unwrap().0;
            for &(id, pi) in &dist {
                if r < pi {
                    pick = id;
                    break;
                }
                r -= pi;
            }
            pick
        };

        let seen = if self.raw_logprobs { logits } else { active };
        let logprob = self.top_logprobs.map(|k| compute_logprob(seen, chosen, k));
        (chosen, logprob)
    }

    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        self.sample_with(logits, &[], None).0
    }
}

fn compute_logprob(logits: &[f32], chosen: u32, top_k: usize) -> TokenLogprob {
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
        let of = |names: &[&str]| Sampler::new(0.5, 7, 0.8, 0.1, 1).keep(names).ok();
        // llama.cpp's default.
        let all = ["penalties", "dry", "top_n_sigma", "top_k", "typ_p", "top_p", "min_p", "xtc", "temperature"];
        assert_eq!(of(&all), Some(CHAIN.to_vec()));
        assert_eq!(of(&[]), Some(vec![]));
        for wrong in [&["temperature", "top_k"], &["top_k", "top_k"], &["top_k", "other"]] {
            assert_eq!(of(wrong), None, "{wrong:?}");
        }
        let mut s = Sampler::new(0.5, 7, 0.8, 0.1, 1);
        assert_eq!(s.keep(&["top_k", "temperature"]).unwrap(), ["top_k", "temperature"]);
        assert_eq!((s.temperature, s.top_k, s.top_p, s.min_p), (0.5, 7, 1.0, 0.0));
        // Without a window, only what was generated.
        assert_eq!(s.sees(&[1, 2, 3], 2), [3]);
        s.last = Some(2);
        assert_eq!((s.sees(&[1, 2, 3], 2), s.sees(&[1], 1)), (&[2, 3][..], &[1][..]));
    }

    #[test]
    fn penalties_bias_mask_and_logprobs() {
        let logits = [3.0, 2.5, 2.0, 1.0];
        let mut s = Sampler::greedy();
        s.presence_penalty = 1.0;
        // Token 0 seen once -> 3.0 - 1.0 = 2.0 < 2.5 -> picks token 1.
        assert_eq!(s.sample_with(&logits, &[0], None).0, 1);

        let mut s = Sampler::greedy();
        s.frequency_penalty = 0.6;
        // Token 0 seen twice -> 3.0 - 1.2 = 1.8 < 2.5 -> picks token 1.
        assert_eq!(s.sample_with(&logits, &[0, 0], None).0, 1);

        let mut s = Sampler::greedy();
        s.logit_bias.insert(3, 5.0);
        s.top_logprobs = Some(2);
        let (id, lp) = s.sample_with(&logits, &[], None);
        assert_eq!(id, 3);
        let lp = lp.unwrap();
        assert_eq!(lp.id, 3);
        assert_eq!(lp.top.len(), 2);
        assert_eq!(lp.top[0].0, 3);
        assert!((lp.top[0].1 - lp.logprob).abs() < 1e-6);

        // The model's own ones do not see the bias.
        s.raw_logprobs = true;
        let raw = s.sample_with(&logits, &[], None).1.unwrap();
        assert_eq!((raw.id, raw.top[0].0), (3, 0));
        assert!(raw.logprob < raw.top[0].1);

        let mut s = Sampler::greedy();
        s.repeat_penalty = 2.0;
        // Over zero it divides: 3.0 / 2 < 2.5. Under zero it multiplies: -1.0 * 2 < -1.5.
        assert_eq!(s.sample_with(&logits, &[0], None).0, 1);
        assert_eq!(s.sample_with(&[-1.0, -1.5], &[0, 0], None).0, 1);

        let mut s = Sampler::greedy();
        let (id, _) = s.sample_with(&logits, &[], Some(&[false, false, true, true]));
        assert_eq!(id, 2);
    }
}
