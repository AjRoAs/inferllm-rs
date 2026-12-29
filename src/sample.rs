//! Choosing the next token from logits, on the host.

use std::collections::HashMap;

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
    /// Additive per-token logit bias.
    pub logit_bias: HashMap<u32, f32>,
    /// When `Some(k)`, [`Sampler::sample_with`] computes the chosen token's logprob and top `k`.
    pub top_logprobs: Option<usize>,
    state: u64,
}

impl Sampler {
    pub fn greedy() -> Sampler {
        Sampler {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            logit_bias: HashMap::new(),
            top_logprobs: None,
            state: 1,
        }
    }

    pub fn new(temperature: f32, top_k: usize, top_p: f32, min_p: f32, seed: u64) -> Sampler {
        Sampler {
            temperature,
            top_k,
            top_p,
            min_p,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            logit_bias: HashMap::new(),
            top_logprobs: None,
            state: seed.wrapping_mul(0x9E3779B97F4A7C15) | 1,
        }
    }

    /// Uniform in `[0, 1)` from xorshift64*.
    pub(crate) fn uniform(&mut self) -> f32 {
        self.state ^= self.state >> 12;
        self.state ^= self.state << 25;
        self.state ^= self.state >> 27;
        (self.state.wrapping_mul(0x2545F4914F6CDD1D) >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Applies penalties, `logit_bias`, and an optional allowed-token mask to `logits`.
    fn adjust(&self, logits: &[f32], generated: &[u32], mask: Option<&[bool]>) -> Vec<f32> {
        let mut adjusted = logits.to_vec();
        if (self.presence_penalty != 0.0 || self.frequency_penalty != 0.0) && !generated.is_empty()
        {
            let mut counts: HashMap<u32, u32> = HashMap::new();
            for &id in generated {
                *counts.entry(id).or_insert(0) += 1;
            }
            for (id, count) in counts {
                if let Some(l) = adjusted.get_mut(id as usize) {
                    *l -= self.presence_penalty + self.frequency_penalty * count as f32;
                }
            }
        }
        for (&id, &bias) in &self.logit_bias {
            if let Some(l) = adjusted.get_mut(id as usize) {
                *l += bias;
            }
        }
        if let Some(allowed) = mask
            && allowed.len() == adjusted.len()
            && allowed.iter().any(|&ok| ok)
        {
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
    /// returning log-probabilities when [`Sampler::top_logprobs`] is set.
    pub fn sample_with(
        &mut self,
        logits: &[f32],
        generated: &[u32],
        mask: Option<&[bool]>,
    ) -> (u32, Option<TokenLogprob>) {
        let fast = self.presence_penalty == 0.0
            && self.frequency_penalty == 0.0
            && self.logit_bias.is_empty()
            && mask.is_none();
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

        let logprob = self.top_logprobs.map(|k| compute_logprob(active, chosen, k));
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

        let mut s = Sampler::greedy();
        let (id, _) = s.sample_with(&logits, &[], Some(&[false, false, true, true]));
        assert_eq!(id, 2);
    }
}
