//! Choosing the next token from logits, on the host.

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
    state: u64,
}

impl Sampler {
    pub fn greedy() -> Sampler {
        Sampler {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            state: 1,
        }
    }
    pub fn new(temperature: f32, top_k: usize, top_p: f32, min_p: f32, seed: u64) -> Sampler {
        Sampler {
            temperature,
            top_k,
            top_p,
            min_p,
            state: seed.wrapping_mul(0x9E3779B97F4A7C15) | 1,
        }
    }

    /// Uniform in `[0, 1)` from xorshift64*.
    fn uniform(&mut self) -> f32 {
        self.state ^= self.state >> 12;
        self.state ^= self.state << 25;
        self.state ^= self.state >> 27;
        (self.state.wrapping_mul(0x2545F4914F6CDD1D) >> 40) as f32 / (1u64 << 24) as f32
    }

    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        if self.temperature <= 0.0 {
            return argmax(logits);
        }
        let mut c: Vec<(u32, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &l)| (i as u32, l))
            .collect();
        // Equal logits go in the order of their ids.
        let order = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
        if (1..c.len()).contains(&self.top_k) {
            // Sorting the whole vocabulary would take longer than the rest of a step.
            c.select_nth_unstable_by(self.top_k, order);
            c.truncate(self.top_k);
        }
        c.sort_unstable_by(order);
        let probs = |c: &[(u32, f32)], t: f32| {
            let m = c[0].1;
            let e: Vec<f32> = c.iter().map(|x| ((x.1 - m) / t).exp()).collect();
            let s: f32 = e.iter().sum();
            e.into_iter().map(|x| x / s).collect::<Vec<f32>>()
        };
        if self.top_p < 1.0 {
            let p = probs(&c, 1.0);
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
        let p = probs(&c, self.temperature);
        let mut r = self.uniform();
        for (x, &pi) in c.iter().zip(&p) {
            if r < pi {
                return x.0;
            }
            r -= pi;
        }
        c.last().unwrap().0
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
}
