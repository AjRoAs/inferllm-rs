//! `inferllm-rs bench`: the two measurements of `llama-bench`, reading a prompt and generating.

use forja::DType;
use forja::nn::KvPool;
use inferllm_rs::Model;
use inferllm_rs::model::{Next, Part};
use std::time::Instant;

pub struct Options {
    pub prompt: usize,
    pub tokens: usize,
    pub rounds: usize,
    /// Sequences generated together, besides one alone; 0 for none.
    pub parallel: usize,
    pub cache: Option<DType>,
}

/// Pseudo-random tokens: `llama-bench` also feeds random ones.
fn ids(n: usize, seed: u64, vocabulary: usize) -> Vec<u32> {
    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let next = |_| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x % vocabulary as u64) as u32
    };
    (0..n).map(next).collect()
}

/// Peak resident memory of this process in MiB, on Linux.
fn peak_memory() -> Option<f64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|l| l.starts_with("VmHWM:"))?;
    let kib: f64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kib / 1024.0)
}

/// Prints the tokens per second of each round, after one that is not counted.
pub fn run(model: &Model, o: &Options) {
    let vocabulary = model.vocabulary();
    let time = |name: &str, tokens: usize, f: &dyn Fn(usize)| {
        if tokens == 0 {
            return;
        }
        f(0);
        let speeds: Vec<f64> = (1..=o.rounds)
            .map(|round| {
                let start = Instant::now();
                f(round);
                tokens as f64 / start.elapsed().as_secs_f64()
            })
            .collect();
        let mean = speeds.iter().sum::<f64>() / speeds.len() as f64;
        let list: Vec<String> = speeds.iter().map(|s| format!("{s:.1}")).collect();
        println!("{name}{tokens}: {mean:.1} tokens/s ({})", list.join(" "));
    };
    forja::no_grad(|| {
        time("pp", o.prompt, &|round| {
            let mut s = model.session(o.cache);
            s.reserve(o.prompt);
            model.forward(&ids(o.prompt, round as u64 + 1, vocabulary), &mut s).to_vec();
        });
        time("tg", o.tokens, &|round| {
            let mut s = model.session(o.cache);
            s.reserve(o.tokens);
            for id in ids(o.tokens, round as u64 + 100, vocabulary) {
                model.forward(&[id], &mut s).to_vec();
            }
        });
        if o.parallel > 0 {
            // As `Batch` does it: the first tokens in one step, each with its cache, and the others in a pool.
            time(&format!("tg x{} ", o.parallel), o.tokens * o.parallel, &|round| {
                let text = |i: usize| ids(o.tokens, (round * o.parallel + i) as u64 + 200, vocabulary);
                let texts: Vec<Vec<u32>> = (0..o.parallel).map(text).collect();
                let mut sessions = vec![model.session(o.cache); o.parallel];
                let mut step = |at: usize| {
                    let part = |(t, session)| Part { tokens: &Vec::as_slice(t)[at..at + 1], session, logits: 1 };
                    let mut parts: Vec<Part> = texts.iter().zip(&mut sessions).map(part).collect();
                    model.forward_batch(None, &mut parts).expect("logits of each").to_vec();
                };
                step(0);
                if !model.session(None).can_rewind() {
                    // A recurrent state has no place in a pool.
                    return (1..o.tokens).for_each(step);
                }
                let mut pool = KvPool::new();
                pool.reserve(o.tokens);
                let ids: Vec<usize> = sessions.iter().map(|s| pool.insert(s.caches())).collect();
                for at in 1..o.tokens {
                    let tokens: Vec<u32> = texts.iter().map(|t| t[at]).collect();
                    let next = Next { pool: &mut pool, ids: &ids, tokens: &tokens };
                    model.forward_batch(Some(next), &mut []).expect("logits of each").to_vec();
                }
            });
        }
    });
    if let Some(mib) = peak_memory() {
        println!("peak memory: {mib:.0} MiB");
    }
}
