//! `inferllm-rs bench`: the two measurements of `llama-bench`, reading a prompt and generating.

use forja::{DType, Device};
use inferllm_rs::Model;
use std::time::Instant;

pub struct Options {
    pub prompt: usize,
    pub tokens: usize,
    pub rounds: usize,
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
pub fn run(model: &Model, device: &Device, o: &Options) {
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
        println!("{}", device.name());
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
    });
    if let Some(mib) = peak_memory() {
        println!("peak memory: {mib:.0} MiB");
    }
}
