//! Tools of the tests of `Batch`.

use crate::small::{Dir, setup, write_heads};
use inferllm_rs::batch::{Batch, Event, Request};
use inferllm_rs::{Model, Sampler, Source, Tokenizer, generate};
use std::collections::BTreeMap;

pub fn open(name: &str) -> (Model, Tokenizer) {
    open_heads(name, 4, 2)
}

/// With one head of 64 values it takes a cache in `Q8_0`.
pub fn open_heads(name: &str, heads: usize, kv_heads: usize) -> (Model, Tokenizer) {
    let dir = Dir::new(name);
    write_heads(&dir, heads, kv_heads);
    let source = Source::open(&dir.0, &setup()).unwrap();
    let mut model = source.load().unwrap();
    model.config.context = 4096;
    (model, source.tokenizer().unwrap())
}

/// `n` tokens that depend on `seed`.
pub fn tokens(n: usize, seed: u64) -> Vec<u32> {
    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let next = |_| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x % 258) as u32
    };
    (0..n).map(next).collect()
}

pub fn greedy(prompt: Vec<u32>, max: usize) -> Request {
    Request { prompt, max, sampler: Sampler::greedy(), ignore_end: false, grammar: None, strengths: None, mark: None }
}

#[allow(dead_code)]
pub fn alone(model: &Model, tokenizer: &Tokenizer, prompt: &[u32], max: usize, mut s: Sampler) -> Vec<u32> {
    generate(model, &mut model.session(None), tokenizer, &mut s, prompt, max, |_| {})
}

#[derive(Debug, Default)]
pub struct Got {
    pub cached: usize,
    pub tokens: Vec<u32>,
    pub last: Option<Event>,
}

pub type All = BTreeMap<u64, Got>;

pub fn step(batch: &mut Batch, all: &mut All) {
    for (id, event) in forja::no_grad(|| batch.step()) {
        let got = all.entry(id).or_default();
        assert!(got.last.is_none(), "{event:?} after the end");
        match event {
            Event::Start { cached } => got.cached = cached,
            Event::Logprob(_) | Event::Prompt(_) => {}
            Event::Token(token) => got.tokens.push(token),
            last => got.last = Some(last),
        }
    }
}

pub fn finish(batch: &mut Batch, all: &mut All) {
    let mut steps = 0;
    while !batch.is_idle() {
        step(batch, all);
        steps += 1;
        assert!(steps < 5000, "it does not end");
    }
}

