//! Text generation on forja: GGUF and Hugging Face models of the LLaMA family, their tokenizer and sampling.
//!
//! forja provides the generic parts (reading weights, rotary tables, key/value cache, grouped-query
//! attention); this crate adds what only language models need.

pub mod batch;
pub mod chat;
mod delta;
pub mod grammar;
mod http;
mod jinja;
mod mamba;
pub mod model;
pub mod quantize;
pub mod sample;
pub mod server;
pub mod source;
pub mod speculate;
pub mod stream;
pub mod template;
pub mod text;
pub mod tokenizer;

pub use batch::Batch;
pub use chat::Chat;
pub use grammar::Grammar;
pub use model::{Config, Model, RopeScaling, Session};
pub use sample::{Sampler, TokenLogprob};
pub use source::{Source, gguf_names};
pub use speculate::{SpeculativeStats, generate_speculative};
pub use stream::TextStream;
pub use template::Template;
pub use tokenizer::Tokenizer;

/// Generates up to `max` tokens after `prompt`, stopping at an end token, and calls `each` with
/// every new one. Returns the generated ids.
pub fn generate(
    model: &Model,
    session: &mut Session,
    tokenizer: &Tokenizer,
    sampler: &mut Sampler,
    prompt: &[u32],
    max: usize,
    mut each: impl FnMut(u32),
) -> Vec<u32> {
    let mut out = Vec::new();
    if max == 0 || prompt.is_empty() {
        return out;
    }
    forja::no_grad(|| {
        let mut logits = model.forward(prompt, session);
        loop {
            let id = sampler.sample(&logits.to_vec());
            if tokenizer.is_end(id) {
                break;
            }
            out.push(id);
            each(id);
            if out.len() == max {
                break;
            }
            logits = model.forward(&[id], session);
        }
    });
    out
}
