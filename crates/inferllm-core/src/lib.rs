//! Text generation on forja: GGUF and Hugging Face models of the LLaMA family, their tokenizer and sampling.
//!
//! forja provides the generic parts (reading weights, rotary tables, key/value cache, grouped-query
//! attention); this crate adds what only language models need.

pub mod batch;
pub mod chat;
mod delta;
mod dory;
pub mod grammar;
mod jinja;
mod mamba;
pub mod model;
pub mod quantize;
pub mod sample;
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
pub use source::{Lora, Source, gguf_names};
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
    each: impl FnMut(u32),
) -> Vec<u32> {
    generate_with(model, session, tokenizer, sampler, None, prompt, 0, max, each).expect("only a grammar fails")
}

/// [`generate`] after a `text` whose first `read` tokens are in `session` already, and only what
/// `grammar` takes: an error if no token can come next.
#[allow(clippy::too_many_arguments)]
pub fn generate_with(
    model: &Model,
    session: &mut Session,
    tokenizer: &Tokenizer,
    sampler: &mut Sampler,
    grammar: Option<&Grammar>,
    text: &[u32],
    read: usize,
    max: usize,
    mut each: impl FnMut(u32),
) -> forja::Result<Vec<u32>> {
    if max == 0 || text.len() <= read {
        return Ok(Vec::new());
    }
    let mut state = grammar.map(Grammar::state);
    // The model may have more logits than there are tokens: those have no bytes.
    let bytes = |id: usize| tokenizer.bytes(id as u32, false);
    let vocab: Vec<Vec<u8>> = state.iter().flat_map(|_| (0..model.vocabulary()).map(bytes)).collect();
    let mut tokens = text.to_vec();
    forja::no_grad(|| {
        let mut logits = model.forward(&text[read..], session);
        loop {
            let mask = state.as_mut().map(|s| s.allowed_tokens(&vocab, |id| tokenizer.is_end(id)));
            let seen = sampler.sees(&tokens, text.len());
            let id = sampler.sample_with(&logits.to_vec(), seen, mask).0;
            if mask.is_some_and(|mask| !mask[id as usize]) {
                return Err(forja::Error::Format(grammar::NO_TOKEN.into()));
            }
            if tokenizer.is_end(id) {
                break;
            }
            tokens.push(id);
            each(id);
            if let Some(state) = &mut state {
                state.advance(&vocab[id as usize]);
                if state.can_finish() && state.first_bytes().is_empty() {
                    break;
                }
            }
            if tokens.len() - text.len() == max {
                break;
            }
            logits = model.forward(&[id], session);
        }
        Ok(())
    })?;
    Ok(tokens.split_off(text.len()))
}
