//! Text generation on forja: GGUF and Hugging Face models of the LLaMA family, their tokenizer and sampling.
//!
//! forja provides the generic parts (reading weights, rotary tables, key/value cache, grouped-query
//! attention); this crate adds what only language models need.

mod arch;
pub mod batch;
pub mod chat;
mod delta;
mod dory;
pub mod grammar;
mod jinja;
mod latent;
mod mamba;
pub mod model;
pub mod quantize;
mod rwkv;
pub mod sample;
pub mod source;
pub mod diffusion;
pub mod stream;
pub mod template;
pub mod text;
mod thinking;
mod nfc;
pub mod tokenizer;

pub use arch::{architectures, load_architecture};
pub use batch::Batch;
pub use chat::Chat;
pub use grammar::Grammar;
pub use model::{Config, Model, Passage, Pooling, RopeScaling, Session, normalize};
pub use sample::{Sampler, TokenLogprob};
pub use source::{Lora, Naming, Source, gguf_names};
pub use stream::TextStream;
pub use template::Template;
pub use thinking::Thinking;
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
    generate_with(model, session, tokenizer, sampler, None, prompt, 0, max, each).unwrap_or_else(|e| panic!("{e}"))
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
    let each = |id| {
        each(id);
        true
    };
    generate_until(model, session, tokenizer, sampler, grammar, text, read, max, each)
}

/// [`generate_with`] that ends when `each` says `false`, after the token that it got.
#[allow(clippy::too_many_arguments)]
pub fn generate_until(
    model: &Model,
    session: &mut Session,
    tokenizer: &Tokenizer,
    sampler: &mut Sampler,
    grammar: Option<&Grammar>,
    text: &[u32],
    read: usize,
    max: usize,
    mut each: impl FnMut(u32) -> bool,
) -> forja::Result<Vec<u32>> {
    if max == 0 || text.len() <= read {
        return Ok(Vec::new());
    }
    let whole;
    let text = match read {
        0 => {
            whole = model.prompt(text.to_vec())?;
            &whole[..]
        }
        _ => text,
    };
    let mut state = grammar.map(Grammar::state);
    // The model may have more logits than there are tokens: those have no bytes.
    let bytes = |id: usize| tokenizer.bytes(id as u32, false);
    let vocab: Vec<Vec<u8>> = state.iter().flat_map(|_| (0..model.vocabulary()).map(bytes)).collect();
    let mut tokens = text.to_vec();
    forja::no_grad(|| {
        let mut logits = model.forward(&text[read..], session);
        loop {
            let mask = state.as_mut().filter(|s| !s.is_waiting()).map(|s| s.allowed_tokens(&vocab, |id| tokenizer.is_end(id)));
            let id = sampler.sample_with(&logits.to_vec(), &tokens, text.len(), mask).0;
            if mask.is_some_and(|mask| !mask[id as usize]) {
                return Err(forja::Error::Format(state.as_ref().expect("it gave the mask").stuck().into()));
            }
            if tokenizer.is_end(id) {
                break;
            }
            tokens.push(id);
            if !each(id) {
                break;
            }
            if let Some(state) = &mut state {
                state.accept(id, &vocab[id as usize]);
                if state.is_over() {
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
