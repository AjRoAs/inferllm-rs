//! Running a model over a long text: its perplexity and its importance matrix, measured as
//! `llama-perplexity` and `llama-imatrix` do.

use crate::model::observe;
use crate::Model;
use forja::io::Imatrix;
use forja::{DType, Error, Result, Tensor};
use inferllm_base::Tokenizer;

/// The tokens of a text in chunks of `size`, without the last one if it is short. As in llama.cpp,
/// each chunk starts with the BOS token, in place of its first one, if the model uses it.
pub fn chunks(
    tokenizer: &Tokenizer,
    text: &str,
    size: usize,
    most: usize,
) -> Result<Vec<Vec<u32>>> {
    // No more text than needed: a token is at least a byte, and rarely more than 16.
    let enough = most.saturating_mul(size).saturating_mul(16).min(text.len());
    let cut = (enough..=text.len()).find(|&i| text.is_char_boundary(i));
    let mut tokens = tokenizer.encode(&text[..cut.unwrap_or(text.len())], false);
    if tokens.len() / size < most && enough < text.len() {
        tokens = tokenizer.encode(text, false);
    }
    let mut chunks: Vec<Vec<u32>> = tokens
        .chunks_exact(size)
        .take(most)
        .map(<[u32]>::to_vec)
        .collect();
    if chunks.is_empty() {
        return Err(Error::Format(format!(
            "the text has {} tokens: too few for a chunk of {size}",
            tokens.len()
        )));
    }
    if let (true, Some(bos)) = (tokenizer.add_bos, tokenizer.bos) {
        chunks.iter_mut().for_each(|c| c[0] = bos);
    }
    Ok(chunks)
}

/// How well a model predicts a text.
#[derive(Clone, Copy, Debug)]
pub struct Perplexity {
    /// `exp` of the mean of the negative log probabilities of the tokens.
    pub value: f64,
    /// Its standard error.
    pub error: f64,
    /// Tokens predicted.
    pub tokens: usize,
}

/// The perplexity of the second half of every chunk, which has the first half as context.
/// Keys and values are stored as `cache`. `each` gets the value so far after every chunk.
pub fn perplexity(
    model: &Model,
    chunks: &[Vec<u32>],
    cache: Option<DType>,
    mut each: impl FnMut(usize, f64),
) -> Perplexity {
    let (mut sum, mut squares, mut tokens) = (0.0f64, 0.0f64, 0usize);
    forja::no_grad(|| {
        for (i, chunk) in chunks.iter().enumerate() {
            let first = chunk.len() / 2;
            let next = &chunk[first + 1..];
            let logits = model.logits_with(chunk, first, next.len(), cache);
            let ids = next.iter().map(|&t| t as i32).collect();
            let ids = Tensor::from_i32(ids, &[next.len(), 1], logits.device());
            for v in logits.log_softmax(-1).take_along_axis(1, &ids).to_vec() {
                sum -= v as f64;
                squares += (v as f64).powi(2);
            }
            tokens += next.len();
            each(i, (sum / tokens as f64).exp());
        }
    });
    let n = tokens as f64;
    let mean = sum / n;
    let value = mean.exp();
    let error = ((squares / n - mean * mean).max(0.0) / (n - 1.0).max(1.0)).sqrt() * value;
    Perplexity {
        value,
        error,
        tokens,
    }
}

/// The importance matrix of a model over some text. The output matrix is left out unless `output`.
pub fn importance(
    model: &Model,
    chunks: &[Vec<u32>],
    output: bool,
    mut each: impl FnMut(usize),
) -> Result<Imatrix> {
    let mut matrix = Imatrix::new(chunks.first().map_or(1, Vec::len));
    let mut result = Ok(());
    forja::no_grad(|| {
        for (i, chunk) in chunks.iter().enumerate() {
            let see = |name: &str, x: &Tensor| {
                if (output || name.starts_with("blk.")) && result.is_ok() {
                    result = matrix.add(name, x);
                }
            };
            observe(see, || model.logits(chunk, 0, chunk.len()));
            each(i);
        }
    });
    result.map(|()| matrix)
}
