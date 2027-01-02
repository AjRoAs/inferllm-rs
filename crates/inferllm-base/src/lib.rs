//! What the other crates of the engine share: the tokenizer, the metadata that it and the models are read from, and the
//! text that comes out of tokens.

mod nfc;
pub mod stream;
pub mod tokenizer;
pub mod vocabulary;

pub use stream::TextStream;
pub use tokenizer::Tokenizer;

use forja::io::gguf::Value;
use forja::{Error, Result};
use serde_json::Value as Json;
use std::collections::BTreeMap;
use std::path::Path;

pub type Metadata = BTreeMap<String, Value>;

/// A text to read whole.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Passage {
    pub tokens: Vec<u32>,
    /// From which token on it is the second one of a pair: for those that are alone, their length.
    pub second: usize,
}

impl From<Vec<u32>> for Passage {
    fn from(tokens: Vec<u32>) -> Passage {
        Passage { second: tokens.len(), tokens }
    }
}

/// An error of a model file with its reason.
pub fn bad(why: impl std::fmt::Display) -> Error {
    Error::Format(why.to_string())
}

/// A JSON file of Hugging Face.
pub fn read_json(path: &Path) -> Result<Json> {
    let text = std::fs::read(path).map_err(|e| bad(format!("{}: {e}", path.display())))?;
    // Python also writes `Infinity`, which is not JSON: Mamba 2 has one. It goes in as a text.
    let quoted = || {
        let text = String::from_utf8(text.clone()).ok()?.replace(" Infinity", " \"Infinity\"");
        serde_json::from_str(&text).ok()
    };
    serde_json::from_slice(&text).or_else(|e| quoted().ok_or_else(|| bad(format!("{}: {e}", path.display()))))
}
