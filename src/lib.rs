//! Offline text translation with OPUS-MT (Marian) models, on forja.
//!
//! [`Translator::translate`] takes a whole text and keeps its lines, URLs, markup and numbers;
//! [`Translator::sentences`] gives the bare output of the model, the same as transformers.

mod document;
pub mod marian;
mod numbers;
mod protect;
mod search;
mod text;
mod translator;

pub use document::{Options, Output, Warning};
pub use protect::Protector;
pub use search::{Hypothesis, Search};
pub use text::split_sentences;
pub use translator::Translator;

use std::path::PathBuf;

#[derive(Debug)]
pub enum Error {
    File(PathBuf, std::io::Error),
    Model(String),
    /// A sentence with more tokens than the model has positions.
    TooLong {
        tokens: usize,
        limit: usize,
    },
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::File(path, e) => write!(f, "{}: {e}", path.display()),
            Error::Model(m) => write!(f, "{m}"),
            Error::TooLong { tokens, limit } => write!(f, "sentence of {tokens} tokens; the model takes {limit}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<forja::Error> for Error {
    fn from(e: forja::Error) -> Error {
        Error::Model(e.to_string())
    }
}

/// A language of the pair, where it matters: abbreviations, number formats and number words.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Language {
    Spanish,
    English,
    Other,
}

impl Language {
    pub fn from_code(code: &str) -> Language {
        match code.to_ascii_lowercase().split(['-', '_']).next().unwrap_or("") {
            "es" | "spa" => Language::Spanish,
            "en" | "eng" => Language::English,
            _ => Language::Other,
        }
    }
}
