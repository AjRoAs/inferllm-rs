//! The server of language models. What runs them is in inferllm-core, which speak-rs and view-rs use without it.

mod http;
pub mod server;

pub use inferllm_core::*;
