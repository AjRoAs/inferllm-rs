//! The engine and the server of language models under one name: what runs the models is in inferllm-core, which speak-rs
//! and view-rs use without the server, in inferllm-server.

pub use inferllm_core::*;
pub use inferllm_server as server;
