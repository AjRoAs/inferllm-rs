//! ERNIE 4.5 without experts: LLaMA, whose files of Hugging Face already have the rows of the queries as GGUF.

use super::Arch;
use crate::source::config::fill;
use serde_json::json;

pub(super) const ARCH: Arch = Arch {
    name: "ernie4_5",
    hugging_face: &["ernie4_5"],
    interleaved: true,
    same_rows: true,
    defaults: |config| {
        fill(config, json!({"num_key_value_heads": 2, "head_dim": 128, "max_position_embeddings": 131072,
            "rms_norm_eps": 1e-5, "rope_theta": 5e5, "tie_word_embeddings": true}));
    },
    ..Arch::USUAL
};
