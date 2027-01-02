//! GLM-4 0414: norms before and after each block, half of each head rotates, and the gate of the feed-forward layer is in
//! the matrix of what it multiplies.

use super::{Arch, COMMON};
use crate::model::Config;
use crate::source::config::fill;
use forja::io::gguf::Value;
use forja::Error;
use serde_json::json;

pub(super) const ARCH: Arch = Arch {
    name: "glm4",
    hugging_face: &["glm4"],
    build: |k| {
        // The converter orders the rows of the models that read images in another way.
        let sections = k.get("rope.dimension_sections").and_then(Value::as_array);
        if sections.is_some_and(|s| s.iter().any(|n| n.as_f64() != Some(0.0))) {
            return Err(Error::Format("glm4 with positions of several axes is not supported".into()));
        }
        Config::usual(k)
    },
    interleaved: true,
    same_rows: true,
    defaults: |config| {
        fill(config, json!({"num_key_value_heads": 2, "head_dim": 128, "max_position_embeddings": 131072,
            "rms_norm_eps": 1.5625e-7, "partial_rotary_factor": 0.5}));
    },
    partial_rope: true,
    layer: &[&[("mlp.gate_up_proj", "ffn_up"), ("post_attention_layernorm", "ffn_norm")], COMMON],
    ..Arch::USUAL
};
