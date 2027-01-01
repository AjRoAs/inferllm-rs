//! Seed-OSS: LLaMA with biases on queries, keys and values.

use super::{Arch, COMMON};
use crate::model::Config;
use crate::source::config::fill;
use serde_json::json;

pub(super) const ARCH: Arch = Arch {
    name: "seed_oss",
    hugging_face: &["seed_oss"],
    build: |k| Ok(Config { named_by_place: true, ..Config::usual(k)? }),
    defaults: |config| {
        fill(config, json!({"num_key_value_heads": 8, "head_dim": 128, "max_position_embeddings": 524288}));
    },
    layer: &[COMMON, &[("post_attention_layernorm", "post_attention_norm")]],
    ..Arch::USUAL
};
