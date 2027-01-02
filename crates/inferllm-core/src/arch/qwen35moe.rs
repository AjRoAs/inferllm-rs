//! The text of the Qwen3.5 with experts: the layers of Qwen3.5, and the experts of Qwen2-MoE in all of them.

use super::{Arch, qwen2moe, qwen35};
use crate::source::config::fill;
use serde_json::json;

pub(super) const ARCH: Arch = Arch {
    name: "qwen35moe",
    hugging_face: &["qwen3_5_moe_text"],
    outer: Some(("qwen3_5_moe", "qwen3_5_moe_text")),
    // `config.json` does not say it, because they always are so.
    defaults: |config| fill(config, json!({"norm_topk_prob": true})),
    extra: |s| Ok([qwen35::linear_attention(s)?, (qwen2moe::ARCH.extra)(s)?].concat()),
    ..qwen35::ARCH
};
