//! dots.llm1: Qwen3 with experts after some usual layers, chosen as in DeepSeek V3.

use super::{Arch, BIAS, COMMON, EXPERTS, experts, router, routed};
use crate::model::Config;
use crate::source::config::{self, fill};
use serde_json::json;

pub(super) const ARCH: Arch = Arch {
    name: "dots1",
    hugging_face: &["dots1"],
    build: |k| {
        let mut c = Config::usual(k)?;
        router(&mut c, k, true, false)?;
        Ok(c)
    },
    defaults: |config| {
        fill(config, json!({"max_position_embeddings": 2048, "rms_norm_eps": 1e-6, "routed_scaling_factor": 1.0,
            "sliding_window": 4096, "max_window_layers": 62}));
        routed(config);
    },
    windows: |c, layers| {
        let late = c["max_window_layers"].as_u64().is_some_and(|first| first < layers as u64);
        if c["layer_types"].is_null() && late && !c["sliding_window"].is_null() {
            return config::refuse("attention with a window");
        }
        config::no_window(c, "full_attention")
    },
    extra: |s| experts(s, true),
    layer: &[EXPERTS, COMMON, &[("post_attention_layernorm", "ffn_norm")]],
    alone: BIAS,
    ..Arch::USUAL
};
