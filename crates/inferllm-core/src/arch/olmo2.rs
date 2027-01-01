//! OLMo 2 and 3: the norms are after each block and not before, and those of queries and keys are of all the heads together.
//! OLMo 3 has a window in three of every four layers, whose positions are not scaled.

use super::{Arch, COMMON, Names, put_windows};
use crate::model::Config;
use crate::source::config::{self, fill, refuse, rope_kind};
use forja::io::gguf::Value;
use forja::nn::Rope;
use serde_json::json;

pub(super) const ARCH: Arch = Arch {
    name: "olmo2",
    hugging_face: &["olmo2", "olmo3"],
    build: |k| {
        let mut c = Config { norm_before: false, ..Config::usual(k)? };
        if let Some(window) = k.num("attention.sliding_window").map(|w| w as usize).filter(|&w| w > 0) {
            put_windows(&mut c, k, Some(window), 4);
            let base = k.num("rope.freq_base_swa").map_or(c.rope.base, |b| b as f32);
            c.local_rope = Some(Rope { base, scale: 1.0, factors: None, yarn: None, ..c.rope.clone() });
        }
        Ok(c)
    },
    defaults: |config| {
        fill(config, json!({"max_position_embeddings": 2048, "rms_norm_eps": 1e-5}));
        if config["model_type"] == "olmo3" {
            fill(config, json!({"rope_theta": 5e5, "sliding_window": 4096}));
        }
    },
    local_rope: true,
    windows: |config, layers| match config["model_type"] == "olmo3" {
        true => config::window_in_groups(config, layers, 4, true),
        false => config::no_window(config, "full_attention"),
    },
    extra: |s| {
        if !matches!(rope_kind(s.local), None | Some("default")) {
            return refuse("scaling of the positions of the layers with a window");
        }
        let base = s.local["rope_theta"].as_f64().map(|base| ("rope.freq_base_swa", Value::F32(base as f32)));
        Ok(base.into_iter().collect())
    },
    layer: LAYER,
    ..Arch::USUAL
};

/// Both norms are after their blocks.
pub(super) const LAYER: &[Names] = &[
    COMMON,
    &[("post_attention_layernorm", "post_attention_norm"), ("post_feedforward_layernorm", "post_ffw_norm")],
];
