//! Mistral Small 3.1 and Ministral 3, whose queries grow with the position.

use super::{Arch, llama};
use crate::source::config::{self, fill};
use serde_json::json;

pub(super) const ARCH: Arch = Arch {
    name: "mistral3",
    hugging_face: &["ministral3"],
    outer: Some(("mistral3", "mistral")),
    build: llama::with_window,
    interleaved: true,
    defaults: |config| match config["model_type"] == "mistral" {
        true => llama::mistral(config),
        false => fill(config, json!({"num_key_value_heads": 8, "head_dim": 128,
            "max_position_embeddings": 262144, "rms_norm_eps": 1e-5,
            "rope_parameters": {"rope_type": "yarn", "rope_theta": 1e6, "factor": 16.0,
                "original_max_position_embeddings": 16384, "beta_fast": 32.0, "beta_slow": 1.0,
                "mscale_all_dim": 1.0, "mscale": 1.0, "llama_4_scaling_beta": 0.1}})),
    },
    query_growth: true,
    windows: |config, _| config::window_everywhere(config),
    ..Arch::USUAL
};
