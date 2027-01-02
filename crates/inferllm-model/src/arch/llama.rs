//! LLaMA, the first Mistral, which has a window, and Mixtral, which has experts.

use super::{Arch, Keys};
use crate::model::Config;
use crate::source::config::{self, fill};
use forja::Result;
use serde_json::{Value as Json, json};

pub(super) const ARCH: Arch = Arch {
    name: "llama",
    hugging_face: &["llama", "mistral", "mixtral"],
    build: with_window,
    interleaved: true,
    defaults: |config| {
        if config["model_type"] == "mistral" {
            mistral(config);
        }
        // Mixtral does not say it, and always does it.
        if !config["norm_topk_prob"].is_boolean() {
            config["norm_topk_prob"] = true.into();
        }
    },
    windows: |config, _| match config["model_type"] == "llama" {
        true => config::no_window(config, "full_attention"),
        false => config::window_everywhere(config),
    },
    ..Arch::USUAL
};

pub(super) fn mistral(config: &mut Json) {
    fill(config, json!({"num_key_value_heads": 8, "max_position_embeddings": 131072, "rms_norm_eps": 1e-6,
        "sliding_window": 4096}));
}

/// The window of a file is that of every layer. llama.cpp reads all the text instead.
pub(super) fn with_window(k: &Keys) -> Result<Config> {
    let mut c = Config::usual(k)?;
    if let Some(window) = k.num("attention.sliding_window").map(|w| w as usize).filter(|&w| w > 0) {
        c.windows.fill(Some(window));
    }
    Ok(c)
}
