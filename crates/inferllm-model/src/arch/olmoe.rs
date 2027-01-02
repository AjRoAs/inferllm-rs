//! OLMoE: queries and keys are normalized with all their heads together, and experts.

use super::{Arch, router};
use crate::model::Config;
use crate::source::config::{self, fill};
use serde_json::json;

pub(super) const ARCH: Arch = Arch {
    name: "olmoe",
    hugging_face: &["olmoe"],
    build: |k| {
        let mut c = Config::usual(k)?;
        router(&mut c, k, false, false)?;
        Ok(c)
    },
    defaults: |config| {
        fill(config, json!({"max_position_embeddings": 4096, "rms_norm_eps": 1e-5, "num_experts": 64,
            "num_experts_per_tok": 8}));
    },
    extra: |s| match s.config["clip_qkv"].is_null() {
        // It goes after the norm, and GGUF has nothing for it.
        true => Ok(Vec::new()),
        false => config::refuse("clip_qkv"),
    },
    ..Arch::USUAL
};
