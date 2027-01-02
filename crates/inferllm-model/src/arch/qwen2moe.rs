//! Qwen2-MoE and Qwen1.5-MoE: experts, and one more with a gate that every token goes through.

use super::Arch;
use crate::model::Config;
use crate::source::config;
use forja::io::gguf::Value;

pub(super) const ARCH: Arch = Arch {
    name: "qwen2moe",
    hugging_face: &["qwen2_moe"],
    build: |k| {
        let mut c = Config::usual(k)?;
        // The files for llama.cpp do not say it: it has a fixed value for each architecture.
        if let Some(moe) = c.moe.as_mut().filter(|_| k.get("expert_weights_norm").is_none()) {
            moe.normalize = false;
        }
        Ok(c)
    },
    extra: |s| {
        let shared = config::int(s.config, "shared_expert_intermediate_size");
        Ok(shared.map(|n| ("expert_shared_feed_forward_length", Value::U32(n))).into_iter().collect())
    },
    ..Arch::USUAL
};
