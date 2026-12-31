//! Qwen2-MoE and Qwen1.5-MoE: experts, and one more with a gate that every token goes through.

use super::Arch;
use crate::model::Config;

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
    ..Arch::USUAL
};
