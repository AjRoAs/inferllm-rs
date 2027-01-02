//! LLaDA-MoE: OLMoE that writes by diffusion, with each head of its queries and keys normalized apart.

use super::{Arch, masked, masks, router};
use crate::source::config::{fill, refuse};
use forja::io::gguf::Value;
use serde_json::json;

pub(super) const ARCH: Arch = Arch {
    name: "llada-moe",
    // Its `model_type` is that of LLaDA: see `arch_of`.
    hugging_face: &["llada_moe"],
    both_ways: true,
    build: |k| {
        let mut c = masked(k)?;
        router(&mut c, k, false, false)?;
        Ok(c)
    },
    defaults: |config| {
        fill(config, json!({"moe_intermediate_size": config["expert_intermediate_size"], "rms_norm_eps": 1e-5}));
        // Its class does not, whatever the file says.
        config["norm_topk_prob"] = false.into();
    },
    extra: |s| {
        let c = s.config;
        let some = c["moe_layer_freq"].as_array().is_some_and(|each| each.iter().any(|f| *f != 1));
        if some || c["shared_expert_intermediate_size"].as_u64().is_some_and(|n| n > 0) || !c["clip_qkv"].is_null() {
            return refuse("LLaDA-MoE with layers without experts, with shared ones or with clip_qkv");
        }
        let mut out = masks(s, 156895, false)?;
        out.push(("expert_feed_forward_length", Value::U32(s.need("moe_intermediate_size")?)));
        Ok(out)
    },
    ..Arch::USUAL
};
