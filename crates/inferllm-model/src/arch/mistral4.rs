//! Mistral Small 4: DeepSeek V2, with latent attention and experts chosen by a softmax, whose queries grow with the position.

use super::{Arch, deepseek2, routed};
use crate::source::config::{self, fill};
use forja::io::gguf::Value;
use serde_json::json;

/// How much the queries grow in all the models that there are.
const GROWTH: f32 = 0.1;

pub(super) const ARCH: Arch = Arch {
    name: "mistral4",
    hugging_face: &["mistral4"],
    // In the list after Mistral 3, which is the text of those that do not say it.
    outer: &[("mistral3", "mistral4")],
    build: |k| {
        let mut c = deepseek2::latent(k)?;
        if k.get("attention.temperature_scale").is_none() {
            // The converter of llama.cpp leaves it out, and so do the published files: llama.cpp gives other logits than
            // transformers after the positions that YaRN starts from.
            c.query_growth = Some((GROWTH, c.yarn.trained)).filter(|(_, length)| *length > 0);
        }
        Ok(c)
    },
    partial_rope: true,
    query_growth: true,
    defaults: |config| {
        fill(config, json!({"n_routed_experts": 128, "n_shared_experts": 1, "num_experts_per_tok": 4,
            "moe_intermediate_size": 2048, "first_k_dense_replace": 0, "norm_topk_prob": true, "n_group": 1, "topk_group": 1,
            "routed_scaling_factor": 1.0, "kv_lora_rank": 256, "q_lora_rank": 1024, "qk_nope_head_dim": 64,
            "qk_rope_head_dim": 64, "v_head_dim": 128, "max_position_embeddings": 1048576, "rms_norm_eps": 1e-6,
            "rope_parameters": {"rope_type": "yarn", "rope_theta": 10000.0, "factor": 128.0,
                "original_max_position_embeddings": 8192, "beta_fast": 32.0, "beta_slow": 1.0, "mscale_all_dim": 1.0,
                "mscale": 1.0, "llama_4_scaling_beta": 0.1}}));
        routed(config);
    },
    extra: |s| {
        let (c, rope) = (s.config, s.rope);
        if config::rope_kind(rope) != Some("yarn") {
            return config::refuse("mistral4 without YaRN");
        }
        let (Some(beta), Some(length)) = (rope["llama_4_scaling_beta"].as_f64(), config::int(rope, "original_max_position_embeddings")) else {
            return config::refuse("mistral4 without llama_4_scaling_beta or original_max_position_embeddings");
        };
        let (still, turned) = (s.need("qk_nope_head_dim")?, s.need("qk_rope_head_dim")?);
        let part = f64::from(turned) / f64::from(still + turned);
        if rope["partial_rotary_factor"].as_f64().is_some_and(|p| (p - part).abs() > 1e-6) {
            return config::refuse(&format!("partial_rotary_factor {} with heads of {still} and {turned}", rope["partial_rotary_factor"]));
        }
        let num = |key: &str| config::int(c, key).unwrap_or(1);
        if num("topk_group") < num("n_group") {
            return config::refuse("experts from some of their groups");
        }
        let mut out = deepseek2::sizes(s, false)?;
        // Also if it is 0: without it, they grow.
        out.extend([("attention.temperature_scale", Value::F32(beta as f32)), ("attention.temperature_length", Value::U32(length))]);
        Ok(out)
    },
    ..deepseek2::ARCH
};
