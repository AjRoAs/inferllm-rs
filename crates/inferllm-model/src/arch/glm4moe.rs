//! GLM-4.5, 4.6 and 4.7: half of each head rotates, and experts after some usual layers, chosen as in DeepSeek V3.

use super::{Arch, BIAS, COMMON, EXPERTS, experts, glm4, router, routed};
use crate::model::Config;
use crate::source::config::fill;
use serde_json::json;

pub(super) const ARCH: Arch = Arch {
    name: "glm4moe",
    hugging_face: &["glm4_moe"],
    build: |k| {
        let mut c = (glm4::ARCH.build)(k)?;
        router(&mut c, k, true, false)?;
        Ok(Config { named_by_place: true, ..c })
    },
    defaults: |config| {
        fill(config, json!({"num_key_value_heads": 8, "max_position_embeddings": 131072, "rms_norm_eps": 1e-5,
            "partial_rotary_factor": 0.5, "moe_intermediate_size": 1408, "num_experts_per_tok": 8, "n_shared_experts": 1,
            "n_routed_experts": 128, "routed_scaling_factor": 1.0, "first_k_dense_replace": 1, "norm_topk_prob": true}));
        routed(config);
    },
    partial_rope: true,
    extra: |s| experts(s, true),
    layer: &[EXPERTS, &[("post_attention_layernorm", "post_attention_norm")], COMMON],
    alone: BIAS,
    ..Arch::USUAL
};
