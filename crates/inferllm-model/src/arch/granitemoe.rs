//! Granite 3 and 4 with experts, and maybe one more that every token goes through.

use super::{Arch, COMMON, granite};
use crate::source::config::{self, fill};
use forja::io::gguf::Value;
use serde_json::json;

pub(super) const ARCH: Arch = Arch {
    name: "granitemoe",
    hugging_face: &["granitemoe", "granitemoeshared"],
    defaults: |config| {
        fill(config, json!({"rms_norm_eps": 1e-6, "num_local_experts": 8, "num_experts_per_tok": 2}));
        (granite::ARCH.defaults)(config);
        config["norm_topk_prob"] = true.into();
    },
    extra: |s| {
        let mut out = (granite::ARCH.extra)(s)?;
        let shared = config::int(s.config, "shared_intermediate_size").filter(|&n| n > 0);
        out.extend(shared.map(|n| ("expert_shared_feed_forward_length", Value::U32(n))));
        Ok(out)
    },
    layer: &[
        &[
            ("block_sparse_moe.router.layer", "ffn_gate_inp"),
            ("shared_mlp.input_linear", "ffn_up_shexp"),
            ("shared_mlp.output_linear", "ffn_down_shexp"),
            ("post_attention_layernorm", "ffn_norm"),
        ],
        COMMON,
    ],
    alone: &[
        ("block_sparse_moe.input_linear.weight", "ffn_gate_up_exps.weight"),
        ("block_sparse_moe.output_linear.weight", "ffn_down_exps.weight"),
    ],
    ..granite::ARCH
};
