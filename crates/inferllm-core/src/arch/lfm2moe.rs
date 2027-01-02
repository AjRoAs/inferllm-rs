//! LFM2 with experts: a sigmoid and a bias choose them, in all the layers but the first ones.

use super::{Arch, lfm2, need_factor, router};
use crate::source::config::fill;
use forja::io::gguf::Value;
use serde_json::json;

pub(super) const ARCH: Arch = Arch {
    name: "lfm2moe",
    hugging_face: &["lfm2_moe"],
    outer: None,
    build: |k| {
        let mut c = (lfm2::ARCH.build)(k)?;
        router(&mut c, k, true, true)?;
        Ok(c)
    },
    defaults: |config| {
        fill(config, json!({"intermediate_size": 7168, "moe_intermediate_size": 1792, "num_dense_layers": 2, "num_experts": 32,
            "num_experts_per_tok": 4, "routed_scaling_factor": 1.0, "norm_topk_prob": true}));
        (lfm2::ARCH.defaults)(config);
    },
    extra: |s| {
        let mut all = lfm2::convolutions(s, &["full_attention"])?;
        all.extend([
            ("feed_forward_length", Value::U32(s.need("intermediate_size")?)),
            ("leading_dense_block_count", Value::U32(s.need("num_dense_layers")?)),
            ("expert_weights_scale", need_factor(s, "routed_scaling_factor")?),
            ("expert_gating_func", Value::U32(2)),
        ]);
        Ok(all)
    },
    // Each one has the names of Mixtral.
    first: |remap| remap.rename("\\.feed_forward\\.experts\\.", ".block_sparse_moe.experts."),
    layer: &[lfm2::ARCH.layer[0], lfm2::ARCH.layer[1], &[("feed_forward.gate", "ffn_gate_inp")]],
    alone: &[("feed_forward.expert_bias", "exp_probs_b.bias")],
    ..lfm2::ARCH
};
