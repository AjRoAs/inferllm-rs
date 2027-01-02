//! Granite 4 "H": the scales of Granite, and Mamba 2 in place of attention in most layers. The larger ones have experts,
//! beside a feed-forward layer that every token goes through.

use super::{Arch, COMMON, granite, mamba2};
use crate::mamba::Recurrent;
use crate::model::Config;
use crate::source::config::{Pairs, Settings, fill, int, refuse};
use forja::Result;
use forja::io::gguf::Value;
use serde_json::json;

pub(super) const ARCH: Arch = Arch {
    name: "granitehybrid",
    hugging_face: &["granitemoehybrid"],
    kv_heads_by_layer: true,
    build: |k| {
        let mut c = granite::with_scales(k)?;
        let (recurrent, kv_heads) = Recurrent::instead(k, mamba2::shape(k)?)?;
        // So llama.cpp says that nothing rotates.
        if k.get("rope.scaling.finetuned").and_then(Value::as_bool) == Some(false) {
            c.unrotated.fill(true);
        }
        Ok(Config { recurrent, kv_heads: kv_heads.unwrap_or(c.heads), ..c })
    },
    interleaved: true,
    defaults: |config| {
        granite::defaults(config);
        fill(config, json!({"num_local_experts": 8, "num_experts_per_tok": 2, "shared_intermediate_size": 1024,
            "mamba_n_heads": 128, "mamba_n_groups": 1, "mamba_d_state": 256, "mamba_d_conv": 4, "mamba_expand": 2}));
        config["norm_topk_prob"] = true.into();
    },
    windows: |_, _| Ok(None),
    extra,
    layer: &[
        COMMON,
        &[
            ("post_attention_layernorm", "ffn_norm"),
            ("mamba.in_proj", "ssm_in"),
            ("mamba.conv1d", "ssm_conv1d"),
            ("mamba.norm", "ssm_norm"),
            ("mamba.out_proj", "ssm_out"),
            // The first half of the first matrix is the gate. With experts it is as the next two say.
            ("shared_mlp.input_linear", "ffn_up"),
            ("shared_mlp.output_linear", "ffn_down"),
            ("shared_mlp.input_linear", "ffn_up_shexp"),
            ("shared_mlp.output_linear", "ffn_down_shexp"),
            ("block_sparse_moe.input_linear", "ffn_gate_up_exps"),
            ("block_sparse_moe.output_linear", "ffn_down_exps"),
            ("block_sparse_moe.router.layer", "ffn_gate_inp"),
            // As transformers 5 writes it.
            ("block_sparse_moe.router", "ffn_gate_inp"),
        ],
    ],
    alone: &[("mamba.A_log", "ssm_a"), ("mamba.D", "ssm_d"), ("mamba.dt_bias", "ssm_dt.bias")],
    remap: |remap, config| {
        let remap = match int(config, "num_local_experts") {
            Some(1..) => remap.rename("\\.ffn_(up|down)\\.weight$", ".ffn_${1}_shexp.weight")?,
            _ => remap,
        };
        mamba2::with_heads(remap, config)
    },
    ..Arch::USUAL
};

fn extra(s: &Settings) -> Result<Pairs> {
    let c = s.config;
    let all = || vec!["mamba".into(); s.layers as usize];
    let kinds = c["layer_types"].as_array().cloned().unwrap_or_else(all);
    let heads = int(c, "num_key_value_heads").unwrap_or(s.heads);
    let heads = kinds.iter().map(|kind| match kind.as_str() {
        Some("mamba" | "linear_attention") => Ok(Value::U32(0)),
        Some("attention" | "full_attention") => Ok(Value::U32(heads)),
        _ => refuse(&format!("a layer of type {kind}")),
    });
    let shared = s.need("shared_intermediate_size")?;
    let shared = match int(c, "num_local_experts") {
        Some(1..) => ("expert_shared_feed_forward_length", Value::U32(shared)),
        _ => ("feed_forward_length", Value::U32(shared)),
    };
    let mut out = granite::scales(s)?;
    out.extend(mamba2::sizes(s, s.embd.saturating_mul(s.need("mamba_expand")?))?);
    out.extend([
        ("attention.head_count_kv", Value::Array(heads.collect::<Result<_>>()?)),
        ("rope.scaling.finetuned", Value::Bool(c["position_embedding_type"] == "rope")),
        shared,
    ]);
    Ok(out)
}
