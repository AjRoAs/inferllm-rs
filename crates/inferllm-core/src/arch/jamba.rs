//! Jamba: Mamba 1 with three more norms in place of attention in most layers, no positions, and experts in some layers
//! in the larger ones.

use super::{Arch, COMMON, RMS_EPS, mamba, with_states};
use crate::mamba::{MambaShape, Recurrent, RecurrentKind};
use crate::model::Config;
use crate::source::config::{Pairs, Settings, fill, int, refuse};
use forja::Result;
use forja::io::gguf::Value;
use serde_json::json;

pub(super) const ARCH: Arch = Arch {
    name: "jamba",
    hugging_face: &["jamba"],
    kv_heads_by_layer: true,
    build: |k| {
        let mut c = Config::usual(k)?;
        let eps = k.num(RMS_EPS).unwrap_or(1e-6) as f32;
        let kind = RecurrentKind::Mamba(MambaShape { norms: Some(eps), ..mamba::shape(k)? });
        let (recurrent, kv_heads) = Recurrent::instead(k, kind)?;
        c.unrotated.fill(true);
        if let Some(moe) = &mut c.moe {
            moe.normalize = false;
        }
        Ok(Config { recurrent, kv_heads: kv_heads.unwrap_or(c.heads), ..c })
    },
    defaults: |config| {
        fill(config, json!({"num_key_value_heads": 8, "num_experts": 16, "num_experts_per_tok": 2,
            "expert_layer_period": 2, "expert_layer_offset": 1, "attn_layer_period": 8, "attn_layer_offset": 4,
            "mamba_d_state": 16, "mamba_d_conv": 4, "mamba_expand": 2, "max_position_embeddings": 262144}));
        // One expert is a usual feed-forward layer.
        if config["num_experts"] == 1 {
            config["num_experts"] = 0.into();
        }
    },
    windows: |_, _| Ok(None),
    extra,
    layer: &[
        COMMON,
        &[
            ("pre_ff_layernorm", "ffn_norm"),
            ("mamba.in_proj", "ssm_in"),
            ("mamba.conv1d", "ssm_conv1d"),
            ("mamba.x_proj", "ssm_x"),
            ("mamba.dt_proj", "ssm_dt"),
            ("mamba.out_proj", "ssm_out"),
            ("mamba.dt_layernorm", "ssm_dt_norm"),
            ("mamba.b_layernorm", "ssm_b_norm"),
            ("mamba.c_layernorm", "ssm_c_norm"),
            ("feed_forward.router", "ffn_gate_inp"),
            ("feed_forward.gate_proj", "ffn_gate"),
            ("feed_forward.up_proj", "ffn_up"),
            ("feed_forward.down_proj", "ffn_down"),
        ],
    ],
    alone: &[("mamba.A_log", "ssm_a"), ("mamba.D", "ssm_d")],
    outside: &[("model.embed_tokens", "token_embd"), ("model.final_layernorm", "output_norm"), ("lm_head", "output")],
    remap: |remap, config| {
        let from = "^model\\.layers\\.(\\d+)\\.feed_forward\\.experts\\.(\\d+)\\.(gate|up|down)_proj\\.";
        with_states(remap.rename(from, "blk.$1.ffn_$3.$2.")?, config)
    },
    ..Arch::USUAL
};

fn extra(s: &Settings) -> Result<Pairs> {
    let c = s.config;
    if c["mamba_proj_bias"] == true {
        return refuse("mamba_proj_bias");
    }
    let (period, offset) = (s.need("attn_layer_period")?, s.need("attn_layer_offset")?);
    if offset >= period {
        return refuse(&format!("attention in layer {offset} of each {period}"));
    }
    let heads = int(c, "num_key_value_heads").unwrap_or(s.heads);
    let heads = (0..s.layers).map(|i| Value::U32(if i % period == offset { heads } else { 0 }));
    Ok(vec![
        ("attention.head_count_kv", Value::Array(heads.collect())),
        ("ssm.inner_size", Value::U32(s.embd.saturating_mul(s.need("mamba_expand")?))),
        ("ssm.state_size", Value::U32(s.need("mamba_d_state")?)),
        ("ssm.conv_kernel", Value::U32(s.need("mamba_d_conv")?)),
        ("ssm.time_step_rank", Value::U32(int(c, "mamba_dt_rank").unwrap_or(s.embd.div_ceil(16)))),
    ])
}
