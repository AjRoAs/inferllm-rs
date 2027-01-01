//! The text of Qwen3.5: three of every four layers have the linear attention of [`crate::delta`], and the attention of
//! the others has a gate.

use super::{Arch, COMMON, Keys, whole, with_states};
use crate::delta::DeltaShape;
use crate::model::Config;
use crate::source::config::{self, Pairs, Settings, refuse};
use forja::io::gguf::Value;
use forja::{Error, Result};
use serde_json::Value as Json;

pub(super) const ARCH: Arch = Arch {
    name: "qwen35",
    hugging_face: &["qwen3_5_text"],
    outer: Some(("qwen3_5", "qwen3_5_text")),
    build: |k| {
        let mut c = Config::usual(k)?;
        let shape = shape(k)?;
        let every = k.num("full_attention_interval").map_or(4, |n| n as usize).max(1);
        let linear = match k.get("attention.recurrent_layers") {
            Some(Value::Array(each)) if each.len() >= c.layers => {
                each.iter().take(c.layers).map(|on| on.as_bool() == Some(true)).collect()
            }
            _ => (1..=c.layers).map(|i| i % every != 0).collect(),
        };
        c.delta = Some((shape, linear));
        c.named_by_place = true;
        Ok(c)
    },
    partial_rope: true,
    windows: |config, _| config::no_window(config, "linear_attention"),
    extra: linear_attention,
    layer: &[
        COMMON,
        &[
            // Its files call the norm before the feed-forward layer by the place it has.
            ("post_attention_layernorm", "post_attention_norm"),
            ("linear_attn.in_proj_qkv", "attn_qkv"),
            ("linear_attn.in_proj_z", "attn_gate"),
            ("linear_attn.in_proj_a", "ssm_alpha"),
            ("linear_attn.in_proj_b", "ssm_beta"),
            ("linear_attn.out_proj", "ssm_out"),
            ("linear_attn.conv1d", "ssm_conv1d"),
            ("linear_attn.norm", "ssm_norm"),
        ],
    ],
    alone: &[("linear_attn.A_log", "ssm_a"), ("linear_attn.dt_bias", "ssm_dt.bias")],
    // All the norms but that of the linear attention are stored as what is added to 1.
    remap: |remap, config| {
        with_states(remap.map("(^output|_q|_k|attn|attention)_norm\\.weight$", |t| &whole(t) + 1.0)?, config)
    },
    ..Arch::USUAL
};

/// The sizes of the linear attention.
pub(super) fn shape(k: &Keys) -> Result<DeltaShape> {
    let shape = DeltaShape {
        heads: k.int("ssm.time_step_rank")?,
        key: k.int("ssm.state_size")?,
        value: k.int("ssm.inner_size")? / k.int("ssm.time_step_rank")?.max(1),
        kernel: k.int("ssm.conv_kernel")?,
    };
    if shape.heads != k.int("ssm.group_count")? || shape.heads * shape.kernel == 0 {
        let why = "linear attention with several values for each key is not supported";
        return Err(Error::Format(why.into()));
    }
    Ok(shape)
}

fn linear_attention(s: &Settings) -> Result<Pairs> {
    if s.config["attn_output_gate"] == false {
        return refuse("attention without a gate");
    }
    let heads = s.need("linear_num_value_heads")?;
    let every = s.config["full_attention_interval"].as_u64().unwrap_or(4) as u32;
    let sizes = [
        ("ssm.conv_kernel", s.need("linear_conv_kernel_dim")?),
        ("ssm.state_size", s.need("linear_key_head_dim")?),
        ("ssm.group_count", s.need("linear_num_key_heads")?),
        ("ssm.time_step_rank", heads),
        ("ssm.inner_size", s.need("linear_value_head_dim")?.saturating_mul(heads)),
        ("full_attention_interval", every),
    ];
    let mut all = Vec::from(sizes.map(|(key, v)| (key, Value::U32(v))));
    if let Some(kinds) = s.config["layer_types"].as_array() {
        let linear = kinds.iter().map(|kind| Value::Bool(kind == "linear_attention"));
        all.push(("attention.recurrent_layers", Value::Array(linear.collect())));
    }
    let sections = s.rope["mrope_section"].as_array();
    let sections = sections.map(|s| s.iter().filter_map(Json::as_i64).collect());
    let sections: Vec<i64> = sections.unwrap_or(vec![11, 11, 10]);
    let sections = sections.into_iter().chain([0]).map(|n| Value::I32(n as i32));
    all.push(("rope.dimension_sections", Value::Array(sections.collect())));
    Ok(all)
}
