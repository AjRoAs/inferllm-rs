//! The text of Qwen3.5: three of every four layers have the linear attention of [`crate::delta`], and the attention of
//! the others has a gate.

use super::{Arch, COMMON, Keys, whole, with_states};
use crate::delta::DeltaShape;
use crate::model::Config;
use crate::source::config::{self, Pairs, Settings, refuse};
use forja::io::Remap;
use forja::io::gguf::Value;
use forja::{Error, Result, Tensor};
use serde_json::Value as Json;

/// All the norms but that of the linear attention: they are stored as what is added to 1.
pub(super) const NORMS: &str = "(^output|_q|_k|attn|attention)_norm\\.weight$";

pub(super) const LINEAR: &[(&str, &str)] = &[
    // Its files call the norm before the feed-forward layer by the place it has.
    ("post_attention_layernorm", "post_attention_norm"),
    ("linear_attn.out_proj", "ssm_out"),
    ("linear_attn.conv1d", "ssm_conv1d"),
    ("linear_attn.norm", "ssm_norm"),
];

pub(super) const ARCH: Arch = Arch {
    name: "qwen35",
    hugging_face: &["qwen3_5_text"],
    outer: &[("qwen3_5", "qwen3_5_text")],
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
            ("linear_attn.in_proj_qkv", "attn_qkv"),
            ("linear_attn.in_proj_z", "attn_gate"),
            ("linear_attn.in_proj_a", "ssm_alpha"),
            ("linear_attn.in_proj_b", "ssm_beta"),
        ],
        LINEAR,
    ],
    alone: &[("linear_attn.A_log", "ssm_a"), ("linear_attn.dt_bias", "ssm_dt.bias")],
    remap: |remap, config| {
        let remap = remap.map(NORMS, |t| &whole(t) + 1.0)?;
        with_states(by_turns(remap, config)?, config)
    },
    ..Arch::USUAL
};

/// Where a key has several heads, Hugging Face has those of each key together, and GGUF the first one of every key, then the
/// second ones...
pub(super) fn by_turns(remap: Remap, config: &Json) -> Result<Remap> {
    let int = |key: &str| config[key].as_u64().unwrap_or(0) as usize;
    let (keys, heads, key) = (int("linear_num_key_heads"), int("linear_num_value_heads"), int("linear_key_head_dim"));
    if keys == heads || keys == 0 || !heads.is_multiple_of(keys) {
        // `shape` tells what is wrong.
        return Ok(remap);
    }
    let each = heads / keys;
    // `start` rows or columns stay, and the others are of the heads, as many of each one.
    let change = move |t: Tensor, axis: usize, start: usize| -> Tensor {
        let all = t.shape()[axis];
        let fits = all >= start && (all - start).is_multiple_of(heads);
        assert!(fits, "linear attention of other sizes than those of config.json");
        let size = (all - start) / heads;
        let of = |turn: usize| (0..keys).flat_map(move |k| (0..size).map(move |i| (start + (k * each + turn) * size + i) as u32));
        let order: Vec<u32> = (0..start as u32).chain((0..each).flat_map(of)).collect();
        let t = if t.dtype().is_quantized() { whole(t) } else { t };
        t.index_select(axis as isize, &order)
    };
    let queries = 2 * keys * key;
    remap
        .map("\\.(attn_qkv|ssm_conv1d)\\.weight$", move |t| change(t, 0, queries))?
        .map("\\.(attn_gate|ssm_alpha|ssm_beta)\\.weight$|\\.(ssm_a|ssm_dt\\.bias)$", move |t| change(t, 0, 0))?
        .map("\\.ssm_out\\.weight$", move |t| change(t, 1, 0))
}

/// The sizes of the linear attention.
pub(super) fn shape(k: &Keys) -> Result<DeltaShape> {
    let shape = DeltaShape {
        heads: k.int("ssm.time_step_rank")?,
        keys: k.int("ssm.group_count")?,
        grouped: false,
        key: k.int("ssm.state_size")?,
        value: k.int("ssm.inner_size")? / k.int("ssm.time_step_rank")?.max(1),
        kernel: k.int("ssm.conv_kernel")?,
        sigmoid: false,
    };
    if shape.keys * shape.heads * shape.kernel == 0 || !shape.heads.is_multiple_of(shape.keys) {
        let why = "the heads of the linear attention are not so many for each key";
        return Err(Error::Format(why.into()));
    }
    Ok(shape)
}

pub(super) fn linear_attention(s: &Settings) -> Result<Pairs> {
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
