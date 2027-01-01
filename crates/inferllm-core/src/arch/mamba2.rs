//! Mamba 2: every layer is one of [`crate::mamba`], with neither attention nor a feed-forward layer.

use super::{Arch, Keys, RMS_EPS, whole, with_states};
use crate::mamba::{Mamba2Shape, Place, Recurrent, RecurrentKind};
use crate::model::Config;
use crate::source::Metadata;
use crate::source::config::{Pairs, Settings, int, need, refuse};
use forja::Result;
use forja::io::Remap;
use forja::io::gguf::Value;
use serde_json::Value as Json;

pub(super) const ARCH: Arch = Arch {
    name: "mamba2",
    hugging_face: &["mamba2"],
    build: |k| {
        let (embd, layers) = (k.int("embedding_length")?, k.int("block_count")?);
        let context = k.int("context_length").unwrap_or(4096);
        Ok(Config {
            eps: k.num(RMS_EPS).unwrap_or(1e-5) as f32,
            recurrent: Some(Recurrent { kind: shape(k)?, layers: vec![true; layers], place: Place::Alone }),
            ..Config::plain(k.arch.name, layers, embd, context)
        })
    },
    translate,
    root: "backbone",
    layer: &[&[
        ("norm", "attn_norm"),
        ("mixer.in_proj", "ssm_in"),
        ("mixer.conv1d", "ssm_conv1d"),
        ("mixer.norm", "ssm_norm"),
        ("mixer.out_proj", "ssm_out"),
    ]],
    alone: &[("mixer.A_log", "ssm_a"), ("mixer.D", "ssm_d"), ("mixer.dt_bias", "ssm_dt.bias")],
    outside: &[("backbone.embeddings", "token_embd"), ("backbone.norm_f", "output_norm"), ("lm_head", "output")],
    remap: with_heads,
    ..Arch::USUAL
};

/// The sizes of the Mamba 2 layers, which llama.cpp writes with the keys of Mamba 1: the rank is the number of heads.
pub(super) fn shape(k: &Keys) -> Result<RecurrentKind> {
    Ok(RecurrentKind::Mamba2(Mamba2Shape {
        inner: k.int("ssm.inner_size")?,
        state: k.int("ssm.state_size")?,
        conv: k.int("ssm.conv_kernel")?,
        heads: k.int("ssm.time_step_rank")?,
        groups: k.int("ssm.group_count").unwrap_or(1),
        eps: k.num("ssm.norm_epsilon").filter(|&eps| eps > 0.0).or_else(|| k.num(RMS_EPS)).unwrap_or(1e-5) as f32,
        normed: true,
    }))
}

/// [`with_states`], and the decay and the skip of each head with one more axis and the norm by groups, as in llama.cpp.
pub(super) fn with_heads(remap: Remap, config: &Json) -> Result<Remap> {
    let groups = int(config, "mamba_n_groups").or(int(config, "n_groups")).unwrap_or(8) as usize;
    let remap = with_states(remap, config)?.map("\\.ssm_[ad]$", |t| whole(t).unsqueeze(1))?;
    remap.map("\\.ssm_norm\\.weight$", move |t| match t.len().checked_rem(groups) {
        Some(0) => whole(t.clone()).reshape(&[groups, t.len() / groups]),
        // Loading it says what is wrong.
        _ => t,
    })
}

/// Refuses limits to the length of a step, which llama.cpp does not have either.
pub(super) fn no_limits(config: &Json) -> Result<()> {
    let limits = &config["time_step_limit"];
    // `Infinity` is not JSON, and this is how transformers writes it since version 5.
    let infinite = limits[1] == "Infinity" || limits[1]["__float__"] == "Infinity";
    if limits.is_null() || limits[0] == 0.0 && infinite { Ok(()) } else { refuse(&format!("time_step_limit {limits}")) }
}

/// Those sizes of a model that also has attention, whose `config.json` has them after `mamba_`.
pub(super) fn sizes(s: &Settings, inner: u32) -> Result<Pairs> {
    let heads = s.need("mamba_n_heads")?;
    let size = &s.config["mamba_d_head"];
    if heads == 0 || !inner.is_multiple_of(heads) || size.as_u64().is_some_and(|size| size != u64::from(inner / heads)) {
        return refuse(&format!("{heads} heads of {size} values for {inner}"));
    }
    no_limits(s.config)?;
    Ok(vec![
        ("ssm.inner_size", Value::U32(inner)),
        ("ssm.state_size", Value::U32(s.need("mamba_d_state")?)),
        ("ssm.conv_kernel", Value::U32(s.need("mamba_d_conv")?)),
        ("ssm.time_step_rank", Value::U32(heads)),
        ("ssm.group_count", Value::U32(s.need("mamba_n_groups")?)),
    ])
}

fn translate(arch: &Arch, config: &Json) -> Result<Metadata> {
    let embd = need(config, "hidden_size")?;
    let or = |key: &str, usual: u32| int(config, key).unwrap_or(usual);
    let (heads, head_dim) = (or("num_heads", 128), or("head_dim", 64));
    let inner = embd.saturating_mul(or("expand", 2));
    if heads.checked_mul(head_dim) != Some(inner) {
        return refuse(&format!("{heads} heads of {head_dim} values for {inner}"));
    }
    if config["hidden_act"].as_str().is_some_and(|a| a != "silu") {
        return refuse(&format!("hidden_act {}", config["hidden_act"]));
    }
    no_limits(config)?;
    let sizes = [
        ("block_count", need(config, "num_hidden_layers")?),
        ("embedding_length", embd),
        // It has none. llama.cpp writes the same.
        ("context_length", or("max_position_embeddings", 1 << 20)),
        ("ssm.inner_size", inner),
        ("ssm.state_size", or("state_size", 128)),
        ("ssm.conv_kernel", or("conv_kernel", 4)),
        ("ssm.time_step_rank", heads),
        ("ssm.group_count", or("n_groups", 8)),
    ];
    let eps = config["layer_norm_epsilon"].as_f64().unwrap_or(1e-5);
    let mut out: Metadata = sizes.map(|(key, v)| (format!("{}.{key}", arch.name), Value::U32(v))).into();
    out.insert(format!("{}.{RMS_EPS}", arch.name), Value::F32(eps as f32));
    out.insert("general.architecture".into(), Value::String(arch.name.into()));
    Ok(out)
}
