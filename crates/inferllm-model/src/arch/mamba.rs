//! Mamba 1: every layer is one of [`crate::mamba`], with neither attention nor a feed-forward layer.

use super::{Arch, Keys, with_states};
use crate::mamba::{MambaShape, Place, Recurrent, RecurrentKind};
use crate::model::Config;
use crate::source::Metadata;
use crate::source::config::{int, need};
use forja::Result;
use forja::io::gguf::Value;
use serde_json::Value as Json;

pub(super) const ARCH: Arch = Arch {
    name: "mamba",
    hugging_face: &["mamba"],
    build: |k| {
        let (embd, layers) = (k.int("embedding_length")?, k.int("block_count")?);
        let or = |key: &str, usual: usize| k.num(key).map_or(usual, |v| v as usize);
        let mut c = Config::plain(k.arch.name, layers, embd, or("context_length", 4096));
        c.eps = k.num("attention.layer_norm_rms_epsilon").unwrap_or(1e-5) as f32;
        c.recurrent = Some(Recurrent { kind: RecurrentKind::Mamba(shape(k)?), layers: vec![true; layers], place: Place::Alone });
        Ok(c)
    },
    translate,
    root: "backbone",
    layer: &[&[
        ("norm", "attn_norm"),
        ("mixer.in_proj", "ssm_in"),
        ("mixer.conv1d", "ssm_conv1d"),
        ("mixer.x_proj", "ssm_x"),
        ("mixer.dt_proj", "ssm_dt"),
        ("mixer.out_proj", "ssm_out"),
    ]],
    alone: &[("mixer.A_log", "ssm_a"), ("mixer.D", "ssm_d")],
    outside: &[("backbone.embeddings", "token_embd"), ("backbone.norm_f", "output_norm"), ("lm_head", "output")],
    remap: with_states,
    ..Arch::USUAL
};

/// The sizes of the layers.
pub(super) fn shape(k: &Keys) -> Result<MambaShape> {
    let embd = k.int("embedding_length")?;
    let or = |key: &str, usual: usize| k.num(key).map_or(usual, |v| v as usize);
    Ok(MambaShape {
        inner: or("ssm.inner_size", embd * 2),
        state: or("ssm.state_size", 16),
        conv: or("ssm.conv_kernel", 4),
        dt_rank: or("ssm.time_step_rank", embd.div_ceil(16)),
        norms: None,
    })
}

fn translate(arch: &Arch, config: &Json) -> Result<Metadata> {
    let embd = need(config, "hidden_size")?;
    let or = |key: &str, usual: u32| int(config, key).unwrap_or(usual);
    let sizes = [
        ("block_count", need(config, "num_hidden_layers")?),
        ("embedding_length", embd),
        ("context_length", or("max_position_embeddings", 4096)),
        ("ssm.inner_size", or("intermediate_size", embd.saturating_mul(or("expand", 2)))),
        ("ssm.state_size", or("state_size", 16)),
        ("ssm.conv_kernel", or("conv_kernel", 4)),
        ("ssm.time_step_rank", or("time_step_rank", embd.div_ceil(16))),
    ];
    let eps = config["layer_norm_epsilon"].as_f64().unwrap_or(1e-5);
    let mut out: Metadata = sizes.map(|(key, v)| (format!("{}.{key}", arch.name), Value::U32(v))).into();
    out.insert(format!("{}.attention.layer_norm_rms_epsilon", arch.name), Value::F32(eps as f32));
    out.insert("general.architecture".into(), Value::String(arch.name.into()));
    Ok(out)
}
