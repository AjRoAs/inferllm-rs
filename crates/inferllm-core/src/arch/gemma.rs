//! Gemma: the embeddings are scaled, the feed-forward layers have GELU, and the files of Hugging Face have what is added
//! to 1 in the norms. And what Gemma 2 and 3 share.

use super::{Arch, COMMON, Keys, Names};
use crate::model::Config;
use crate::source::config::{Settings, fill, refuse};
use forja::Result;
use forja::io::gguf::Value;
use serde_json::json;

pub(super) const ARCH: Arch = Arch {
    name: "gemma",
    hugging_face: &["gemma"],
    build: usual,
    defaults: |config| {
        fill(config, json!({"hidden_size": 3072, "intermediate_size": 24576, "num_hidden_layers": 28,
            "num_attention_heads": 16, "num_key_value_heads": 16, "head_dim": 256,
            "max_position_embeddings": 8192, "rms_norm_eps": 1e-6, "vocab_size": 256000}));
    },
    // It says `gelu` and means the approximation too.
    activations: &[
        ("hidden_act", &["gelu", "gelu_pytorch_tanh"]),
        ("hidden_activation", &["gelu", "gelu_pytorch_tanh"]),
    ],
    norm_offset: 1.0,
    ..Arch::USUAL
};

/// The only one that Gemma 2 and 3 read.
pub(super) const ACTIVATIONS: &[(&str, &[&str])] = &[("hidden_activation", &["gelu_pytorch_tanh"])];

/// Gemma 2 and 3 also normalize what comes out of each block.
pub(super) const LAYER: &[Names] = &[
    COMMON,
    &[
        ("post_attention_layernorm", "post_attention_norm"),
        ("pre_feedforward_layernorm", "ffn_norm"),
        ("post_feedforward_layernorm", "post_ffw_norm"),
    ],
];

pub(super) fn usual(k: &Keys) -> Result<Config> {
    let mut c = Config::usual(k)?;
    c.gelu = true;
    c.embd_scale = Some((c.embd as f32).sqrt());
    c.logit_cap = k.num("final_logit_softcapping").filter(|&cap| cap != 0.0).map(|cap| cap as f32);
    Ok(c)
}

/// That of Gemma 2 and 3: a `window` in all the layers but the last of each group of `every`, or in those that the file
/// says. The model of `wide` layers, the 27B one, divides by the size of a head as if they filled the embedding.
pub(super) fn windowed(k: &Keys, window: Option<usize>, every: usize, wide: usize) -> Result<Config> {
    let mut c = usual(k)?;
    let window = window.filter(|&w| w > 0);
    match k.get("attention.sliding_window_pattern") {
        Some(Value::Array(each)) => {
            for (w, on) in c.windows.iter_mut().zip(each) {
                *w = window.filter(|_| on.as_bool() == Some(true));
            }
        }
        other => {
            let n = other.and_then(Value::as_u64).map_or(every, |n| n as usize);
            for (i, w) in c.windows.iter_mut().enumerate() {
                *w = window.filter(|_| n == 0 || i % n < n - 1);
            }
        }
    }
    c.score_scale = (c.layers == wide).then(|| 1.0 / ((c.embd / c.heads) as f32).sqrt());
    Ok(c)
}

/// GGUF has no place for what the scores are divided by: it must be what [`windowed`] and llama.cpp take.
pub(super) fn check_scale(s: &Settings, wide: usize) -> Result<()> {
    let taken = if s.layers as usize == wide { s.embd / s.heads } else { s.head };
    match &s.config["query_pre_attn_scalar"] {
        scalar if scalar.as_f64() == Some(taken.into()) => Ok(()),
        scalar => refuse(&format!("query_pre_attn_scalar {scalar}")),
    }
}

/// A limit of [`crate::Config`]: more than 0, or `None` if there is none.
pub(super) fn cap(s: &Settings, key: &'static str) -> Result<Option<(&'static str, Value)>> {
    match s.config[key].as_f64() {
        Some(cap) if cap > 0.0 => Ok(Some((key, Value::F32(cap as f32)))),
        None => Ok(None),
        _ => refuse(&format!("{key} {}", s.config[key])),
    }
}
