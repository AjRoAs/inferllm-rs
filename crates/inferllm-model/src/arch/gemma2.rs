//! Gemma 2: a window in every other layer, and a smooth limit on the scores of attention and on the logits.

use super::{Arch, gemma};
use crate::source::config::{self, fill, refuse};
use serde_json::json;

/// Layers of the 27B model.
const WIDE: usize = 46;

pub(super) const ARCH: Arch = Arch {
    name: "gemma2",
    hugging_face: &["gemma2"],
    build: |k| {
        let window = k.num("attention.sliding_window").map_or(4096, |w| w as usize);
        let mut c = gemma::windowed(k, Some(window), 2, WIDE)?;
        c.score_cap = Some(k.num("attn_logit_softcapping").unwrap_or(50.0) as f32);
        if k.num("final_logit_softcapping").is_none() {
            c.logit_cap = Some(30.0);
        }
        Ok(c)
    },
    defaults: |config| {
        fill(config, json!({"hidden_size": 2304, "intermediate_size": 9216, "num_hidden_layers": 26,
            "num_attention_heads": 8, "num_key_value_heads": 4, "head_dim": 256,
            "max_position_embeddings": 8192, "rms_norm_eps": 1e-6, "vocab_size": 256000,
            "query_pre_attn_scalar": 256, "sliding_window": 4096,
            "final_logit_softcapping": 30.0, "attn_logit_softcapping": 50.0}));
    },
    activations: gemma::ACTIVATIONS,
    windows: |config, layers| config::window_in_groups(config, layers, 2, false),
    extra: |s| {
        gemma::check_scale(s, WIDE)?;
        let caps = ["attn_logit_softcapping", "final_logit_softcapping"].map(|key| match gemma::cap(s, key)? {
            Some(cap) => Ok(cap),
            None => refuse(&format!("{key} {}", s.config[key])),
        });
        caps.into_iter().collect()
    },
    layer: gemma::LAYER,
    norm_offset: 1.0,
    ..Arch::USUAL
};
