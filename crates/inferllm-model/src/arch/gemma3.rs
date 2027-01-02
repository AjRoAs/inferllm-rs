//! The text of Gemma 3: a window in five of every six layers, which have positions of their own.

use super::{Arch, gemma};
use crate::source::config::{self, fill, refuse, rope_kind};
use forja::io::gguf::Value;
use forja::nn::Rope;
use serde_json::json;

/// Layers of the 27B model.
const WIDE: usize = 62;

pub(super) const ARCH: Arch = Arch {
    name: "gemma3",
    hugging_face: &["gemma3_text"],
    outer: Some(("gemma3", "gemma3_text")),
    build: |k| {
        let window = k.num("attention.sliding_window").map(|w| w as usize);
        let mut c = gemma::windowed(k, window, 6, WIDE)?;
        c.local_rope = window.is_some_and(|w| w > 0).then(|| Rope {
            base: k.num("rope.freq_base_swa").unwrap_or(10000.0) as f32,
            // The file scales only the others.
            scale: 1.0,
            yarn: None,
            ..c.rope.clone()
        });
        Ok(c)
    },
    defaults: |config| {
        fill(config, json!({"hidden_size": 2304, "intermediate_size": 9216,
            "num_hidden_layers": 26, "num_attention_heads": 8, "num_key_value_heads": 4,
            "head_dim": 256, "max_position_embeddings": 131072, "rms_norm_eps": 1e-6,
            "vocab_size": 262208, "query_pre_attn_scalar": 256, "sliding_window": 4096,
            "rope_theta": 1e6, "rope_local_base_freq": 1e4}));
    },
    activations: gemma::ACTIVATIONS,
    local_rope: true,
    windows: |config, layers| config::window_in_groups(config, layers, 6, true),
    extra: |s| {
        gemma::check_scale(s, WIDE)?;
        let key = "attn_logit_softcapping";
        if s.config[key].is_number() {
            return refuse(&format!("{key} {}", s.config[key]));
        }
        if !matches!(rope_kind(s.local), None | Some("default")) {
            return refuse("scaling of the positions of the layers with a window");
        }
        let base = s.local["rope_theta"].as_f64().or(s.config["rope_local_base_freq"].as_f64());
        let mut all = vec![("rope.freq_base_swa", Value::F32(base.unwrap_or(1e4) as f32))];
        all.extend(gemma::cap(s, "final_logit_softcapping")?);
        Ok(all)
    },
    layer: gemma::LAYER,
    norm_offset: 1.0,
    ..Arch::USUAL
};
