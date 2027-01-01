//! StableLM 3B, StableLM 2 and Stable Code: LLaMA with LayerNorm, in which only a part of each head rotates. Attention and
//! the feed-forward layer are side by side in some.

use super::{Arch, LAYER_EPS, gptneox, layer_norm, refuse_if};
use crate::model::{Config, Flow};
use crate::source::config::fill;
use serde_json::json;

pub(super) const ARCH: Arch = Arch {
    name: "stablelm",
    hugging_face: &["stablelm"],
    build: |k| {
        let flow = if gptneox::in_parallel(k) { Flow::Parallel } else { Flow::Serial };
        Ok(Config { flow, ..layer_norm(k)? })
    },
    defaults: |config| {
        fill(config, json!({"num_key_value_heads": 32, "layer_norm_eps": 1e-5, "partial_rotary_factor": 0.25,
            "use_parallel_residual": false}));
    },
    norm_eps: ("layer_norm_eps", LAYER_EPS),
    partial_rope: true,
    extra: |s| {
        refuse_if(s, "qk_layernorm")?;
        gptneox::parallel_key(s)
    },
    ..Arch::USUAL
};
