//! Phi-1, Phi-1.5 and Phi-2: attention and the feed-forward layer, which has no gate, read the same LayerNorm. Everything
//! has a bias, and only a part of each head rotates.

use super::{Arch, COMMON, LAYER_EPS, layer_norm, refuse_if};
use crate::model::{Activation, Config, Flow};
use crate::source::config::fill;
use serde_json::json;

pub(super) const ARCH: Arch = Arch {
    name: "phi2",
    hugging_face: &["phi"],
    build: |k| Ok(Config { flow: Flow::Parallel, activation: Activation::Gelu, gated: false, ..layer_norm(k)? }),
    defaults: |config| {
        fill(config, json!({"layer_norm_eps": 1e-5, "partial_rotary_factor": 0.5, "max_position_embeddings": 2048}));
    },
    activations: &[("hidden_act", &["gelu_new", "gelu_pytorch_tanh"])],
    norm_eps: ("layer_norm_eps", LAYER_EPS),
    partial_rope: true,
    extra: |s| refuse_if(s, "qk_layernorm").map(|()| Vec::new()),
    layer: &[COMMON, &[("self_attn.dense", "attn_output"), ("mlp.fc1", "ffn_up"), ("mlp.fc2", "ffn_down")]],
    outside: &[("model.embed_tokens", "token_embd"), ("model.final_layernorm", "output_norm"), ("lm_head", "output")],
    ..Arch::USUAL
};
