//! StarCoder2: LayerNorm, a feed-forward layer without a gate, and biases everywhere.

use super::{Arch, COMMON, LAYER_EPS, layer_norm, put_windows};
use crate::model::{Activation, Config};
use crate::source::config::{self, fill};
use serde_json::json;

pub(super) const ARCH: Arch = Arch {
    name: "starcoder2",
    hugging_face: &["starcoder2"],
    build: |k| {
        let mut c = Config { activation: Activation::Gelu, gated: false, ..layer_norm(k)? };
        // In every layer, if the file says it.
        put_windows(&mut c, k, k.num("attention.sliding_window").map(|w| w as usize), 0);
        Ok(c)
    },
    defaults: |config| {
        fill(config, json!({"num_key_value_heads": 2, "norm_epsilon": 1e-5, "max_position_embeddings": 4096,
            "tie_word_embeddings": true}));
    },
    activations: &[("hidden_act", &["gelu_pytorch_tanh"])],
    norm_eps: ("norm_epsilon", LAYER_EPS),
    windows: |config, _| config::window_everywhere(config),
    layer: &[
        COMMON,
        &[("mlp.c_fc", "ffn_up"), ("mlp.c_proj", "ffn_down"), ("post_attention_layernorm", "ffn_norm")],
    ],
    ..Arch::USUAL
};
