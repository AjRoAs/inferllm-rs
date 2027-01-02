//! Nemotron 4 and Minitron: LayerNorm with a bias, half of each head rotates, and a feed-forward layer without a gate with
//! the square of ReLU.

use super::{Arch, LAYER_EPS, layer_norm};
use crate::model::{Activation, Config};
use crate::source::config::fill;
use serde_json::json;

pub(super) const ARCH: Arch = Arch {
    name: "nemotron",
    hugging_face: &["nemotron"],
    build: |k| Ok(Config { activation: Activation::Relu2, gated: false, ..layer_norm(k)? }),
    defaults: |config| fill(config, json!({"norm_eps": 1e-5, "partial_rotary_factor": 0.5})),
    activations: &[("hidden_act", &["relu2"])],
    norm_eps: ("norm_eps", LAYER_EPS),
    partial_rope: true,
    // Hugging Face has what is added to 1.
    norm_offset: 1.0,
    ..Arch::USUAL
};
