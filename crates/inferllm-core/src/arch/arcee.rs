//! Arcee AFM: LLaMA with a feed-forward layer without a gate, and the square of ReLU.

use super::Arch;
use crate::model::{Activation, Config};
use crate::source::config::fill;
use serde_json::json;

pub(super) const ARCH: Arch = Arch {
    name: "arcee",
    hugging_face: &["arcee"],
    build: |k| Ok(Config { activation: Activation::Relu2, gated: false, ..Config::usual(k)? }),
    interleaved: true,
    defaults: |config| fill(config, json!({"rms_norm_eps": 1e-5})),
    activations: &[("hidden_act", &["relu2"])],
    ..Arch::USUAL
};
