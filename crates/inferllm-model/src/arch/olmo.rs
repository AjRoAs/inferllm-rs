//! The first OLMo: LayerNorm without weights, and a limit on queries, keys and values in some models.

use super::{Arch, LAYER_EPS, factor};
use crate::model::{Config, NormKind};
use crate::source::config::fill;
use serde_json::json;

pub(super) const ARCH: Arch = Arch {
    name: "olmo",
    hugging_face: &["olmo"],
    build: |k| Ok(Config { norm: NormKind::Plain, clamp: factor(k, "attention.clamp_kqv"), ..Config::usual(k)? }),
    interleaved: true,
    // The class has it fixed.
    defaults: |config| {
        config["layer_norm_eps"] = 1e-5.into();
        fill(config, json!({"max_position_embeddings": 2048}));
    },
    norm_eps: ("layer_norm_eps", LAYER_EPS),
    extra: |s| match s.config["clip_qkv"].is_null() {
        true => Ok(Vec::new()),
        false => Ok(vec![("attention.clamp_kqv", super::need_factor(s, "clip_qkv")?)]),
    },
    ..Arch::USUAL
};
