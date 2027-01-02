//! Command R and Aya 23: attention and the feed-forward layer read the same norm, a LayerNorm without a bias, and the
//! logits are scaled.

use super::{Arch, Keys, LAYER_EPS, factor, layer_norm, need_factor, refuse_if};
use crate::model::{Config, Flow};
use crate::source::config::{Pairs, Settings, fill};
use forja::Result;
use serde_json::json;

pub(super) const ARCH: Arch = Arch {
    name: "command-r",
    hugging_face: &["cohere"],
    build: parallel,
    interleaved: true,
    same_rows: true,
    defaults: |config| {
        fill(config, json!({"layer_norm_eps": 1e-5, "logit_scale": 0.0625, "rope_theta": 5e5,
            "max_position_embeddings": 8192, "tie_word_embeddings": true}));
    },
    norm_eps: ("layer_norm_eps", LAYER_EPS),
    extra,
    ..Arch::USUAL
};

pub(super) fn parallel(k: &Keys) -> Result<Config> {
    Ok(Config { flow: Flow::Parallel, logit_scale: factor(k, "logit_scale"), ..layer_norm(k)? })
}

pub(super) fn extra(s: &Settings) -> Result<Pairs> {
    refuse_if(s, "use_qk_norm")?;
    Ok(vec![("logit_scale", need_factor(s, "logit_scale")?)])
}
