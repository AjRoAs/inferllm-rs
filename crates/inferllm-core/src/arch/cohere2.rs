//! Command R7B and Command A: Command R with a window in three of every four layers. The others read all the text, and
//! their queries and keys do not rotate.

use super::{Arch, LAYER_EPS, command_r, put_windows};
use crate::source::config::{self, fill};
use serde_json::json;

pub(super) const ARCH: Arch = Arch {
    name: "cohere2",
    hugging_face: &["cohere2"],
    build: |k| {
        let mut c = command_r::parallel(k)?;
        put_windows(&mut c, k, Some(k.int("attention.sliding_window")?), 4);
        c.unrotated = c.windows.iter().map(Option::is_none).collect();
        Ok(c)
    },
    interleaved: true,
    same_rows: true,
    defaults: |config| {
        fill(config, json!({"layer_norm_eps": 1e-5, "logit_scale": 0.0625, "sliding_window": 4096,
            "max_position_embeddings": 8192, "tie_word_embeddings": true}));
    },
    norm_eps: ("layer_norm_eps", LAYER_EPS),
    windows: |config, layers| config::window_in_groups(config, layers, 4, false),
    extra: command_r::extra,
    ..Arch::USUAL
};
