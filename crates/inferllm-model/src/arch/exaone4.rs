//! EXAONE 4: the norms are after each block, and not before. With a window, which three of every four layers have, the
//! queries and keys of the others do not rotate.

use super::{Arch, olmo2, put_windows};
use crate::model::Config;
use crate::source::config::{self, fill, refuse};
use serde_json::json;

pub(super) const ARCH: Arch = Arch {
    name: "exaone4",
    hugging_face: &["exaone4"],
    build: |k| {
        let mut c = Config { norm_before: false, ..Config::usual(k)? };
        if let Some(window) = k.num("attention.sliding_window").map(|w| w as usize).filter(|&w| w > 0) {
            put_windows(&mut c, k, Some(window), 4);
            c.unrotated = c.windows.iter().map(Option::is_none).collect();
        }
        Ok(c)
    },
    defaults: |config| {
        fill(config, json!({"num_key_value_heads": 32, "max_position_embeddings": 2048, "rms_norm_eps": 1e-5,
            "sliding_window": 4096}));
    },
    windows: |config, layers| {
        if config["sliding_window"].is_null() {
            return config::no_window(config, "full_attention");
        }
        let every = &config["sliding_window_pattern"];
        if config["layer_types"].is_null() && !every.is_null() && *every != 4 && every != "LLLG" {
            return refuse(&format!("sliding_window_pattern {every}"));
        }
        config::window_in_groups(config, layers, 4, false)
    },
    layer: olmo2::LAYER,
    ..Arch::USUAL
};
