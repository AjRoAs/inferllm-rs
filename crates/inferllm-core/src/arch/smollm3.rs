//! SmolLM3: LLaMA whose queries and keys do not rotate in the last of every four layers.

use super::Arch;
use crate::model::Config;
use crate::source::config::{fill, int, refuse};
use forja::io::gguf::Value;
use serde_json::{Value as Json, json};

pub(super) const ARCH: Arch = Arch {
    name: "smollm3",
    hugging_face: &["smollm3"],
    build: |k| {
        let mut c = Config::usual(k)?;
        // llama.cpp writes the key and does not read it.
        c.unrotated = match k.get("attention.rope_pattern") {
            Some(Value::Array(on)) if on.len() >= c.layers => on.iter().take(c.layers).map(|on| on.as_bool() == Some(false)).collect(),
            _ => (1..=c.layers).map(|i| i % 4 == 0).collect(),
        };
        Ok(c)
    },
    interleaved: true,
    defaults: |config| {
        fill(config, json!({"num_key_value_heads": 4, "max_position_embeddings": 32768, "rope_theta": 2e6,
            "tie_word_embeddings": true}));
    },
    extra: |s| {
        // In spite of its name, the list has a 1 for the layers that rotate.
        let on = match (&s.config["no_rope_layers"], int(s.config, "no_rope_layer_interval").unwrap_or(4)) {
            (Json::Array(each), _) if each.len() == s.layers as usize => each.iter().map(|on| *on != 0).collect(),
            (Json::Null, every @ 1..) => (1..=s.layers).map(|i| i % every != 0).collect::<Vec<_>>(),
            (other, every) => return refuse(&format!("no_rope_layers {other} with no_rope_layer_interval {every}")),
        };
        Ok(vec![("attention.rope_pattern", Value::Array(on.into_iter().map(Value::Bool).collect()))])
    },
    ..Arch::USUAL
};
