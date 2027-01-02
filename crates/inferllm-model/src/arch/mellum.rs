//! Mellum 2: Qwen3 with experts in all its layers, and a window in three of every four, whose positions are not scaled.

use super::{Arch, put_windows, router};
use crate::model::Config;
use crate::source::config::{self, fill, refuse, rope_kind};
use forja::io::gguf::Value;
use forja::nn::Rope;
use serde_json::json;

pub(super) const ARCH: Arch = Arch {
    name: "mellum",
    hugging_face: &["mellum"],
    build: |k| {
        let mut c = Config::usual(k)?;
        if let Some(window) = k.num("attention.sliding_window").map(|w| w as usize).filter(|&w| w > 0) {
            put_windows(&mut c, k, Some(window), 4);
            let base = k.num("rope.freq_base_swa").map_or(c.rope.base, |b| b as f32);
            c.local_rope = Some(Rope { base, scale: 1.0, factors: None, yarn: None, ..c.rope.clone() });
        }
        router(&mut c, k, false, true)?;
        Ok(c)
    },
    defaults: |config| {
        fill(config, json!({"hidden_size": 2304, "intermediate_size": 7168, "num_hidden_layers": 28, "num_attention_heads": 32,
            "num_key_value_heads": 4, "head_dim": 128, "max_position_embeddings": 131072, "rms_norm_eps": 1e-6,
            "sliding_window": 1024, "moe_intermediate_size": 896, "num_experts_per_tok": 8, "norm_topk_prob": true,
            "rope_parameters": {"full_attention": {"rope_type": "default", "rope_theta": 5e5},
                "sliding_attention": {"rope_type": "default", "rope_theta": 1e4}}}));
        if config["num_local_experts"].is_null() {
            fill(config, json!({"num_experts": 64}));
        }
        if config["layer_types"].is_null() {
            config["layer_types"] = vec!["full_attention"; config["num_hidden_layers"].as_u64().unwrap_or(0) as usize].into();
        }
    },
    local_rope: true,
    windows: |config, layers| {
        let windows = config::window_in_groups(config, layers, 4, true)?;
        // llama.cpp's converter reads this key, and transformers does not.
        if windows.is_some() && config["use_sliding_window"] == false {
            return refuse("use_sliding_window = false with layers that have a window");
        }
        Ok(windows)
    },
    extra: |s| {
        let c = s.config;
        if c["mlp_layer_types"].as_array().is_some_and(|all| all.iter().any(|kind| kind != "sparse")) {
            return refuse("a layer without experts");
        }
        for kind in c["layer_types"].as_array().into_iter().flatten().filter_map(|kind| kind.as_str()) {
            if !c["rope_parameters"][kind].is_object() {
                return refuse(&format!("rope_parameters without those of {kind}"));
            }
        }
        if !c["rope_scaling"].is_null() {
            return refuse("rope_scaling");
        }
        let part = s.local["partial_rotary_factor"].as_f64().unwrap_or(1.0);
        if !matches!(rope_kind(s.local), None | Some("default")) || part != 1.0 {
            return refuse("scaling of the positions of the layers with a window");
        }
        let base = s.local["rope_theta"].as_f64().map(|base| ("rope.freq_base_swa", Value::F32(base as f32)));
        Ok(base.into_iter().chain([("feed_forward_length", Value::U32(s.need("intermediate_size")?))]).collect())
    },
    // What guesses several tokens at once.
    remap: |remap, _| remap.exclude("^mtp\\."),
    ..Arch::USUAL
};
