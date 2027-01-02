//! Flint: Qwen3 with experts after some usual layers, which a sigmoid chooses, and one more that every token goes through.
//! Each head can also attend to nothing, and the layers without a window do not rotate.

use super::{Arch, put_windows, router};
use crate::model::Config;
use crate::source::config::{self, fill, refuse};
use forja::Error;
use forja::io::gguf::Value;
use serde_json::{Value as Json, json};

pub(super) const ARCH: Arch = Arch {
    name: "flint",
    hugging_face: &["flint"],
    build: |k| {
        let mut c = Config::usual(k)?;
        let list = |key: &str| match k.get(key) {
            Some(Value::Array(all)) if all.len() >= c.layers => Ok(all),
            _ => Err(Error::Format(format!("flint without {key} for each layer is not supported"))),
        };
        list("attention.sliding_window_pattern")?;
        let rotates = list("attention.rope_pattern")?;
        c.unrotated = rotates.iter().take(c.layers).map(|on| on.as_bool() != Some(true)).collect();
        let window = k.int("attention.sliding_window")?;
        if window == 0 {
            return Err(Error::Format("flint with a window of 0 is not supported".into()));
        }
        put_windows(&mut c, k, Some(window), 4);
        router(&mut c, k, true, true)?;
        Ok(Config { sinks: true, ..c })
    },
    defaults: |config| {
        fill(config, json!({"hidden_size": 2048, "intermediate_size": 6144, "num_hidden_layers": 49, "num_attention_heads": 32,
            "num_key_value_heads": 4, "head_dim": 128, "max_position_embeddings": 262144, "rms_norm_eps": 1e-6,
            "sliding_window": 513, "moe_intermediate_size": 512, "shared_expert_intermediate_size": 1024, "num_experts": 256,
            "num_experts_per_tok": 6, "norm_topk_prob": true}));
        if config["mlp_only_layers"].is_null() {
            config["mlp_only_layers"] = json!([0, 1]);
        }
        if config["layer_types"].is_null() {
            let layers = config["num_hidden_layers"].as_u64().unwrap_or(0);
            let all = |i: u64| i < 2 || i % 4 == 1 || i == layers - 1;
            let kinds = (0..layers).map(|i| if all(i) { "full_attention" } else { "sliding_attention" });
            config["layer_types"] = kinds.collect::<Vec<_>>().into();
        }
    },
    translate: |arch, config| {
        // Those without experts have to be the first ones, as in llama.cpp.
        let dense = config["mlp_only_layers"].as_array().map_or(0, Vec::len);
        if (0..dense).any(|i| config["mlp_only_layers"][i] != i) {
            return refuse(&format!("mlp_only_layers {}", config["mlp_only_layers"]));
        }
        let mut others = config.clone();
        others["mlp_only_layers"] = Json::Null;
        let mut out = config::usual(arch, &others)?;
        out.insert(format!("{}.leading_dense_block_count", arch.name), Value::U32(dense as u32));
        Ok(out)
    },
    windows: |config, layers| {
        // The file always says which ones.
        let windows = config::window_in_groups(config, layers, 4, false)?;
        Ok(windows.map(|(window, _)| (window, Some(windowed(config)))))
    },
    extra: |s| {
        let c = s.config;
        for (key, known) in [("router_score_function", "sigmoid"), ("softmax_type", "learnable")] {
            if !c[key].is_null() && c[key] != known {
                return refuse(&format!("{key} {}", c[key]));
            }
        }
        // transformers does not read these, and llama.cpp's converter does.
        if c["router_expert_bias"] == true || c["use_sliding_window"] == false {
            return refuse("router_expert_bias = true, or use_sliding_window = false,");
        }
        let rotates = windowed(c);
        if let Some(still) = c["no_rope_layer_indices"].as_array()
            && (0..rotates.len()).any(|i| still.iter().any(|at| *at == i) == rotates[i])
        {
            return refuse("no_rope_layer_indices other than the layers without a window");
        }
        let (each, shared) = (s.need("moe_intermediate_size")?, s.need("shared_expert_intermediate_size")?);
        Ok(vec![
            ("feed_forward_length", Value::U32(s.need("intermediate_size")?)),
            ("expert_shared_count", Value::U32(shared / each.max(1))),
            ("expert_shared_feed_forward_length", Value::U32(shared)),
            ("expert_weights_scale", Value::F32(1.0)),
            ("expert_gating_func", Value::U32(2)),
            ("attention.rope_pattern", Value::Array(rotates.into_iter().map(Value::Bool).collect())),
        ])
    },
    // The published files have the first name, and transformers the other one.
    alone: &[("self_attn.softmax_offset", "attn_sinks.weight"), ("self_attn.sinks", "attn_sinks.weight")],
    ..Arch::USUAL
};

/// The layers that have a window.
fn windowed(config: &Json) -> Vec<bool> {
    config["layer_types"].as_array().into_iter().flatten().map(|kind| kind == "sliding_attention").collect()
}
