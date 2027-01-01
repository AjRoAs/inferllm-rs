//! Command A with experts (North): Cohere 2 whose first layers have no experts and always rotate, and the mean of the
//! experts chosen and of those that every token goes through.

use super::{Arch, COMMON, EXPERTS, Keys, LAYER_EPS, RMS_EPS, cohere2, command_r, put_windows, router};
use crate::model::NormKind;
use crate::source::config::{self, fill};
use forja::Error;
use forja::io::gguf::Value;
use serde_json::{Value as Json, json};

pub(super) const ARCH: Arch = Arch {
    name: "cohere2moe",
    hugging_face: &["cohere2_moe"],
    build: |k: &Keys| {
        let mut c = command_r::parallel(k)?;
        if let Some(eps) = k.num(RMS_EPS).filter(|&eps| eps != 0.0) {
            (c.norm, c.eps) = (NormKind::Rms, eps as f32);
        }
        let Some(Value::Array(_)) = k.get("attention.sliding_window_pattern") else {
            return Err(Error::Format("cohere2moe without attention.sliding_window_pattern is not supported".into()));
        };
        put_windows(&mut c, k, Some(k.int("attention.sliding_window")?), 4);
        router(&mut c, k, true, false)?;
        let moe = c.moe.as_mut().expect("checked by the router");
        moe.mean = true;
        let dense = moe.dense;
        c.unrotated = c.windows.iter().enumerate().map(|(i, w)| w.is_none() && i >= dense).collect();
        Ok(c)
    },
    defaults: |config| {
        fill(config, json!({"intermediate_size": 22528, "head_dim": 128, "num_experts": 8, "num_experts_per_tok": 2,
            "num_shared_experts": 0, "expert_selection_fn": "softmax", "norm_topk_prob": true,
            "prefix_dense_sliding_window_pattern": 1, "sliding_window_pattern": 4, "first_k_dense_replace": 0}));
        (cohere2::ARCH.defaults)(config);
        let num = |key: &str| config[key].as_u64().unwrap_or(0);
        let (layers, dense) = (num("num_hidden_layers"), num("first_k_dense_replace"));
        let (first, rest) = (num("prefix_dense_sliding_window_pattern").max(1), num("sliding_window_pattern").max(1));
        if config["layer_types"].is_null() {
            let kind = |i: u64| if i < dense { (i + 1) % first } else { (i - dense + 1) % rest };
            let kinds = (0..layers).map(|i| if kind(i) != 0 { "sliding_attention" } else { "full_attention" });
            config["layer_types"] = kinds.collect::<Vec<_>>().into();
        }
        if config["mlp_layer_types"].is_null() {
            let kinds = (0..layers).map(|i| if i < dense { "dense" } else { "sparse" });
            config["mlp_layer_types"] = kinds.collect::<Vec<_>>().into();
        }
    },
    windows: |c, layers| {
        // The file always says which ones.
        let each = config::window_in_groups(c, layers, 4, false)?;
        let windows = |k: &Json| k.as_array().into_iter().flatten().map(|k| k == "sliding_attention").collect();
        Ok(each.map(|(window, _)| (window, Some(windows(&c["layer_types"])))))
    },
    extra: |s| {
        let c = s.config;
        let kinds: Vec<&str> = c["mlp_layer_types"].as_array().into_iter().flatten().filter_map(Json::as_str).collect();
        let dense = kinds.iter().take_while(|&&k| k == "dense").count();
        if kinds.len() != s.layers as usize || kinds[dense..].iter().any(|&k| k != "sparse") {
            return config::refuse(&format!("mlp_layer_types {}", c["mlp_layer_types"]));
        }
        // GGUF has no place for these.
        if dense > 0 && c["prefix_dense_sliding_window_pattern"] != 1 {
            return config::refuse("prefix_dense_sliding_window_pattern other than 1");
        }
        let (each, shared) = (s.need("intermediate_size")?, s.need("num_shared_experts")?);
        if shared > 0 && c["shared_expert_combination_strategy"].as_str().is_some_and(|how| how != "average") {
            return config::refuse("shared_expert_combination_strategy other than average");
        }
        let (kind, sums) = match c["expert_selection_fn"].as_str() {
            // Of the logits of the chosen ones: their part of a whole softmax, made to add up to 1.
            Some("softmax") => (1, true),
            Some("sigmoid") => (2, c["norm_topk_prob"] == true),
            _ => return config::refuse(&format!("expert_selection_fn {}", c["expert_selection_fn"])),
        };
        let mut out = command_r::extra(s)?;
        out.extend([
            ("feed_forward_length", Value::U32(config::int(c, "prefix_dense_intermediate_size").unwrap_or(each))),
            ("expert_feed_forward_length", Value::U32(each)),
            ("expert_shared_count", Value::U32(shared)),
            ("expert_shared_feed_forward_length", Value::U32(each * shared)),
            ("leading_dense_block_count", Value::U32(dense as u32)),
            ("expert_gating_func", Value::U32(kind)),
            ("expert_weights_norm", Value::Bool(sums)),
        ]);
        out.extend(c["rms_norm_eps"].as_f64().map(|eps| (RMS_EPS, Value::F32(eps as f32))));
        Ok(out)
    },
    norm_eps: ("layer_norm_eps", LAYER_EPS),
    layer: &[EXPERTS, COMMON],
    ..cohere2::ARCH
};
