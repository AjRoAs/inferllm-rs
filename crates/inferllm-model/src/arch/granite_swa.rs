//! Granite Swash: Granite 4 whose heads can also attend to nothing, with a window in most of the layers, and maybe experts as
//! in Granite MoE. GGUF has one name for both.

use super::{Arch, COMMON, granite, granitemoe, put_windows};
use crate::source::config::{self, fill};
use forja::Error;
use forja::io::gguf::Value;
use serde_json::{Value as Json, json};

pub(super) const ARCH: Arch = Arch {
    name: "granite_swa",
    hugging_face: &["granite_swa", "granitemoe_swa"],
    build: |k| {
        let mut c = granite::with_scales(k)?;
        let no = |what: &str| Err(Error::Format(format!("granite_swa {what} is not supported")));
        // Of a list with a value for each layer, those that are `on`.
        let each = |key: &str, on: bool| match k.get(key) {
            Some(Value::Array(all)) if all.len() == c.layers => Some(all.iter().map(|v| v.as_bool() == Some(on)).collect::<Vec<_>>()),
            _ => None,
        };
        if each("attention.sliding_window_pattern", true).is_none() {
            return no("without an attention.sliding_window_pattern of all its layers");
        }
        let window = k.int("attention.sliding_window")?;
        if window == 0 {
            return no("with a window of 0");
        }
        // Without the list all of them rotate.
        if k.get("attention.rope_pattern").is_some() {
            let Some(still) = each("attention.rope_pattern", false) else { return no("with an attention.rope_pattern of other layers") };
            c.unrotated = still;
        }
        put_windows(&mut c, k, Some(window), 4);
        c.sinks = true;
        Ok(c)
    },
    defaults: |config| {
        if config["model_type"] == "granitemoe_swa" {
            // That of the class: without experts that every token goes through.
            fill(config, json!({"shared_intermediate_size": 0}));
            (granitemoe::ARCH.defaults)(config);
        } else {
            fill(config, json!({"num_key_value_heads": 4, "max_position_embeddings": 8192, "rms_norm_eps": 1e-5,
                "tie_word_embeddings": true}));
            (granite::ARCH.defaults)(config);
        }
        fill(config, json!({"sliding_window": 128}));
        if config["layer_types"].is_null() {
            let layers = config["num_hidden_layers"].as_u64().unwrap_or(0);
            let kinds = (0..layers).map(|i| if i % 4 == 0 { "full_attention" } else { "sliding_attention" });
            config["layer_types"] = kinds.collect::<Vec<_>>().into();
        }
        // The base of the layers, which goes before that of all.
        if let [base] = bases(config)[..] {
            let rope = if config["rope_parameters"].is_object() { &mut config["rope_parameters"] } else { &mut *config };
            rope["rope_theta"] = base.into();
        }
    },
    windows: |c, layers| {
        // The file always says which ones.
        let each = config::window_in_groups(c, layers, 4, false)?;
        let windows = |k: &Json| k.as_array().into_iter().flatten().map(|k| k == "sliding_attention").collect();
        Ok(each.map(|(window, _)| (window, Some(windows(&c["layer_types"])))))
    },
    extra: |s| {
        let mut out = (granitemoe::ARCH.extra)(s)?;
        match &s.config["layer_rope_theta"] {
            Json::Null => {}
            Json::Array(each) if each.len() == s.layers as usize && each.iter().all(Json::is_number) => {
                if bases(s.config).len() > 1 {
                    // GGUF has one place for them.
                    return config::refuse("layer_rope_theta with several bases");
                }
                // 0 is a layer without positions.
                let on = each.iter().map(|base| Value::Bool(base.as_f64() != Some(0.0)));
                out.push(("attention.rope_pattern", Value::Array(on.collect())));
            }
            other => return config::refuse(&format!("layer_rope_theta {other}")),
        }
        Ok(out)
    },
    layer: &[
        &[
            // The older name goes first, as it starts as the other.
            ("block_sparse_moe.router.layer", "ffn_gate_inp"),
            ("block_sparse_moe.router", "ffn_gate_inp"),
            ("shared_mlp.input_linear", "ffn_up_shexp"),
            ("shared_mlp.output_linear", "ffn_down_shexp"),
            ("post_attention_layernorm", "ffn_norm"),
        ],
        COMMON,
    ],
    alone: &[
        ("self_attn.sinks", "attn_sinks.weight"),
        ("block_sparse_moe.input_linear.weight", "ffn_gate_up_exps.weight"),
        ("block_sparse_moe.output_linear.weight", "ffn_down_exps.weight"),
    ],
    ..granite::ARCH
};

/// The different bases of `layer_rope_theta`, without the 0 of the layers that have no positions.
fn bases(config: &Json) -> Vec<f64> {
    let mut all: Vec<f64> = config["layer_rope_theta"].as_array().into_iter().flatten().filter_map(Json::as_f64).filter(|&b| b != 0.0).collect();
    all.sort_by(f64::total_cmp);
    all.dedup();
    all
}
