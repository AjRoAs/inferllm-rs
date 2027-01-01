//! GPT-NeoX and Pythia: attention and the feed-forward layer side by side, each one with its LayerNorm, and queries, keys
//! and values in one matrix.

use super::{Arch, Keys, LAYER_EPS, layer_norm};
use crate::model::{Activation, Config, Flow};
use crate::source::config::{Pairs, Settings, fill};
use forja::io::gguf::Value;
use forja::Result;
use serde_json::json;

pub(super) const ARCH: Arch = Arch {
    name: "gptneox",
    hugging_face: &["gpt_neox"],
    // transformers has the exact GELU, with which they were trained, and llama.cpp its approximation.
    build: |k| {
        let flow = if in_parallel(k) { Flow::ParallelTwoNorms } else { Flow::Serial };
        Ok(Config { flow, activation: Activation::GeluErf, gated: false, ..layer_norm(k)? })
    },
    defaults: |config| {
        for (old, new) in [("rotary_pct", "partial_rotary_factor"), ("rotary_emb_base", "rope_theta")] {
            if !config[old].is_null() {
                let value = config[old].clone();
                fill(config, json!({ new: value }));
            }
        }
        // The class has no others.
        config["num_key_value_heads"] = config["num_attention_heads"].clone();
        fill(config, json!({"layer_norm_eps": 1e-5, "partial_rotary_factor": 0.25, "max_position_embeddings": 2048,
            "use_parallel_residual": true}));
    },
    activations: &[("hidden_act", &["gelu"])],
    norm_eps: ("layer_norm_eps", LAYER_EPS),
    partial_rope: true,
    by_head: true,
    extra: parallel_key,
    root: "gpt_neox",
    layer: &[&[
        ("attention.query_key_value", "attn_qkv"),
        ("attention.dense", "attn_output"),
        ("mlp.dense_h_to_4h", "ffn_up"),
        ("mlp.dense_4h_to_h", "ffn_down"),
        ("input_layernorm", "attn_norm"),
        ("post_attention_layernorm", "ffn_norm"),
    ]],
    outside: &[
        ("gpt_neox.embed_in", "token_embd"),
        ("gpt_neox.final_layer_norm", "output_norm"),
        ("embed_out", "output"),
        // What transformers 5 writes.
        ("lm_head", "output"),
    ],
    // Older files keep the mask.
    remap: |remap, _| remap.exclude("\\.attention\\.(masked_)?bias$"),
    ..Arch::USUAL
};

/// Whether attention and the feed-forward layer are side by side.
pub(super) fn in_parallel(k: &Keys) -> bool {
    k.get("use_parallel_residual").and_then(Value::as_bool) != Some(false)
}

pub(super) fn parallel_key(s: &Settings) -> Result<Pairs> {
    Ok(vec![("use_parallel_residual", Value::Bool(s.config["use_parallel_residual"] == true))])
}
