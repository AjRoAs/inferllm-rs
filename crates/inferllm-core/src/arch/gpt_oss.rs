//! gpt-oss: each head can also attend to nothing, a window in every other layer, and experts with biases and a gate that
//! has limits.

use super::{Arch, COMMON, put_windows, router};
use crate::model::{Activation, Config};
use crate::source::config::{self, fill};
use serde_json::json;

pub(super) const ARCH: Arch = Arch {
    name: "gpt-oss",
    hugging_face: &["gpt_oss"],
    build: |k| {
        let mut c = Config::usual(k)?;
        put_windows(&mut c, k, Some(k.int("attention.sliding_window")?), 2);
        // The softmax of the logits of the chosen ones: their part of a whole one, made to add up to 1.
        router(&mut c, k, false, true)?;
        Ok(Config { activation: Activation::Oss, sinks: true, named_by_place: true, ..c })
    },
    defaults: |config| {
        fill(config, json!({"head_dim": 64, "num_key_value_heads": 8, "sliding_window": 128, "num_local_experts": 128,
            "num_experts_per_tok": 4, "max_position_embeddings": 131072, "rms_norm_eps": 1e-5, "swiglu_alpha": 1.702,
            "swiglu_limit": 7.0, "rope_theta": 150000.0}));
        if config["rope_parameters"].is_null() && config["rope_scaling"].is_null() {
            config["rope_scaling"] = json!({"rope_type": "yarn", "factor": 32.0, "beta_fast": 32.0, "beta_slow": 1.0,
                "truncate": false, "original_max_position_embeddings": 4096});
        }
        config["norm_topk_prob"] = true.into();
    },
    windows: |config, layers| config::window_in_groups(config, layers, 2, false),
    extra: |s| {
        for (key, known) in [("swiglu_alpha", 1.702), ("swiglu_limit", 7.0)] {
            if s.config[key] != known {
                return config::refuse(&format!("{key} {}", s.config[key]));
            }
        }
        Ok(Vec::new())
    },
    layer: &[&[("mlp.router", "ffn_gate_inp"), ("post_attention_layernorm", "post_attention_norm")], COMMON],
    alone: &[
        ("self_attn.sinks", "attn_sinks.weight"),
        ("mlp.experts.gate_up_proj_bias", "ffn_gate_up_exps.bias"),
        ("mlp.experts.down_proj_bias", "ffn_down_exps.bias"),
    ],
    // Its matrices multiply on the right, and the columns of the gate alternate with those of the other.
    remap: |remap, _| {
        let apart = |t: forja::Tensor, axis: usize| {
            let mut shape = t.shape().to_vec();
            shape[axis] /= 2;
            shape.insert(axis + 1, 2);
            t.reshape(&shape)
        };
        remap
            .map("ffn_gate_up_exps\\.weight$", move |t| {
                let &[experts, embd, both] = t.shape() else { return t };
                apart(t, 2).permute(&[0, 3, 2, 1]).reshape(&[experts, both, embd])
            })?
            .map("ffn_gate_up_exps\\.bias$", move |t| {
                let shape = t.shape().to_vec();
                apart(t, 1).permute(&[0, 2, 1]).reshape(&shape)
            })?
            .map("ffn_down_exps\\.weight$", |t| t.transpose(-1, -2))
    },
    ..Arch::USUAL
};
