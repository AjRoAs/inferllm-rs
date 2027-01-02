//! MiniMax M2: half of each head rotates, queries and keys are normalized with all their heads together, and experts chosen
//! with a sigmoid and a bias in every layer.

use super::{Arch, router};
use crate::model::Config;
use crate::source::config::{self, fill, refuse};
use forja::io::gguf::Value;
use serde_json::json;

pub(super) const ARCH: Arch = Arch {
    name: "minimax-m2",
    hugging_face: &["minimax_m2"],
    build: |k| {
        let mut c = Config::usual(k)?;
        router(&mut c, k, true, true)?;
        Ok(c)
    },
    defaults: |config| {
        fill(config, json!({"num_key_value_heads": 8, "head_dim": 128, "max_position_embeddings": 196608, "rms_norm_eps": 1e-6,
            "rope_theta": 5e6, "num_local_experts": 256, "num_experts_per_tok": 8}));
        config["norm_topk_prob"] = true.into();
        // The published files say how many values of each head rotate, and not which part of it.
        if let (Some(turned), Some(head)) = (config["rotary_dim"].as_f64(), config["head_dim"].as_f64()) {
            fill(config, json!({"partial_rotary_factor": turned / head}));
        }
    },
    partial_rope: true,
    windows: |c, _| match c["sliding_window"].is_null() {
        true => config::no_window(c, "full_attention"),
        false => refuse("attention with a window"),
    },
    extra: |s| {
        let c = s.config;
        let linear = c["attn_type_list"].as_array().is_some_and(|all| all.iter().any(|kind| *kind != 1));
        if linear || c["use_qk_norm"] == false || c["scoring_func"].as_str().is_some_and(|f| f != "sigmoid") {
            return refuse("linear attention, no norms in queries and keys, or another router");
        }
        if config::int(c, "shared_intermediate_size").is_some_and(|n| n > 0) {
            return refuse("an expert that every token goes through");
        }
        // Each part may be in two places.
        let part = s.rope["partial_rotary_factor"].as_f64().or(c["partial_rotary_factor"].as_f64()).unwrap_or(1.0);
        let turned = part * f64::from(s.head);
        if c["rotary_dim"].as_f64().is_some_and(|d| d != turned) || turned % 2.0 != 0.0 || !(2.0..=f64::from(s.head)).contains(&turned) {
            return refuse(&format!("rotary_dim {} with {turned} of the {} values of a head that rotate", c["rotary_dim"], s.head));
        }
        Ok(vec![("expert_gating_func", Value::U32(2))])
    },
    // The names of its files, and those that transformers gives them.
    alone: &[
        ("block_sparse_moe.e_score_correction_bias", "exp_probs_b.bias"),
        ("mlp.e_score_correction_bias", "exp_probs_b.bias"),
    ],
    ..Arch::USUAL
};

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value as Json;

    fn read(mut config: Json) -> forja::Result<Config> {
        (ARCH.defaults)(&mut config);
        Config::from_metadata(&(ARCH.translate)(&ARCH, &config)?)
    }

    #[test]
    fn as_the_published_file_says() {
        let config = json!({"model_type": "minimax_m2", "attn_type_list": vec![1; 62], "head_dim": 128, "hidden_act": "silu",
            "hidden_size": 3072, "intermediate_size": 1536, "max_position_embeddings": 196608, "mtp_transformer_layers": 1,
            "num_attention_heads": 48, "num_experts_per_tok": 8, "num_hidden_layers": 62, "num_key_value_heads": 8,
            "num_local_experts": 256, "num_mtp_modules": 3, "qk_norm_type": "per_layer", "rms_norm_eps": 1e-6,
            "rope_theta": 5000000, "rotary_dim": 64, "scoring_func": "sigmoid", "shared_intermediate_size": 0,
            "sliding_window": null, "use_mtp": true, "use_qk_norm": true, "use_routing_bias": true});
        let c = read(config.clone()).unwrap();
        let moe = c.moe.unwrap();
        assert_eq!((moe.experts, moe.top_k, moe.normalize, moe.sigmoid, moe.scale), (256, 8, true, true, 1.0));
        assert_eq!((c.head_dim, c.rope.dims, c.rope.base), (128, 64, 5e6));
        // As transformers 5 writes it, with that and without it.
        let mut new = config.clone();
        new["rope_theta"] = Json::Null;
        new["rope_parameters"] = json!({"rope_type": "default", "rope_theta": 1e6, "partial_rotary_factor": 0.5});
        for turned in [json!(64), Json::Null] {
            new["rotary_dim"] = turned;
            let c = read(new.clone()).unwrap();
            assert_eq!((c.rope.dims, c.rope.base), (64, 1e6));
        }
        new["rotary_dim"] = 32.into();
        assert!(read(new).is_err());
        for (key, value) in [
            ("rotary_dim", json!(0)),
            ("rotary_dim", json!(63)),
            ("rotary_dim", json!(256)),
            ("attn_type_list", json!([1, 0])),
            ("use_qk_norm", json!(false)),
            ("scoring_func", json!("softmax")),
            ("shared_intermediate_size", json!(1536)),
            ("sliding_window", json!(4096)),
            ("num_local_experts", json!(0)),
            ("rope_scaling", json!({"rope_type": "longrope", "factor": 2.0})),
            ("hidden_act", json!("gelu")),
        ] {
            let mut config = config.clone();
            config[key] = value.clone();
            assert!(read(config).is_err(), "{key} {value}");
        }
    }
}
