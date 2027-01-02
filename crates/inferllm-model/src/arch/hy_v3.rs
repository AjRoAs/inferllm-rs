//! Hy3: Qwen3 with experts after the first layer, chosen with a sigmoid and a bias, and one more that every token goes
//! through. Unlike in [Hunyuan](super::hunyuan_moe), queries and keys are normalized before they rotate.

use super::hunyuan_moe::SHARED;
use super::{Arch, COMMON, EXPERTS, experts, router};
use crate::model::Config;
use crate::source::config::{fill, refuse};
use forja::io::gguf::Value;
use serde_json::{Value as Json, json};

pub(super) const ARCH: Arch = Arch {
    name: "hy_v3",
    hugging_face: &["hy_v3"],
    build: |k| {
        let mut c = Config::usual(k)?;
        router(&mut c, k, true, false)?;
        Ok(c)
    },
    defaults: |config| {
        fill(config, json!({"num_key_value_heads": 8, "head_dim": 128, "max_position_embeddings": 131072, "rms_norm_eps": 1e-5,
            "rope_theta": 11158840.0, "num_experts": 192, "num_experts_per_tok": 8, "num_shared_experts": 1,
            "moe_intermediate_size": 1536, "router_scaling_factor": 2.826}));
        config["norm_topk_prob"] = true.into();
        // By the names that `experts` reads.
        config["n_shared_experts"] = config["num_shared_experts"].clone();
        config["routed_scaling_factor"] = config["router_scaling_factor"].clone();
        // transformers says it for each layer, and the published files how many there are.
        let kinds = config["mlp_layer_types"].as_array();
        let dense = kinds.map_or(1, |kinds| kinds.iter().take_while(|k| *k == "dense").count());
        fill(config, json!({"first_k_dense_replace": dense}));
    },
    extra: |s| {
        let c = s.config;
        for key in ["moe_router_use_sigmoid", "moe_router_enable_expert_bias", "route_norm", "qk_norm"] {
            if c[key] == false {
                return refuse(&format!("{key} = false"));
            }
        }
        let dense = s.need("first_k_dense_replace")? as usize;
        let kinds = c["mlp_layer_types"].as_array();
        let usual = |(i, kind): (usize, &Json)| *kind == if i < dense { "dense" } else { "sparse" };
        if kinds.is_some_and(|kinds| !kinds.iter().enumerate().all(usual)) {
            return refuse(&format!("mlp_layer_types {} with first_k_dense_replace {dense}", c["mlp_layer_types"]));
        }
        let shared = s.need("num_shared_experts")?.checked_mul(s.need("moe_intermediate_size")?);
        let Some(shared) = shared.filter(|&n| n > 0) else {
            return refuse(&format!("num_shared_experts {}", c["num_shared_experts"]));
        };
        let mut out = experts(s, true)?;
        out.push(("expert_shared_feed_forward_length", Value::U32(shared)));
        Ok(out)
    },
    // The names of its files, and those that transformers gives them.
    layer: &[&[("mlp.router.gate", "ffn_gate_inp")], SHARED, EXPERTS, COMMON, &[("post_attention_layernorm", "ffn_norm")]],
    // llama.cpp has nothing after the name of the bias here.
    alone: &[("mlp.expert_bias", "exp_probs_b"), ("mlp.e_score_correction_bias", "exp_probs_b")],
    ..Arch::USUAL
};

#[cfg(test)]
mod tests {
    use super::*;

    fn read(mut config: Json) -> forja::Result<Config> {
        (ARCH.defaults)(&mut config);
        Config::from_metadata(&(ARCH.translate)(&ARCH, &config)?)
    }

    #[test]
    fn as_the_published_file_says() {
        let config = json!({"model_type": "hy_v3", "expert_hidden_dim": 1536, "moe_intermediate_size": 1536,
            "first_k_dense_replace": 1, "head_dim": 128, "hidden_act": "silu", "hidden_size": 4096, "intermediate_size": 13312,
            "max_position_embeddings": 262144, "moe_router_enable_expert_bias": true, "moe_router_use_sigmoid": true,
            "num_attention_heads": 64, "num_experts": 192, "num_experts_per_tok": 8, "num_hidden_layers": 80,
            "num_key_value_heads": 8, "num_shared_experts": 1, "qk_norm": true, "rms_norm_eps": 1e-5,
            "rope_parameters": {"rope_theta": 11158840.0, "rope_type": "default"}, "route_norm": true,
            "router_scaling_factor": 2.826, "num_nextn_predict_layers": 1});
        let c = read(config.clone()).unwrap();
        let moe = c.moe.unwrap();
        assert_eq!((moe.experts, moe.top_k, moe.normalize, moe.sigmoid, moe.scale, moe.dense), (192, 8, true, true, 2.826, 1));
        assert_eq!((c.layers, c.rope.base, c.rotate_first), (80, 11158840.0, false));
        // As transformers writes it.
        let mut new = config.clone();
        new.as_object_mut().unwrap().remove("first_k_dense_replace");
        for (dense, kinds) in [(1, None), (2, Some(["dense", "dense", "sparse"])), (0, Some(["sparse"; 3]))] {
            if let Some(kinds) = kinds {
                new["mlp_layer_types"] = json!(kinds);
            }
            assert_eq!(read(new.clone()).unwrap().moe.unwrap().dense, dense);
        }
        for (key, value) in [
            ("mlp_layer_types", json!(["dense", "sparse", "dense"])),
            ("mlp_layer_types", json!(["dense", "dense", "sparse"])),
            ("moe_router_use_sigmoid", json!(false)),
            ("moe_router_enable_expert_bias", json!(false)),
            ("route_norm", json!(false)),
            ("qk_norm", json!(false)),
            ("num_shared_experts", json!(0)),
            ("num_experts", json!(0)),
            ("router_scaling_factor", json!(0.0)),
            ("rope_parameters", json!({"rope_type": "longrope", "factor": 2.0})),
            ("rope_parameters", json!({"rope_type": "default", "partial_rotary_factor": 0.5})),
            ("hidden_act", json!("gelu")),
        ] {
            let mut config = config.clone();
            config[key] = value.clone();
            assert!(read(config).is_err(), "{key} {value}");
        }
    }
}
