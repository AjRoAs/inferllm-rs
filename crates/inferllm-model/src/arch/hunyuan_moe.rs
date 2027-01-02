//! Hunyuan-A13B: [Hunyuan](super::hunyuan_dense) with experts, and one more that every token goes through.

use super::{Arch, Names, hunyuan_dense, refuse_if, router};
use crate::source::config::{fill, refuse};
use forja::io::gguf::Value;
use serde_json::{Value as Json, json};

pub(super) const ARCH: Arch = Arch {
    name: "hunyuan-moe",
    hugging_face: &["hunyuan_v1_moe"],
    build: |k| {
        let mut c = (hunyuan_dense::ARCH.build)(k)?;
        router(&mut c, k, false, true)?;
        Ok(c)
    },
    defaults: |config| {
        fill(config, json!({"max_position_embeddings": 2048, "rms_norm_eps": 1e-5, "moe_topk": 1, "norm_topk_prob": true}));
        config["num_experts_per_tok"] = same(&config["moe_topk"]).clone();
    },
    extra: |s| {
        let c = s.config;
        for key in ["use_mla", "use_cla", "position_embedding_xdrope"] {
            refuse_if(s, key)?;
        }
        let inter = s.need("intermediate_size")?;
        // What its class has fixed, and what the files say of it.
        let fixed = [
            ("use_qk_norm", json!(true)),
            ("use_mixed_mlp_moe", json!(true)),
            ("norm_topk_prob", json!(true)),
            ("norm_type", json!("rms")),
            ("moe_layer_num_skipped", json!(0)),
            ("num_shared_expert", json!(1)),
            ("moe_intermediate_size", json!(inter)),
        ];
        for (key, only) in fixed {
            if !c[key].is_null() && *same(&c[key]) != only {
                return refuse(&format!("{key} other than {only}"));
            }
        }
        if c["routed_scaling_factor"].as_f64().is_some_and(|f| f != 1.0) {
            return refuse("routed_scaling_factor other than 1");
        }
        if !c["num_experts_per_tok"].is_u64() {
            return refuse("moe_topk that depends on the layer");
        }
        Ok(vec![("expert_shared_count", Value::U32(1)), ("expert_shared_feed_forward_length", Value::U32(inter))])
    },
    layer: &[&[("mlp.gate.wg", "ffn_gate_inp")], SHARED, hunyuan_dense::ARCH.layer[0], hunyuan_dense::ARCH.layer[1]],
    ..hunyuan_dense::ARCH
};

/// What Tencent calls the expert that every token goes through.
pub(super) const SHARED: Names = &[
    ("mlp.shared_mlp.gate_proj", "ffn_gate_shexp"),
    ("mlp.shared_mlp.up_proj", "ffn_up_shexp"),
    ("mlp.shared_mlp.down_proj", "ffn_down_shexp"),
];

/// What a list with a value for each layer has in all of them, or null. Anything else is as it is.
fn same(v: &Json) -> &Json {
    match v.as_array() {
        Some(all) => all.first().filter(|first| all.iter().all(|v| v == *first)).unwrap_or(&Json::Null),
        None => v,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Config;

    fn read(mut config: Json) -> forja::Result<Config> {
        (ARCH.defaults)(&mut config);
        Config::from_metadata(&(ARCH.translate)(&ARCH, &config)?)
    }

    #[test]
    fn as_the_published_file_says() {
        let all = |n: u32| vec![n; 32];
        let config = json!({"model_type": "hunyuan_v1_moe", "attention_bias": false, "head_dim": 128, "hidden_act": "silu",
            "hidden_size": 4096, "intermediate_size": 3072, "max_position_embeddings": 32768, "moe_intermediate_size": all(3072),
            "moe_layer_num_skipped": 0, "moe_topk": all(8), "norm_topk_prob": true, "norm_type": "rms", "num_attention_heads": 32,
            "num_experts": 64, "num_hidden_layers": 32, "num_key_value_heads": 8, "num_shared_expert": all(1),
            "position_embedding_xdrope": false, "rms_norm_eps": 1e-5, "rope_scaling": {"alpha": 1000.0, "beta_fast": 32,
                "beta_slow": 1, "factor": 1.0, "mscale": 1.0, "mscale_all_dim": 1.0, "type": "dynamic"},
            "rope_theta": 10000.0, "routed_scaling_factor": 1.0, "use_cla": false, "use_mixed_mlp_moe": true, "use_mla": false,
            "use_qk_norm": true});
        let c = read(config.clone()).unwrap();
        let moe = c.moe.unwrap();
        assert_eq!((moe.experts, moe.top_k, moe.normalize, moe.sigmoid, moe.scale), (64, 8, true, false, 1.0));
        // As the converter of llama.cpp: 10000 * 1000^(128 / 126).
        assert!(c.rotate_first && (c.rope.base / 11158840.0 - 1.0).abs() < 1e-6 && c.dynamic.is_none(), "{}", c.rope.base);
        let (mut some, mut wide) = (all(8), all(3072));
        (some[5], wide[31]) = (4, 4096);
        for (key, value) in [
            ("moe_topk", json!(some)),
            ("moe_intermediate_size", json!(wide)),
            ("moe_intermediate_size", json!(all(4096))),
            ("num_shared_expert", json!(all(2))),
            ("num_experts", json!(null)),
            ("norm_topk_prob", json!(false)),
            ("use_qk_norm", json!(false)),
            ("use_mixed_mlp_moe", json!(false)),
            ("use_mla", json!(true)),
            ("use_cla", json!(true)),
            ("position_embedding_xdrope", json!(true)),
            ("moe_layer_num_skipped", json!(1)),
            ("norm_type", json!("layer")),
            ("routed_scaling_factor", json!(2.0)),
            ("rope_scaling", json!({"type": "xdrope", "alpha": 1000.0, "factor": 1.0})),
            ("rope_scaling", json!({"type": "dynamic", "alpha": 1000.0, "factor": 2.0})),
            ("hidden_act", json!("gelu")),
        ] {
            let mut config = config.clone();
            config[key] = value.clone();
            assert!(read(config).is_err(), "{key} {value}");
        }
    }
}
