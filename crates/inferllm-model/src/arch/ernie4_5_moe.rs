//! ERNIE 4.5 with experts: a bias chooses them, and their weights are still those of the softmax.

use super::{Arch, COMMON, EXPERTS, ernie4_5, router};
use crate::model::Config;
use crate::source::config::{self, fill};
use forja::Error;
use forja::io::gguf::Value;
use serde_json::json;

pub(super) const ARCH: Arch = Arch {
    name: "ernie4_5-moe",
    hugging_face: &["ernie4_5_moe"],
    build: |k| {
        let mut c = Config::usual(k)?;
        router(&mut c, k, false, true)?;
        let step = k.int("interleave_moe_layer_step")?;
        if step == 0 {
            return Err(Error::Format("ernie4_5-moe with experts in every 0 layers".into()));
        }
        c.moe.iter_mut().for_each(|moe| moe.every = step);
        Ok(c)
    },
    defaults: |config| {
        fill(config, json!({"num_key_value_heads": 4, "max_position_embeddings": 131072, "rms_norm_eps": 1e-5,
            "rope_theta": 5e5, "tie_word_embeddings": true, "moe_intermediate_size": 1536, "moe_k": 6, "moe_num_experts": 64,
            "moe_num_shared_experts": 2, "moe_layer_start_index": 1, "moe_layer_end_index": -1, "moe_layer_interval": 1}));
        config["num_experts"] = config["moe_num_experts"].clone();
        config["num_experts_per_tok"] = config["moe_k"].clone();
        config["norm_topk_prob"] = true.into();
    },
    extra: |s| {
        let end = s.config["moe_layer_end_index"].as_i64();
        if end != Some(-1) && end != Some(s.layers as i64 - 1) {
            return config::refuse(&format!("moe_layer_end_index {}", s.config["moe_layer_end_index"]));
        }
        let (each, shared) = (s.need("moe_intermediate_size")?, s.need("moe_num_shared_experts")?);
        let all = [
            ("feed_forward_length", s.need("intermediate_size")?),
            ("expert_feed_forward_length", each),
            ("expert_shared_count", shared),
            ("expert_shared_feed_forward_length", each * shared),
            ("leading_dense_block_count", s.need("moe_layer_start_index")?),
            ("interleave_moe_layer_step", s.need("moe_layer_interval")?),
        ];
        Ok(all.map(|(key, v)| (key, Value::U32(v))).into())
    },
    layer: &[EXPERTS, COMMON, &[("post_attention_layernorm", "ffn_norm")]],
    alone: &[("mlp.moe_statics.e_score_correction_bias", "exp_probs_b.bias")],
    // What guesses several tokens at once.
    remap: |remap, _| remap.exclude("^model\\.mtp_"),
    ..ernie4_5::ARCH
};
