//! K-EXAONE: experts after some usual layers, chosen as in DeepSeek V3, and the positions of EXAONE 4: three of every four
//! layers have a window, and the others do not rotate. Unlike there, the norms are before each block.

use super::{Arch, BIAS, COMMON, EXPERTS, exaone4, experts, put_windows, router};
use crate::model::Config;
use crate::source::config::{fill, refuse};
use forja::Error;
use forja::io::gguf::Value;
use serde_json::{Value as Json, json};

pub(super) const ARCH: Arch = Arch {
    name: "exaone-moe",
    hugging_face: &["exaone_moe"],
    build: |k| {
        let mut c = Config::usual(k)?;
        let window = k.int("attention.sliding_window")?;
        if window == 0 {
            return Err(Error::Format("exaone-moe without a window is not supported".into()));
        }
        put_windows(&mut c, k, Some(window), 4);
        c.unrotated = c.windows.iter().map(Option::is_none).collect();
        router(&mut c, k, true, false)?;
        Ok(c)
    },
    defaults: |config| {
        fill(config, json!({"hidden_size": 4096, "intermediate_size": 16384, "num_hidden_layers": 32, "num_attention_heads": 32,
            "num_key_value_heads": 32, "max_position_embeddings": 2048, "rms_norm_eps": 1e-5, "sliding_window": 4096,
            "first_k_dense_replace": 1, "moe_intermediate_size": 1024, "num_experts": 64, "num_experts_per_tok": 8,
            "num_shared_experts": 1, "norm_topk_prob": true, "routed_scaling_factor": 2.5, "n_group": 1, "topk_group": 1}));
        config["n_shared_experts"] = config["num_shared_experts"].clone();
    },
    windows: |config, layers| match config["sliding_window"].is_null() {
        true => refuse("exaone_moe without a window"),
        false => (exaone4::ARCH.windows)(config, layers),
    },
    extra: |s| {
        let mut out = experts(s, true)?;
        if let Some(kinds) = s.config["mlp_layer_types"].as_array() {
            // It goes before `first_k_dense_replace`.
            let kinds: Vec<&str> = kinds.iter().filter_map(Json::as_str).collect();
            let dense = kinds.iter().take_while(|&&kind| kind == "dense").count();
            if kinds.len() != s.layers as usize || kinds[dense..].iter().any(|&kind| kind != "sparse") {
                return refuse(&format!("mlp_layer_types {}", s.config["mlp_layer_types"]));
            }
            out.push(("leading_dense_block_count", Value::U32(dense as u32)));
        }
        let shared = s.need("moe_intermediate_size")? * s.need("num_shared_experts")?;
        out.push(("expert_shared_feed_forward_length", Value::U32(shared)));
        Ok(out)
    },
    layer: &[EXPERTS, COMMON, &[("post_attention_layernorm", "ffn_norm")]],
    // The published files have the first name, and transformers the other one.
    alone: &[("mlp.e_score_correction_bias", "exp_probs_b.bias"), BIAS[0]],
    // What guesses several tokens at once.
    remap: |remap, _| remap.exclude("^mtp\\."),
    ..Arch::USUAL
};
