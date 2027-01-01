//! LLaDA: a LLaMA that writes by diffusion, so its tokens also see those after them, with the names of OLMo's first code.

use super::{Arch, masked, masks};
use crate::source::config::{fill, refuse};
use serde_json::{Value as Json, json};

pub(super) const ARCH: Arch = Arch {
    name: "llada",
    hugging_face: &["llada"],
    both_ways: true,
    interleaved: true,
    build: masked,
    defaults: |config| {
        let inner = match &config["mlp_hidden_size"] {
            Json::Null => json!(config["mlp_ratio"].as_u64().unwrap_or(4) * config["d_model"].as_u64().unwrap_or(0)),
            given => given.clone(),
        };
        let fewer = if config["multi_query_attention"] == true { json!(1) } else { config["n_kv_heads"].clone() };
        fill(config, json!({"hidden_size": config["d_model"], "num_hidden_layers": config["n_layers"],
            "num_attention_heads": config["n_heads"], "num_key_value_heads": fewer, "intermediate_size": inner,
            "max_position_embeddings": config["max_sequence_length"], "hidden_act": config["activation_type"],
            "tie_word_embeddings": config["weight_tying"], "rms_norm_eps": 1e-5, "rope_theta": 10000.0}));
    },
    extra: |s| {
        let is = |key: &str, usual: Json| s.config[key].is_null() || s.config[key] == usual;
        let usual = is("block_type", "llama".into()) && is("block_group_size", 1.into()) && is("layer_norm_type", "rms".into())
            && is("rope", true.into())
            && ["alibi", "attention_layer_norm", "input_emb_norm", "scale_logits"].iter().all(|key| is(key, false.into()));
        if !usual {
            return refuse("LLaDA with other layers than those of LLaMA");
        }
        masks(s, 126336, false)
    },
    first: |remap| {
        remap
            .rename("^(model\\.)?transformer\\.blocks\\.", "model.layers.")?
            .rename("^(model\\.)?transformer\\.", "")
    },
    layer: &[&[
        ("attn_norm", "attn_norm"),
        ("q_proj", "attn_q"),
        ("k_proj", "attn_k"),
        ("v_proj", "attn_v"),
        ("attn_out", "attn_output"),
        ("ff_norm", "ffn_norm"),
        ("ff_proj", "ffn_gate"),
        ("up_proj", "ffn_up"),
        ("ff_out", "ffn_down"),
    ]],
    outside: &[("wte", "token_embd"), ("ln_f", "output_norm"), ("ff_out", "output")],
    ..Arch::USUAL
};
