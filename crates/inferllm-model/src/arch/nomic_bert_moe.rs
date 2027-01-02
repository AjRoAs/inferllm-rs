//! Nomic Embed v2: the BERT of [`super::nomic_bert`] without gates, and with experts in one of every two layers.

use super::{Arch, LAYER_EPS, bert, layer_norm, nomic_bert, router};
use crate::model::{Activation, Config};
use crate::source::config::{fill, int, need, refuse};
use forja::io::gguf::Value;
use serde_json::json;

pub(super) const ARCH: Arch = Arch {
    name: "nomic-bert-moe",
    hugging_face: &[],
    build: |k| {
        let mut c = Config { gated: false, activation: Activation::GeluErf, ..layer_norm(k).map(bert::summed)? };
        router(&mut c, k, false, false)?;
        // llama.cpp puts them after one that has none, whatever the number.
        match (k.num("moe_every_n_layers"), &mut c.moe) {
            (Some(2.0), Some(moe)) => moe.every = 2,
            _ => return refuse("experts in other layers than one of every two"),
        }
        Ok(c)
    },
    defaults: |config| {
        let of = |key: &str, usual: u32| int(config, key).unwrap_or(usual);
        // It was trained with 512 tokens.
        let context = match (of("n_positions", 2048), of("max_trained_positions", 2048)) {
            (2048, 2048) => 512,
            (n, _) => n,
        };
        let usual = json!({"hidden_size": of("n_embd", 768), "num_hidden_layers": of("n_layer", 12), "num_attention_heads": of("n_head", 12),
            "intermediate_size": of("n_inner", 3072), "max_position_embeddings": context, "type_vocab_size": 1,
            "layer_norm_eps": config["layer_norm_epsilon"].as_f64().unwrap_or(1e-5), "num_experts_per_tok": of("moe_top_k", 2),
            "rope_theta": config["rotary_emb_base"].as_f64().unwrap_or(10000.0)});
        fill(config, usual);
    },
    activations: &[("activation_function", &["gelu"])],
    norm_eps: ("layer_norm_eps", LAYER_EPS),
    extra: |s| {
        let c = s.config;
        for (key, usual) in [("prenorm", json!(false)), ("parallel_block", json!(false)), ("num_shared_experts", json!(0)),
            ("rotary_emb_fraction", json!(1.0)), ("rotary_emb_interleaved", json!(false)), ("moe_normalize_expert_weights", json!(false))] {
            if !c[key].is_null() && c[key] != usual {
                return refuse(&format!("{key} {}", c[key]));
            }
        }
        let mut out = (nomic_bert::ARCH.extra)(s)?;
        out.push(("moe_every_n_layers", Value::U32(s.need("moe_every_n_layers")?)));
        Ok(out)
    },
    layer: &[nomic_bert::PUBLISHED, &[("mlp.fc1", "ffn_up"), ("mlp.router.layer", "ffn_gate_inp")]],
    // The bias is one for all the experts. llama.cpp leaves it out, and gives other vectors.
    alone: &[("mlp.experts.mlp.w1", "ffn_up_exps.weight"), ("mlp.experts.mlp.w2", "ffn_down_exps.weight"), ("mlp.experts.bias", "ffn_moe.bias")],
    remap: |remap, config| {
        let (experts, inner) = (need(config, "num_experts")? as usize, need(config, "intermediate_size")? as usize);
        let each = move |t: forja::Tensor| {
            let embd = t.shape()[1];
            t.reshape(&[experts, inner, embd])
        };
        remap.map("ffn_up_exps\\.weight$", each)?.map("ffn_down_exps\\.weight$", move |t| each(t).transpose(-1, -2))
    },
    ..nomic_bert::ARCH
};
