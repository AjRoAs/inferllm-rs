//! LFM3: [LFM2](super::lfm2) with a norm also after each block, and a gate for each head of attention. Every other layer
//! with attention has a window, and positions of its own.

use super::gemma4::{part_base, parts};
use super::lfm2::{convolutions, two_axes};
use super::{Arch, COMMON, RMS_EPS, put_windows};
use crate::mamba::{Recurrent, RecurrentKind, ShortConvShape};
use crate::model::Config;
use crate::source::config::{fill, need, refuse};
use forja::io::gguf::Value;
use forja::nn::Rope;
use forja::Error;
use serde_json::json;

pub(super) const ARCH: Arch = Arch {
    name: "lfm3",
    hugging_face: &["lfm3"],
    outer: Some(("lfm3_vl", "lfm3")),
    kv_heads_by_layer: true,
    local_rope: true,
    partial_rope: true,
    build: |k| {
        let mut c = Config::usual(k)?;
        // The models that decide read the whole prompt both ways in some layers.
        let window = k.int("attention.sliding_window")?;
        let Some(Value::Array(_)) = k.get("attention.sliding_window_pattern").filter(|_| c.causal && window > 0) else {
            return Err(Error::Format("lfm3 that reads both ways, or that does not say which layers have a window, is not supported".into()));
        };
        put_windows(&mut c, k, Some(window), 0);
        let base = k.num("rope.freq_base_swa").unwrap_or(1e4) as f32;
        let kind = RecurrentKind::ShortConv(ShortConvShape { channels: c.embd, taps: k.int("shortconv.l_cache")? });
        let (recurrent, kv_heads) = Recurrent::instead(k, kind)?;
        Ok(Config {
            local_rope: Some(Rope { base, factors: None, ..c.rope.clone() }),
            recurrent,
            kv_heads: kv_heads.unwrap_or(c.heads),
            head_gates: true,
            ..c
        })
    },
    defaults: |config| {
        fill(config, json!({"hidden_size": 2048, "intermediate_size": 7680, "num_hidden_layers": 24, "num_attention_heads": 16,
            "num_key_value_heads": 4, "head_dim": 128, "max_position_embeddings": 128000, "norm_eps": 1e-5, "vocab_size": 128000,
            "sliding_window": 256, "tie_word_embeddings": true, "conv_L_cache": 7,
            "rope_parameters": {"sliding_attention": {"rope_type": "default", "rope_theta": 1e4},
                "full_attention": {"rope_type": "proportional", "partial_rotary_factor": 0.5, "rope_theta": 1e6}}}));
        if config["layer_types"].is_null() {
            let kinds = (0..config["num_hidden_layers"].as_u64().unwrap_or(0)).map(|i| match i % 4 {
                2 => "full_attention",
                0 if i > 0 => "sliding_attention",
                _ => "conv",
            });
            config["layer_types"] = kinds.collect::<Vec<_>>().into();
        }
    },
    norm_eps: ("norm_eps", RMS_EPS),
    rope_base: part_base,
    windows: |c, _| {
        let each = c["layer_types"].as_array().into_iter().flatten().map(|kind| kind == "sliding_attention").collect();
        Ok(Some((need(c, "sliding_window")?, Some(each))))
    },
    extra: |s| {
        if s.config["use_attention_gate"] == false || s.config["attention_bias"] == true {
            return refuse("attention without gates, or with biases");
        }
        let mut all = convolutions(s, &["full_attention", "sliding_attention"])?;
        all.extend(parts(s, s.head)?);
        Ok(all)
    },
    layer: &[
        COMMON,
        &[
            // The published files have the first name, and transformers writes the other one.
            ("self_attn.gate_proj", "attn_gate"),
            ("self_attn.g_proj", "attn_gate"),
            ("conv.in_proj", "shortconv.in_proj"),
            ("conv.conv", "shortconv.conv"),
            ("conv.out_proj", "shortconv.out_proj"),
            ("operator_norm", "attn_norm"),
            ("post_operator_norm", "post_attention_norm"),
            ("ffn_norm", "ffn_norm"),
            ("post_ffn_norm", "post_ffw_norm"),
            ("feed_forward.w1", "ffn_gate"),
            ("feed_forward.w3", "ffn_up"),
            ("feed_forward.w2", "ffn_down"),
        ],
    ],
    outside: &[("model.embed_tokens", "token_embd"), ("model.embedding_norm", "output_norm"), ("lm_head", "output")],
    remap: two_axes,
    ..Arch::USUAL
};
