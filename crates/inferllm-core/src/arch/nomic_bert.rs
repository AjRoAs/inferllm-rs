//! The BERT of Nomic Embed: positions that rotate, and a feed-forward layer with a gate.

use super::{Arch, COMMON, LAYER_EPS, Names, bert, layer_norm};
use crate::source::config::{classifies, fill, refuse};
use forja::io::gguf::Value;
use serde_json::json;

pub(super) const ARCH: Arch = Arch {
    name: "nomic-bert",
    hugging_face: &["nomic_bert"],
    both_ways: true,
    build: |k| layer_norm(k).map(bert::summed),
    defaults: |config| {
        let base = config["rotary_emb_base"].as_f64().unwrap_or(1000.0);
        fill(config, json!({"hidden_size": 768, "num_hidden_layers": 12, "num_attention_heads": 12, "intermediate_size": 3072,
            "max_position_embeddings": 2048, "type_vocab_size": 2, "layer_norm_eps": 1e-12, "rope_theta": base}));
    },
    activations: &[("hidden_act", &["silu"]), ("activation_function", &["swiglu"])],
    norm_eps: ("layer_norm_eps", LAYER_EPS),
    extra: |s| {
        if classifies(s.config) {
            return refuse("a classifier of Nomic BERT");
        }
        Ok(vec![("tokenizer.ggml.token_type_count", Value::U32(s.need("type_vocab_size")?))])
    },
    first: |remap| remap.rename("^nomic_bert\\.", "")?.rename("^encoder\\.layers\\.", "layers.")?.exclude("^pooler\\."),
    layer: &[&[("post_attention_layernorm", "attn_output_norm"), ("post_mlp_layernorm", "layer_output_norm")], COMMON, PUBLISHED],
    outside: &[
        ("embeddings.word_embeddings", "token_embd"),
        ("embeddings.token_type_embeddings", "token_types"),
        ("embeddings.LayerNorm", "token_embd_norm"),
        ("emb_ln", "token_embd_norm"),
    ],
    ..Arch::USUAL
};

/// The names of the files of Nomic, which transformers changes when it reads them.
pub(super) const PUBLISHED: Names = &[
    ("attn.Wqkv", "attn_qkv"),
    ("attn.out_proj", "attn_output"),
    ("mlp.fc11", "ffn_up"),
    ("mlp.fc12", "ffn_gate"),
    ("mlp.fc2", "ffn_down"),
    ("norm1", "attn_output_norm"),
    ("norm2", "layer_output_norm"),
];
