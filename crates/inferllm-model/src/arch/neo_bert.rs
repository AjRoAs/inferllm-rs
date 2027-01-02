//! NeoBERT: a LLaMA whose tokens also see those after them, with the two first matrices of each feed-forward layer in one.

use super::Arch;
use crate::source::config::{classifies, fill};
use forja::io::gguf::Value;
use serde_json::json;

pub(super) const ARCH: Arch = Arch {
    name: "neo-bert",
    hugging_face: &["neobert"],
    both_ways: true,
    interleaved: true,
    same_rows: true,
    by_head: true,
    defaults: |config| {
        let context = config["max_length"].as_u64().unwrap_or(1024);
        fill(config, json!({"hidden_size": 768, "num_hidden_layers": 28, "num_attention_heads": 12, "intermediate_size": 3072,
            "max_position_embeddings": context, "norm_eps": 1e-6}));
    },
    norm_eps: ("norm_eps", super::RMS_EPS),
    extra: |s| {
        // Two thirds, in a multiple of 8. And its vector is the state of the first token.
        let inter = (2 * s.need("intermediate_size")? / 3).next_multiple_of(8);
        let pooling = if classifies(s.config) { 4 } else { 2 };
        Ok(vec![("feed_forward_length", Value::U32(inter)), ("pooling_type", Value::U32(pooling)), ("tokenizer.ggml.token_type_count", Value::U32(1))])
    },
    first: |remap| {
        remap
            .rename("^(model\\.)?transformer_encoder\\.", "model.layers.")?
            .rename("^(model\\.)?(encoder|layer_norm)\\.", "$2.")
    },
    layer: &[&[
        ("attention_norm", "attn_norm"),
        ("qkv", "attn_qkv"),
        ("wo", "attn_output"),
        ("ffn_norm", "ffn_norm"),
        ("ffn.w12", "ffn_up"),
        ("ffn.w3", "ffn_down"),
    ]],
    outside: &[("encoder", "token_embd"), ("layer_norm", "enc.output_norm"), ("dense", "cls"), ("classifier", "cls.output")],
    remap: |remap, config| {
        // To guess the words that are hidden.
        if classifies(config) { Ok(remap) } else { remap.exclude("^decoder\\.") }
    },
    ..Arch::USUAL
};
