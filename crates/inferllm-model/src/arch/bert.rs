//! BERT, RoBERTa, XLM-RoBERTa and CamemBERT: each token sees all the others, positions come from a table, and each block is
//! added and then normalized.

use super::{Arch, LAYER_EPS, layer_norm};
use crate::model::{Activation, Config};
use crate::source::config::{classifies, fill, int, refuse};
use forja::Result;
use forja::io::gguf::Value;
use serde_json::{Value as Json, json};

pub(super) const ARCH: Arch = Arch {
    name: "bert",
    hugging_face: &["bert", "roberta", "xlm-roberta", "camembert"],
    both_ways: true,
    build: |k| {
        let c = layer_norm(k)?;
        let unrotated = vec![true; c.layers];
        Ok(Config { learned_positions: true, unrotated, activation: Activation::GeluErf, gated: false, ..summed(c) })
    },
    defaults: |config| {
        fill(config, json!({"hidden_size": 768, "num_hidden_layers": 12, "num_attention_heads": 12, "intermediate_size": 3072,
            "max_position_embeddings": 512, "type_vocab_size": 2, "layer_norm_eps": 1e-12,
            "pad_token_id": if config["model_type"] == "bert" { 0 } else { 1 }}));
    },
    activations: &[("hidden_act", &["gelu"]), ("position_embedding_type", &["absolute"])],
    norm_eps: ("layer_norm_eps", LAYER_EPS),
    extra: |s| {
        if s.config["is_decoder"] == true {
            return refuse("is_decoder");
        }
        let context = s.need("max_position_embeddings")?.checked_sub(before(s.config));
        let Some(context) = context else { return refuse("fewer positions than those that are not used") };
        Ok(vec![("context_length", Value::U32(context)), ("tokenizer.ggml.token_type_count", Value::U32(s.need("type_vocab_size")?))])
    },
    root: "encoder",
    first: |remap| remap.rename("^(bert|roberta)\\.", "")?.rename("^encoder\\.layer\\.", "encoder.layers."),
    layer: &[&[
        ("attention.self.query", "attn_q"),
        ("attention.self.key", "attn_k"),
        ("attention.self.value", "attn_v"),
        ("attention.output.dense", "attn_output"),
        ("attention.output.LayerNorm", "attn_output_norm"),
        ("intermediate.dense", "ffn_up"),
        ("output.dense", "ffn_down"),
        ("output.LayerNorm", "layer_output_norm"),
    ]],
    outside: &[
        ("embeddings.word_embeddings", "token_embd"),
        ("embeddings.position_embeddings", "position_embd"),
        ("embeddings.token_type_embeddings", "token_types"),
        ("embeddings.LayerNorm", "token_embd_norm"),
        // BERT has the first matrix of its classifier apart, and RoBERTa with the other one.
        ("pooler.dense", "cls"),
        ("classifier.dense", "cls"),
        ("classifier.out_proj", "cls.output"),
        ("classifier", "cls.output"),
    ],
    remap: |remap, config| {
        let skip = before(config) as usize;
        // To guess the words that are hidden, which nobody uses here, and a matrix without its classifier.
        let remap = remap.exclude("^(cls\\.(predictions|seq_relationship)|lm_head|output)\\.|^embeddings\\.position_ids$")?;
        let remap = if classifies(config) { remap } else { remap.exclude("^cls\\.")? };
        remap.map("^position_embd\\.weight$", move |t| t.narrow(0, skip, t.shape()[0] - skip))
    },
    ..Arch::USUAL
};

/// The rows of the table of positions that no text uses: RoBERTa counts from the one after that of its padding.
fn before(config: &Json) -> u32 {
    if config["model_type"] == "bert" { 0 } else { int(config, "pad_token_id").map_or(0, |pad| pad + 1) }
}

/// With a norm after the embeddings and after the sum of each block, and no other.
pub(super) fn summed(c: Config) -> Config {
    Config { norm_before: false, norm_after: true, norm_first: true, norm_last: false, ..c }
}

/// [`super::layer_norm`] of a model whose states are normalized before each block, and also its embeddings.
pub(super) fn first(k: &super::Keys) -> Result<Config> {
    Ok(Config { norm_first: true, ..layer_norm(k)? })
}
