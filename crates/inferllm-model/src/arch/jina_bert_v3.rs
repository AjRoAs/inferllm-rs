//! Jina Embeddings v3: an XLM-RoBERTa whose positions rotate. Its adapters for each task go apart, with `--lora`.

use super::{Arch, LAYER_EPS, bert, layer_norm};
use crate::model::{Activation, Config};
use crate::source::config::{classifies, fill, refuse};
use serde_json::json;

pub(super) const ARCH: Arch = Arch {
    name: "jina-bert-v3",
    // The files of Jina say that they are an XLM-RoBERTa, or nothing.
    hugging_face: &["jina_embeddings_v3"],
    both_ways: true,
    build: |k| Ok(Config { activation: Activation::GeluErf, gated: false, ..bert::summed(layer_norm(k)?) }),
    defaults: |config| {
        let base = config["rotary_emb_base"].as_f64().unwrap_or(20000.0);
        fill(config, json!({"hidden_size": 1024, "num_hidden_layers": 24, "num_attention_heads": 16, "intermediate_size": 4096,
            "max_position_embeddings": 8194, "type_vocab_size": 1, "layer_norm_eps": 1e-5, "pad_token_id": 1, "rope_theta": base}));
    },
    activations: &[("hidden_act", &["gelu"]), ("position_embedding_type", &["rotary"])],
    norm_eps: ("layer_norm_eps", LAYER_EPS),
    extra: |s| if classifies(s.config) { refuse("a classifier of Jina v3") } else { (bert::ARCH.extra)(s) },
    first: |remap| {
        remap
            .rename("^roberta\\.", "")?
            // What the adapters of all the tasks change, without them.
            .exclude("\\.parametrizations\\.weight\\.0\\.lora_[AB]$|^pooler\\.")?
            .rename("\\.parametrizations\\.weight\\.original$", ".weight")?
            .rename("^encoder\\.layers\\.", "layers.")
    },
    layer: &[&[
        ("self_attn.q_proj", "attn_q"),
        ("self_attn.k_proj", "attn_k"),
        ("self_attn.v_proj", "attn_v"),
        ("self_attn.o_proj", "attn_output"),
        ("mixer.Wqkv", "attn_qkv"),
        ("mixer.out_proj", "attn_output"),
        ("mlp.fc1", "ffn_up"),
        ("mlp.fc2", "ffn_down"),
        ("post_attention_layernorm", "attn_output_norm"),
        ("post_mlp_layernorm", "layer_output_norm"),
        ("norm1", "attn_output_norm"),
        ("norm2", "layer_output_norm"),
    ]],
    outside: super::nomic_bert::ARCH.outside,
    ..Arch::USUAL
};
