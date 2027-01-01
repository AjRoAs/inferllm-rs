//! The BERT of Jina Embeddings v2 and of their first rerankers: the scores of attention fall with the distance, and the
//! feed-forward layer has a gate.

use super::{Arch, Names, bert, layer_norm};
use crate::model::{Activation, Config, Distance};
use crate::source::config::{classifies, refuse};
use forja::Error;
use forja::io::gguf::Value;
use forja::nn::alibi_slopes;

/// A key of this crate, for the slopes of a model that are not those of ALiBi.
const SLOPES: &str = "attention.alibi_slopes";

pub(super) const ARCH: Arch = Arch {
    name: "jina-bert-v2",
    // `bert`, with `position_embedding_type`.
    hugging_face: &[],
    build: |k| {
        let c = layer_norm(k)?;
        let slopes = match k.get(SLOPES).and_then(Value::as_array) {
            None => alibi_slopes(c.heads),
            Some(all) => all.iter().filter_map(Value::as_f64).map(|v| v as f32).collect(),
        };
        if slopes.len() != c.heads {
            return Err(Error::Format(format!("{SLOPES}: {} for {} heads", slopes.len(), c.heads)));
        }
        let (unrotated, distance) = (vec![true; c.layers], Some(Distance::Slopes(slopes)));
        Ok(Config { distance, unrotated, activation: Activation::GeluErf, ..bert::summed(c) })
    },
    activations: &[("hidden_act", &["gelu"]), ("position_embedding_type", &["alibi"]), ("feed_forward_type", &["geglu"])],
    extra: |s| {
        if !s.config["feed_forward_type"].is_string() {
            return refuse("a Jina BERT without feed_forward_type");
        }
        let mut out = vec![("tokenizer.ggml.token_type_count", Value::U32(s.need("type_vocab_size")?))];
        // The code that comes with the rerankers v1 halves the slopes of the heads after the last power of two, and that of
        // the other models does not. They are the ones that do not say that they classify.
        let power = 1 << s.heads.ilog2();
        if classifies(s.config) && s.config["architectures"][0] == "JinaBertModelForSequenceClassification" && s.heads > power {
            let slopes = alibi_slopes(s.heads as usize).into_iter().enumerate();
            let slopes = slopes.map(|(i, slope)| Value::F32(if i < power as usize { slope } else { slope / 2.0 }));
            out.push((SLOPES, Value::Array(slopes.collect())));
        }
        Ok(out)
    },
    layer: &[GATED, bert::ARCH.layer[0]],
    ..bert::ARCH
};

/// What is not as in BERT, by the names of the two versions of its code.
const GATED: Names = &[
    ("attention.self.layer_norm_q", "attn_q_norm"),
    ("attention.self.layer_norm_k", "attn_k_norm"),
    ("layer_norm_1", "attn_norm_2"),
    ("layer_norm_2", "layer_output_norm"),
    ("mlp.gated_layers", "ffn_up"),
    ("mlp.wo", "ffn_down"),
    ("mlp.layernorm", "layer_output_norm"),
    ("mlp.up_gated_layer", "ffn_up"),
    ("mlp.down_layer", "ffn_down"),
];
