//! T5 and its relatives with the same shape, such as Flan-T5, MADLAD and mT5: a part reads the text, where each token sees
//! all the others, and another one writes.

use super::{Arch, Keys, Names, RMS_EPS};
use crate::model::{Activation, Config, Distance, Writer};
use crate::source::config::{int, refuse};
use forja::Result;
use forja::io::gguf::Value;

/// How far the distances between tokens are told apart. GGUF does not say it, and llama.cpp has this one.
const MOST: u32 = 128;

/// A key of this crate: see [`Writer::scaled`].
const SCALED: &str = "scale_decoder_outputs";

pub(super) const ARCH: Arch = Arch {
    name: "t5",
    hugging_face: &["t5", "mt5"],
    both_ways: true,
    build: |k| {
        let layers = k.int("decoder_block_count").unwrap_or(k.int("block_count")?);
        // Without it, that of llama.cpp: the one that fills.
        let start = k.int("decoder_start_token_id").unwrap_or(0) as u32;
        let scaled = k.get(SCALED).and_then(Value::as_bool) != Some(false);
        let c = reads(k)?;
        // As many tokens to write as to read: the file counts each part on its own.
        Ok(Config { writer: Some(Writer { layers, start, scaled }), context: 2 * c.context, ..c })
    },
    defaults: |config| {
        for (ours, theirs, usual) in [
            ("hidden_size", "d_model", 512),
            ("intermediate_size", "d_ff", 2048),
            ("head_dim", "d_kv", 64),
            ("num_hidden_layers", "num_layers", 6),
            ("num_attention_heads", "num_heads", 8),
            ("max_position_embeddings", "n_positions", 512),
            ("relative_attention_num_buckets", "", 32),
            ("relative_attention_max_distance", "", MOST),
        ] {
            if config[ours].is_null() {
                config[ours] = int(config, theirs).unwrap_or(usual).into();
            }
        }
        for (key, usual) in [("layer_norm_epsilon", 1e-6.into()), ("feed_forward_proj", "relu".into()), ("tie_word_embeddings", true.into())] {
            if config[key].is_null() {
                config[key] = usual;
            }
        }
    },
    activations: &[("feed_forward_proj", &["relu", "gated-gelu"])],
    norm_eps: ("layer_norm_epsilon", RMS_EPS),
    extra: |s| {
        if s.need("relative_attention_max_distance")? != MOST {
            return refuse("relative_attention_max_distance");
        }
        let mut out = vec![("attention.relative_buckets_count", Value::U32(s.need("relative_attention_num_buckets")?))];
        if !reads_only(s.config) {
            out.push(("decoder_block_count", Value::U32(int(s.config, "num_decoder_layers").unwrap_or(s.need("num_hidden_layers")?))));
            out.push(("decoder_start_token_id", Value::U32(s.need("decoder_start_token_id")?)));
            if s.config["scale_decoder_outputs"] == false {
                out.push((SCALED, Value::Bool(false)));
            }
        }
        Ok(out)
    },
    // The same table again, and values that nobody uses.
    first: |remap| remap.exclude("^(encoder|decoder)\\.embed_tokens\\.|\\.EncDecAttention\\.relative_attention_bias\\."),
    layer: &[],
    sides: &[("encoder.block", "enc.blk", READS), ("decoder.block", "dec.blk", WRITES)],
    outside: &[
        ("shared", "token_embd"),
        ("encoder.final_layer_norm", "enc.output_norm"),
        ("decoder.final_layer_norm", "dec.output_norm"),
        ("lm_head", "output"),
    ],
    remap: |remap, config| if reads_only(config) { remap.exclude("^(dec|output)\\.") } else { Ok(remap) },
    ..Arch::USUAL
};

/// The part that reads.
pub(super) fn reads(k: &Keys) -> Result<Config> {
    let c = Config::usual(k)?;
    let buckets = k.int("attention.relative_buckets_count")?;
    // The values are in a tensor: `Model::read` puts them here, and sees there whether there is a gate.
    let distance = Some(Distance::Buckets { values: Vec::new(), buckets, most: MOST as usize });
    let unrotated = vec![true; c.layers];
    Ok(Config { distance, unrotated, within: "enc.", score_scale: Some(1.0), activation: Activation::Relu, gated: false, ..c })
}

const READS: Names = &[
    ("layer.0.SelfAttention.q", "attn_q"),
    ("layer.0.SelfAttention.k", "attn_k"),
    ("layer.0.SelfAttention.v", "attn_v"),
    ("layer.0.SelfAttention.o", "attn_o"),
    ("layer.0.SelfAttention.relative_attention_bias", "attn_rel_b"),
    ("layer.0.layer_norm", "attn_norm"),
    ("layer.1.DenseReluDense.wi", "ffn_up"),
    ("layer.1.DenseReluDense.wi_0", "ffn_gate"),
    ("layer.1.DenseReluDense.wi_1", "ffn_up"),
    ("layer.1.DenseReluDense.wo", "ffn_down"),
    ("layer.1.layer_norm", "ffn_norm"),
];

const WRITES: Names = &[
    ("layer.0.SelfAttention.q", "attn_q"),
    ("layer.0.SelfAttention.k", "attn_k"),
    ("layer.0.SelfAttention.v", "attn_v"),
    ("layer.0.SelfAttention.o", "attn_o"),
    ("layer.0.SelfAttention.relative_attention_bias", "attn_rel_b"),
    ("layer.0.layer_norm", "attn_norm"),
    ("layer.1.EncDecAttention.q", "cross_attn_q"),
    ("layer.1.EncDecAttention.k", "cross_attn_k"),
    ("layer.1.EncDecAttention.v", "cross_attn_v"),
    ("layer.1.EncDecAttention.o", "cross_attn_o"),
    ("layer.1.layer_norm", "cross_attn_norm"),
    ("layer.2.DenseReluDense.wi", "ffn_up"),
    ("layer.2.DenseReluDense.wi_0", "ffn_gate"),
    ("layer.2.DenseReluDense.wi_1", "ffn_up"),
    ("layer.2.DenseReluDense.wo", "ffn_down"),
    ("layer.2.layer_norm", "ffn_norm"),
];

/// Whether the model has only the part that reads, or is used as if it had.
pub(crate) fn reads_only(config: &serde_json::Value) -> bool {
    config["architectures"][0].as_str().is_some_and(|a| a.ends_with("EncoderModel"))
}
