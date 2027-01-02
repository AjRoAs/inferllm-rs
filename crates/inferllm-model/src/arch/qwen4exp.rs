//! Qwen4, with experts and without them: the layers of Qwen3.5 with the states of [`crate::hyper`] in place of their norms, the
//! attention of [`crate::sparse`] and, in one layer, the table of [`crate::engram`].

use super::{Arch, COMMON, Keys, qwen2moe, qwen35, whole, with_states};
use crate::engram::{EngramShape, constants};
use crate::hyper::HyperShape;
use crate::model::Config;
use crate::source::config::{Pairs, Settings, fill, int, refuse};
use crate::sparse::SparseShape;
use forja::io::gguf::Value;
use forja::{Error, Result};
use serde_json::{Value as Json, json};

pub(super) const ARCH: Arch = Arch {
    name: "qwen4exp",
    hugging_face: &["qwen4_moe_text", "qwen4_exp_text", "qwen4_text"],
    outer: &[("qwen4_moe", "qwen4_moe_text"), ("qwen4_exp", "qwen4_exp_text"), ("qwen4", "qwen4_text")],
    build,
    partial_rope: true,
    defaults,
    windows: |config, _| {
        let known = |kind: &Json| ["linear_attention", "full_attention", "indexed_attention"].iter().any(|k| kind == k);
        match config["layer_types"].as_array() {
            Some(kinds) if !kinds.iter().all(known) => refuse(&format!("layer_types {}", config["layer_types"])),
            _ => Ok(None),
        }
    },
    extra,
    layer: &[
        COMMON,
        // Before those of Qwen3.5, none of which has the norms of a layer here.
        &[
            ("attn_hyper_connection.hc_norm", "hc_attn_norm"),
            ("attn_hyper_connection.input_mix_weight_down", "hc_attn_down"),
            ("attn_hyper_connection.input_mix_weight_up", "hc_attn_up"),
            ("attn_hyper_connection.block_inject_weight", "hc_attn_inject"),
            ("mlp_hyper_connection.hc_norm", "hc_ffn_norm"),
            ("mlp_hyper_connection.input_mix_weight_down", "hc_ffn_down"),
            ("mlp_hyper_connection.input_mix_weight_up", "hc_ffn_up"),
            ("mlp_hyper_connection.block_inject_weight", "hc_ffn_inject"),
            ("self_attn.indexer.index_qk_proj", "indexer.qk_proj"),
            ("self_attn.indexer.q_layernorm", "indexer.q_norm"),
            ("self_attn.indexer.k_layernorm", "indexer.k_norm"),
            ("ple.key_proj", "ple_key"),
            ("ple.value_proj", "ple_value"),
            ("ple.norm_key", "ple_norm_key"),
            ("ple.norm_query", "ple_norm_query"),
            ("ple.norm_conv", "ple_norm_conv"),
            ("ple.conv1d", "ple_conv1d"),
            ("linear_attn.in_proj_qkv", "attn_qkv"),
            ("linear_attn.in_proj_z", "attn_gate"),
            ("linear_attn.in_proj_a", "ssm_alpha"),
            ("linear_attn.in_proj_b", "ssm_beta"),
        ],
        qwen35::LINEAR,
    ],
    alone: qwen35::ARCH.alone,
    outside: &[
        ("model.embed_tokens", "token_embd"),
        ("model.hyper_connection_mixer.hc_norm", "output_hc_norm"),
        ("model.hyper_connection_mixer.input_mix_weight_down", "output_hc_down"),
        ("model.hyper_connection_mixer.input_mix_weight_up", "output_hc_up"),
        ("lm_head", "output"),
    ],
    first: |remap| {
        remap
            // `constants` and `Source::open_with` have them.
            .exclude("\\.ple_embedding\\.(layer_multipliers|ngram_heads_offsets|ngram_heads_vocab_sizes)$")?
            .rename("^.*\\.ple_embedding\\.ngram_embedding\\.shard_(\\d+)\\.", "per_layer_token_embd.$1.")?
            .rename("^.*\\.ple_embedding\\.ngram_embedding\\.", "per_layer_token_embd.")?
            .rename("^(model\\.language_model\\.|language_model\\.model\\.)?hyper_connection_mixer\\.", "model.hyper_connection_mixer.")
    },
    remap: |remap, config| {
        // Stored as what is added to 1, but for that of the linear attention.
        let norms = "(hc|hc_attn|hc_ffn|attn_q|attn_k|indexer\\.q|indexer\\.k)_norm\\.weight$|\\.ple_norm_(key|query|conv)\\.weight$";
        let remap = remap.map(norms, |t| &whole(t) + 1.0)?.map("\\.ple_conv1d\\.weight$", |t| {
            let shape = [t.shape()[0], t.len() / t.shape()[0].max(1)];
            t.reshape(&shape)
        })?;
        with_states(qwen35::by_turns(remap, config)?, config)
    },
    ..Arch::USUAL
};

fn build(k: &Keys) -> Result<Config> {
    let mut c = (qwen35::ARCH.build)(k)?;
    let bad = |why: &str| Err(Error::Format(format!("{}: {why}", k.arch.name)));
    let Some((shape, linear)) = &mut c.delta else { unreachable!("that of Qwen3.5 puts it") };
    shape.sigmoid = true;
    let hyper = HyperShape { count: k.int("hyper_connection.count")?, rank: k.int("hyper_connection.low_rank")? };
    if hyper.count < 2 || hyper.count > 64 || hyper.rank == 0 {
        return bad("hyper-connections of these sizes are not supported");
    }
    // Of the layers with attention: those with linear attention have none.
    let ratios = match k.get("attention.compress_ratios") {
        Some(Value::Array(each)) if each.len() >= c.layers => each.iter().map(|n| n.as_u64().unwrap_or(0) as usize).collect(),
        Some(one) => vec![one.as_u64().unwrap_or(0) as usize; c.layers],
        None => vec![0; c.layers],
    };
    let mut ratios: Vec<usize> = ratios.into_iter().zip(linear.iter()).filter(|(_, linear)| !**linear).map(|(ratio, _)| ratio).collect();
    ratios.dedup();
    let sparse = match ratios[..] {
        [] => None,
        [ratio] => {
            let s = SparseShape {
                heads: k.int("attention.indexer.head_count")?,
                key: k.int("attention.indexer.key_length")?,
                budget: k.int("attention.indexer.top_k")?,
                ratio,
            };
            if ratio < 2 || s.budget == 0 || !s.budget.is_multiple_of(ratio) || s.heads == 0 || s.key < c.rope.dims {
                return bad("sparse attention of these sizes is not supported");
            }
            Some(s)
        }
        _ => return bad("sparse attention that is not the same in all its layers is not supported"),
    };
    c.engram = engram(k, linear)?;
    Ok(Config { hyper: Some(hyper), sparse, named_by_place: false, norm_before: false, norm_last: false, ..c })
}

fn engram(k: &Keys, linear: &[bool]) -> Result<Option<EngramShape>> {
    let list = |key: &str| -> Result<Vec<u64>> {
        let all = k.get(key).and_then(Value::as_array).and_then(|all| all.iter().map(Value::as_u64).collect());
        all.ok_or_else(|| Error::Format(format!("missing {}.{key}", k.arch.name)))
    };
    let layers = if k.get("ple.layers").is_some() { list("ple.layers")? } else { Vec::new() };
    let layer = match layers[..] {
        [] => return Ok(None),
        [layer] if linear.get(layer as usize) == Some(&true) => layer as usize,
        _ => return Err(Error::Format(format!("{}: a table of groups of tokens in the layers {layers:?} is not supported", k.arch.name))),
    };
    let shape = EngramShape {
        layer,
        tokens: k.int("ple.ngram_size")?,
        heads: k.int("ple.heads_per_ngram")?,
        row: k.int("embedding_length_per_layer_input")?,
        kernel: k.int("ple.conv_kernel")?,
        end: k.int("ple.eos_token_id")? as u32,
        factors: list("ple.layer_multipliers")?,
        starts: list("ple.head_offsets")?,
        sizes: list("ple.head_vocab_sizes")?,
    };
    shape.check()?;
    Ok(Some(shape))
}

fn defaults(config: &mut Json) {
    let dense = config["model_type"] == "qwen4_text";
    fill(config, json!({"norm_topk_prob": true, "hc_count": 4, "hc_lowrank": 320, "rms_norm_eps": 1e-6, "head_dim": 256,
        "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_num_key_heads": 16,
        "linear_num_value_heads": 32, "max_position_embeddings": 32768, "num_key_value_heads": 2}));
    if dense {
        fill(config, json!({"intermediate_size": 12288, "indexer_n_heads": 16}));
    } else {
        fill(config, json!({"moe_intermediate_size": 512, "shared_expert_intermediate_size": 512, "num_experts": 512,
            "num_experts_per_tok": 10}));
    }
    if config["model_type"] != "qwen4_exp_text" {
        fill(config, json!({"indexer_n_heads": 4, "indexer_kv_heads": 1, "indexer_head_dim": 256, "indexer_budget": 2048,
            "indexer_compress_ratio": 4}));
    }
}

fn extra(s: &Settings) -> Result<Pairs> {
    let c = s.config;
    // GGUF has no key for it, and llama.cpp takes it for granted.
    if c["output_gate_type"] != "sigmoid" {
        return refuse("linear attention whose output_gate_type is not sigmoid");
    }
    if c["indexer_kv_heads"] != 1 {
        return refuse("an index of attention without one head of keys");
    }
    let mut all = qwen35::linear_attention(s)?;
    if int(c, "num_experts").is_some_and(|n| n > 0) {
        all.extend((qwen2moe::ARCH.extra)(s)?);
    }
    let ratio = s.need("indexer_compress_ratio")?;
    let every = int(c, "full_attention_interval").unwrap_or(4).max(1);
    let kinds = c["layer_types"].as_array();
    let linear = |i: u32| kinds.map_or(!(i + 1).is_multiple_of(every), |kinds| kinds.get(i as usize).is_some_and(|k| k == "linear_attention"));
    let ratios = (0..s.layers).map(|i| Value::U32(if linear(i) { 0 } else { ratio })).collect();
    all.extend([
        ("hyper_connection.count", Value::U32(s.need("hc_count")?)),
        ("hyper_connection.low_rank", Value::U32(s.need("hc_lowrank")?)),
        ("attention.indexer.head_count", Value::U32(s.need("indexer_n_heads")?)),
        ("attention.indexer.key_length", Value::U32(s.need("indexer_head_dim")?)),
        ("attention.indexer.top_k", Value::U32(s.need("indexer_budget")?)),
        ("attention.compress_ratios", Value::Array(ratios)),
    ]);
    let layers = c["ple_layer_ids"].as_array().filter(|layers| !layers.is_empty());
    let Some(layers) = layers else { return Ok(all) };
    let layer = match layers[..] {
        [ref one] => one.as_u64().and_then(|n| u32::try_from(n).ok()?.checked_sub(1)),
        _ => None,
    };
    let Some(layer) = layer else { return refuse(&format!("ple_layer_ids {}", c["ple_layer_ids"])) };
    let or = |key: &str, other: u32| if c[key].is_null() { Ok(other) } else { s.need(key) };
    let (tokens, heads, base) = (or("ngram_size", 3)?, or("heads_per_ngram", 8)?, or("ngram_vocab_size_base", 20_000_000)?);
    let (width, parts) = (or("ple_embed_dim", s.embd)?, tokens.saturating_sub(1).saturating_mul(heads));
    if !(2..=8).contains(&tokens) || !(1..=64).contains(&heads) || base > 100_000_000 || !width.is_multiple_of(parts) {
        return refuse("a table of groups of tokens of these sizes");
    }
    // transformers takes the first of a list.
    let end = if c["eos_token_id"].is_array() { &c["eos_token_id"][0] } else { &c["eos_token_id"] };
    let Some(end) = end.as_u64().and_then(|n| u32::try_from(n).ok()) else { return refuse("ple_layer_ids without eos_token_id") };
    let seed = c["seed"].as_u64().unwrap_or(1234);
    let (factors, starts, sizes) = constants(s.need("vocab_size")?.into(), tokens.into(), heads.into(), base.into(), seed);
    let list = |all: Vec<u64>| Value::Array(all.into_iter().map(Value::U64).collect());
    all.extend([
        ("ple.layers", Value::Array(vec![Value::U32(layer)])),
        ("ple.ngram_size", Value::U32(tokens)),
        ("ple.heads_per_ngram", Value::U32(heads)),
        ("ple.conv_kernel", Value::U32(or("ple_conv_kernel_size", 4)?)),
        ("ple.eos_token_id", Value::U32(end)),
        ("embedding_length_per_layer_input", Value::U32(width / parts)),
        (FACTORS, list(factors)),
        (STARTS, list(starts)),
        (SIZES, list(sizes)),
    ]);
    Ok(all)
}

const FACTORS: &str = "ple.layer_multipliers";
const STARTS: &str = "ple.head_offsets";
const SIZES: &str = "ple.head_vocab_sizes";

/// The keys of what a directory of Hugging Face also has as tensors, which count more than what `config.json` gives.
pub(crate) const CONSTANTS: [(&str, &str); 3] =
    [("layer_multipliers", FACTORS), ("ngram_heads_offsets", STARTS), ("ngram_heads_vocab_sizes", SIZES)];
