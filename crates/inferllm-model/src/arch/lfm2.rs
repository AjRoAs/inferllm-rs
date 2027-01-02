//! LFM2 and LFM2.5: a short convolution between two gates in place of attention in most layers.

use super::{Arch, COMMON, RMS_EPS, whole};
use crate::mamba::{Recurrent, RecurrentKind, ShortConvShape};
use crate::model::Config;
use crate::source::config::{Pairs, Settings, fill, int, refuse};
use forja::io::Remap;
use forja::io::gguf::Value;
use forja::{Error, Result};
use serde_json::{Value as Json, json};

pub(super) const ARCH: Arch = Arch {
    name: "lfm2",
    hugging_face: &["lfm2"],
    outer: Some(("lfm2_vl", "lfm2")),
    kv_heads_by_layer: true,
    build: |k| {
        let c = Config::usual(k)?;
        // There the convolution also sees the tokens after.
        if !c.causal || k.num("attention.sliding_window").is_some_and(|n| n > 0.0) {
            return Err(Error::Format(format!("{} that reads both ways, or with a window, is not supported", k.arch.name)));
        }
        let kind = RecurrentKind::ShortConv(ShortConvShape { channels: c.embd, taps: k.int("shortconv.l_cache")? });
        let (recurrent, kv_heads) = Recurrent::instead(k, kind)?;
        // It is the name that the files have for it.
        Ok(Config { recurrent, kv_heads: kv_heads.unwrap_or(c.heads), last_norm: "token_embd_norm", ..c })
    },
    defaults: |config| {
        for (from, to) in [("tie_embedding", "tie_word_embeddings"), ("block_ff_dim", "intermediate_size")] {
            if !config[from].is_null() {
                config[to] = config[from].clone();
            }
        }
        fill(config, json!({"num_key_value_heads": 8, "max_position_embeddings": 128000, "norm_eps": 1e-5, "rope_theta": 1e6,
            "tie_word_embeddings": true, "conv_L_cache": 3, "intermediate_size": 12288, "block_multiple_of": 256,
            "block_ffn_dim_multiplier": 1.0, "block_auto_adjust_ff_dim": true}));
    },
    norm_eps: ("norm_eps", RMS_EPS),
    windows: |_, _| Ok(None),
    extra: |s| {
        let mut all = convolutions(s, &["full_attention"])?;
        all.push(("feed_forward_length", Value::U32(feed_forward(s.config)?)));
        Ok(all)
    },
    layer: &[
        COMMON,
        &[
            ("self_attn.out_proj", "attn_output"),
            ("self_attn.q_layernorm", "attn_q_norm"),
            ("self_attn.k_layernorm", "attn_k_norm"),
            ("conv.in_proj", "shortconv.in_proj"),
            ("conv.conv", "shortconv.conv"),
            ("conv.out_proj", "shortconv.out_proj"),
            ("operator_norm", "attn_norm"),
            ("ffn_norm", "ffn_norm"),
            ("feed_forward.w1", "ffn_gate"),
            ("feed_forward.w3", "ffn_up"),
            ("feed_forward.w2", "ffn_down"),
        ],
    ],
    outside: &[("model.embed_tokens", "token_embd"), ("model.embedding_norm", "token_embd_norm"), ("lm_head", "output")],
    remap: two_axes,
    ..Arch::USUAL
};

/// The convolutions without their axis of 1.
pub(super) fn two_axes(remap: Remap, _: &Json) -> Result<Remap> {
    remap.map("\\.shortconv\\.conv\\.weight$", |t| {
        let shape = [t.shape()[0], t.len() / t.shape()[0].max(1)];
        whole(t).reshape(&shape)
    })
}

/// Which layers have a convolution, and how many tokens it sees. `known` are the kinds of attention that there may be.
pub(super) fn convolutions(s: &Settings, known: &[&str]) -> Result<Pairs> {
    let c = s.config;
    if c["architectures"][0].as_str().is_some_and(|name| name.contains("Bidirectional")) {
        return refuse("attention to the tokens after");
    }
    if c["conv_bias"] == true {
        return refuse("conv_bias");
    }
    let attention: Vec<bool> = match (c["layer_types"].as_array(), c["full_attn_idxs"].as_array()) {
        (Some(kinds), _) => {
            if let Some(other) = kinds.iter().find(|&kind| kind != "conv" && !known.iter().any(|k| kind == k)) {
                return refuse(&format!("layers of type {other}"));
            }
            kinds.iter().map(|kind| kind != "conv").collect()
        }
        (None, Some(some)) => (0..s.layers).map(|i| some.iter().any(|n| *n == i)).collect(),
        (None, None) => vec![true; s.layers as usize],
    };
    let heads = int(c, "num_key_value_heads").unwrap_or(s.heads);
    let heads = attention.into_iter().map(|on| Value::U32(if on { heads } else { 0 }));
    Ok(vec![
        ("attention.head_count_kv", Value::Array(heads.collect())),
        ("shortconv.l_cache", Value::U32(s.need("conv_L_cache")?)),
        ("vocab_size", Value::U32(s.need("vocab_size")?)),
    ])
}

/// The real size, that `config.json` does not have.
fn feed_forward(config: &Json) -> Result<u32> {
    let size = crate::source::config::need(config, "intermediate_size")?;
    if config["block_auto_adjust_ff_dim"] != true {
        return Ok(size);
    }
    let size = 2 * u64::from(size) / 3;
    let Some(times) = config["block_ffn_dim_multiplier"].as_f64() else { return Ok(size as u32) };
    let multiple = config["block_multiple_of"].as_u64().unwrap_or(256).max(1);
    Ok((((times * size as f64) as u64).div_ceil(multiple) * multiple) as u32)
}

#[cfg(test)]
mod tests {
    #[test]
    fn sizes_of_the_published_ones() {
        for (said, real) in [(6656, 4608), (10240, 6912), (12288, 8192)] {
            let config = serde_json::json!({"intermediate_size": said, "block_auto_adjust_ff_dim": true,
                "block_ffn_dim_multiplier": 1.0, "block_multiple_of": 256});
            assert_eq!(super::feed_forward(&config).unwrap(), real);
        }
    }
}
