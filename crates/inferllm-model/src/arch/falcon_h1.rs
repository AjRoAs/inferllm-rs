//! Falcon-H1: in every layer attention and Mamba 2 read the same, and their results are added. Its many factors are in
//! the weights of a GGUF file, and in `config.json` of a directory of Hugging Face.

use super::{Arch, COMMON, factor, mamba2, need_factor, whole};
use crate::mamba::{Mamba2Shape, Place, Recurrent, RecurrentKind};
use crate::model::Config;
use crate::source::config::{Pairs, Settings, fill, int, refuse};
use forja::io::Remap;
use forja::io::gguf::Value;
use forja::{Device, Result, Tensor};
use serde_json::{Value as Json, json};

pub(super) const ARCH: Arch = Arch {
    name: "falcon-h1",
    hugging_face: &["falcon_h1"],
    build: |k| {
        let c = Config::usual(k)?;
        let RecurrentKind::Mamba2(shape) = mamba2::shape(k)? else { unreachable!("it is of Mamba 2") };
        // Only the largest ones have the norm.
        let kind = RecurrentKind::Mamba2(Mamba2Shape { normed: false, ..shape });
        Ok(Config {
            recurrent: Some(Recurrent { kind, layers: vec![true; c.layers], place: Place::Beside }),
            logit_scale: factor(k, "logit_scale").map(|f| 1.0 / f),
            ..c
        })
    },
    defaults: |config| {
        for (key, len) in LISTS {
            if config[key].is_null() {
                config[key] = vec![1.0; len].into();
            }
        }
        fill(config, FACTORS.into_iter().map(|key| (key.to_string(), json!(1.0))).collect());
        fill(config, json!({"mamba_d_ssm": 1024, "mamba_n_heads": 128, "mamba_n_groups": 1, "mamba_d_state": 256,
            "mamba_d_conv": 4, "mamba_expand": 2, "mamba_norm_before_gate": true}));
    },
    windows: |_, _| Ok(None),
    extra,
    layer: &[
        COMMON,
        &[
            ("mamba.in_proj", "ssm_in"),
            ("mamba.conv1d", "ssm_conv1d"),
            ("mamba.norm", "ssm_norm"),
            ("mamba.out_proj", "ssm_out"),
            ("feed_forward.gate_proj", "ffn_gate"),
            ("feed_forward.up_proj", "ffn_up"),
            ("feed_forward.down_proj", "ffn_down"),
        ],
    ],
    alone: &[
        ("mamba.A_log", "ssm_a"),
        ("mamba.D", "ssm_d"),
        ("mamba.dt_bias", "ssm_dt.bias"),
        ("pre_ff_layernorm.weight", "ffn_norm"),
    ],
    outside: &[("model.embed_tokens", "token_embd"), ("model.final_layernorm", "output_norm"), ("lm_head", "output")],
    remap: with_factors,
    ..Arch::USUAL
};

const FACTORS: [&str; 7] = [
    "embedding_multiplier",
    "lm_head_multiplier",
    "attention_in_multiplier",
    "attention_out_multiplier",
    "key_multiplier",
    "ssm_in_multiplier",
    "ssm_out_multiplier",
];
/// Those of the gate and the output of the feed-forward layer, and those of what Mamba 2 takes from its first matrix.
const LISTS: [(&str, usize); 2] = [("mlp_multipliers", 2), ("ssm_multipliers", 5)];

/// The size of what goes through Mamba 2.
fn inner(config: &Json) -> u32 {
    let of = |key: &str| int(config, key).unwrap_or(0);
    int(config, "mamba_d_ssm").unwrap_or(of("mamba_expand").saturating_mul(of("hidden_size")))
}

fn extra(s: &Settings) -> Result<Pairs> {
    let c = s.config;
    for key in FACTORS {
        need_factor(s, key)?;
    }
    for (key, len) in LISTS {
        if !c[key].as_array().is_some_and(|l| l.len() == len && l.iter().all(Json::is_number)) {
            return refuse(&format!("{key} {}", c[key]));
        }
    }
    // The factors are for matrices alone, and the other order is not that of Mamba 2.
    for key in ["attention_bias", "mlp_bias", "mamba_proj_bias", "projectors_bias"] {
        if c[key] == true {
            return refuse(key);
        }
    }
    if c["mamba_rms_norm"] == true && c["mamba_norm_before_gate"] == true {
        return refuse("mamba_norm_before_gate");
    }
    let mut out = mamba2::sizes(s, inner(c))?;
    if c["tie_word_embeddings"] == true {
        // One matrix cannot have both factors. llama.cpp does not read this, which changes the temperature there.
        let of = |key: &str| c[key].as_f64().expect("it was checked");
        out.push(("logit_scale", Value::F32((of("embedding_multiplier") / of("lm_head_multiplier")) as f32)));
    }
    Ok(out)
}

/// The weights with their factors, as llama.cpp's converter leaves them.
fn with_factors(mut remap: Remap, config: &Json) -> Result<Remap> {
    let of = |v: &Json| v.as_f64().unwrap_or(1.0) as f32;
    let [table, head, before, after, key, ssm_in, ssm_out] = FACTORS.map(|key| of(&config[key]));
    let mlp = &config["mlp_multipliers"];
    let all = [
        ("token_embd", table),
        ("output", if config["tie_word_embeddings"] == true { table } else { head }),
        ("attn_q", before),
        ("attn_k", before * key),
        ("attn_v", before),
        ("attn_output", after),
        ("ssm_out", ssm_out),
        ("ffn_gate", of(&mlp[0])),
        ("ffn_down", of(&mlp[1])),
    ];
    for (name, factor) in all.into_iter().filter(|&(_, factor)| factor != 1.0) {
        remap = remap.map(&format!("^(blk\\.\\d+\\.)?{name}\\.weight$"), move |t| &whole(t) * factor)?;
    }
    // The gate, what goes through, what enters the state, what leaves it and the step have one each.
    let inner = inner(config) as usize;
    let size = |key: &str| int(config, key).unwrap_or(0) as usize;
    let state = size("mamba_n_groups") * size("mamba_d_state");
    let sizes = [inner, inner, state, state, size("mamba_n_heads")];
    let each: Vec<f32> = (0..5).flat_map(|i| vec![ssm_in * of(&config["ssm_multipliers"][i]); sizes[i]]).collect();
    if each.iter().any(|&f| f != 1.0) {
        remap = remap.map("\\.ssm_in\\.weight$", move |t| {
            &whole(t) * &Tensor::from_vec(each.clone(), &[each.len(), 1], &Device::cpu())
        })?;
    }
    mamba2::with_heads(remap, config)
}
