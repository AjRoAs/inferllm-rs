//! ModernBERT: the norms go before each block, and two of every three layers have a window, with positions of their own.

use super::{Arch, LAYER_EPS, bert};
use crate::model::{Activation, Pooling};
use crate::source::config::{classifies, fill, refuse, rope_kind};
use forja::io::gguf::Value;
use forja::nn::Rope;
use serde_json::{Value as Json, json};

const EVERY: usize = 3;

pub(super) const ARCH: Arch = Arch {
    name: "modern-bert",
    hugging_face: &["modernbert"],
    both_ways: true,
    build: |k| {
        let mut c = bert::first(k)?;
        c.activation = match k.get("hidden_activation").or(k.get("hidden_act")).and_then(Value::as_str) {
            None | Some("gelu") => Activation::GeluErf,
            Some("silu") => Activation::Silu,
            Some(other) => return refuse(&format!("activation {other}")),
        };
        if let Some(window) = k.num("attention.sliding_window").map(|w| w as usize).filter(|&w| w > 0) {
            let pattern = k.get("attention.sliding_window_pattern");
            let every = pattern.and_then(Value::as_u64).map_or(EVERY, |n| n as usize).max(1);
            let each = pattern.and_then(Value::as_array);
            // The first of each group is the one without it.
            let on = |i: usize| each.map_or(!i.is_multiple_of(every), |all| all.get(i).and_then(Value::as_bool) == Some(true));
            c.windows = (0..c.layers).map(|i| on(i).then_some(window)).collect();
            let base = k.num("rope.freq_base_swa").unwrap_or(10000.0) as f32;
            c.local_rope = Some(Rope { base, ..c.rope.clone() });
        }
        if k.get("classifier.pooling_type").is_none() {
            c.classifier.pooling = Pooling::Mean;
        }
        if k.get("classifier.activation").is_none() {
            c.classifier.activation = Activation::GeluErf;
        }
        Ok(c)
    },
    defaults: |config| {
        fill(config, json!({"hidden_size": 768, "intermediate_size": 1152, "num_hidden_layers": 22, "num_attention_heads": 12,
            "max_position_embeddings": 8192, "norm_eps": 1e-5, "local_attention": 128, "hidden_activation": "gelu",
            "classifier_pooling": "cls", "classifier_activation": "gelu"}));
        let base = config["global_rope_theta"].as_f64().unwrap_or(160000.0);
        fill(config, json!({"rope_theta": base}));
    },
    activations: &[("hidden_activation", &["gelu", "silu"])],
    norm_eps: ("norm_eps", LAYER_EPS),
    local_rope: true,
    windows: |config, layers| {
        let every = config["global_attn_every_n_layers"].as_u64().unwrap_or(EVERY as u64).max(1) as usize;
        let usual = |i| i % every != 0;
        let each: Vec<bool> = match config["layer_types"].as_array() {
            Some(kinds) if kinds.len() != layers => return refuse("layer_types of another number of layers"),
            Some(kinds) => kinds.iter().map(|k| k == "sliding_attention").collect(),
            None => (0..layers).map(usual).collect(),
        };
        match config["local_attention"].as_u64().and_then(|w| u32::try_from(w).ok()) {
            Some(window @ 1..) => Ok(Some((window, Some(each)))),
            _ => refuse(&format!("local_attention {}", config["local_attention"])),
        }
    },
    extra: |s| {
        for (what, rope) in [("global", s.rope), ("local", s.local)] {
            if !matches!(rope_kind(rope), None | Some("default")) {
                return refuse(&format!("scaling of the {what} positions"));
            }
        }
        let base = s.local["rope_theta"].as_f64().or(s.config["local_rope_theta"].as_f64()).unwrap_or(10000.0);
        let text = |key: &str| Value::String(s.config[key].as_str().unwrap_or_default().into());
        let mut out = vec![("rope.freq_base_swa", Value::F32(base as f32)), ("hidden_act", text("hidden_activation"))];
        if classifies(s.config) {
            let pooling = match s.config["classifier_pooling"].as_str() {
                Some("mean") => 1,
                Some("cls") => 2,
                _ => return refuse(&format!("classifier_pooling {}", s.config["classifier_pooling"])),
            };
            out.extend([("classifier.pooling_type", Value::U32(pooling)), ("classifier.activation", text("classifier_activation"))]);
        }
        Ok(out)
    },
    first: |remap| remap.rename("^model\\.(embeddings|final_norm)\\.", "$1."),
    layer: &[&[
        ("attn.Wqkv", "attn_qkv"),
        ("attn.Wo", "attn_output"),
        ("attn_norm", "attn_norm"),
        ("mlp.Wi", "ffn_up"),
        ("mlp.Wo", "ffn_down"),
        ("mlp_norm", "ffn_norm"),
    ]],
    outside: &[
        ("embeddings.tok_embeddings", "token_embd"),
        ("embeddings.norm", "token_embd_norm"),
        ("final_norm", "output_norm"),
        ("head.dense", "cls"),
        ("head.norm", "cls.norm"),
        ("classifier", "cls.output"),
    ],
    remap: |remap, config: &Json| {
        // To guess the words that are hidden.
        if classifies(config) { Ok(remap) } else { remap.exclude("^(cls|decoder)\\.") }
    },
    ..Arch::USUAL
};
