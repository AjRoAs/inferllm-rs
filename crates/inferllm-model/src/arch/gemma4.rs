//! The text of Gemma 4. Its layers with a window have other heads and positions than the rest. In E2B and E4B the last ones
//! read the keys and values of others, and each layer gets something of the token apart from its state. In 26B-A4B each
//! token goes through a usual feed-forward layer and through experts.

use super::{Arch, COMMON, Keys, put_windows, gemma};
use crate::model::Config;
use crate::source::ROPE_FACTORS;
use crate::source::config::{self, Settings, fill, refuse, rope_kind};
use forja::io::gguf::Value;
use forja::nn::Rope;
use forja::{Error, Result};
use serde_json::{Value as Json, json};

/// What the frequencies that do not rotate are divided by, as in llama.cpp.
const STILL: f32 = 1e30;

pub(super) const ARCH: Arch = Arch {
    name: "gemma4",
    hugging_face: &["gemma4_text"],
    outer: Some(("gemma4", "gemma4_text")),
    build,
    defaults: |config| {
        fill(config, json!({"hidden_size": 2304, "intermediate_size": 9216, "num_hidden_layers": 30, "num_attention_heads": 8,
            "num_key_value_heads": 4, "head_dim": 256, "max_position_embeddings": 131072, "rms_norm_eps": 1e-6,
            "vocab_size": 262144, "sliding_window": 512, "hidden_size_per_layer_input": 256,
            "rope_parameters": {"sliding_attention": {"rope_type": "default", "rope_theta": 1e4},
                "full_attention": {"rope_type": "proportional", "partial_rotary_factor": 0.25, "rope_theta": 1e6}}}));
        let layers = config["num_hidden_layers"].as_u64().unwrap_or(0);
        if config["layer_types"].is_null() {
            let kinds = (1..=layers).map(|i| if i % 6 != 0 { "sliding_attention" } else { "full_attention" });
            config["layer_types"] = kinds.collect::<Vec<_>>().into();
        }
        if let Some(Json::Array(kinds)) = config.get_mut("layer_types") && let Some(last) = kinds.last_mut() {
            *last = "full_attention".into();
        }
        if config["enable_moe_block"] == true {
            config["num_experts_per_tok"] = config["top_k_experts"].clone();
            config["norm_topk_prob"] = true.into();
        } else {
            config["num_experts"] = Json::Null;
            config["moe_intermediate_size"] = Json::Null;
        }
    },
    activations: gemma::ACTIVATIONS,
    local_rope: true,
    partial_rope: true,
    kv_heads_by_layer: true,
    rope_base: part_base,
    windows: |c, layers| {
        let each = config::window_in_groups(c, layers, 6, false)?;
        let windows = |k: &Json| k.as_array().into_iter().flatten().map(|k| k == "sliding_attention").collect();
        // The file always says which ones.
        Ok(each.map(|(window, _)| (window, Some(windows(&c["layer_types"])))))
    },
    extra,
    layer: &[
        &[
            ("router.proj", "ffn_gate_inp"),
            ("per_layer_input_gate", "inp_gate"),
            ("per_layer_projection", "proj"),
            ("post_per_layer_input_norm", "post_norm"),
            ("post_attention_layernorm", "post_attention_norm"),
            ("pre_feedforward_layernorm", "ffn_norm"),
            ("post_feedforward_layernorm", "post_ffw_norm"),
            ("post_feedforward_layernorm_1", "post_ffw_norm_1"),
            ("pre_feedforward_layernorm_2", "pre_ffw_norm_2"),
            ("post_feedforward_layernorm_2", "post_ffw_norm_2"),
        ],
        COMMON,
    ],
    alone: &[
        ("layer_scalar", "layer_output_scale.weight"),
        ("router.scale", "ffn_gate_inp.scale"),
        ("router.per_expert_scale", "ffn_down_exps.scale"),
        ("experts.gate_up_proj", "ffn_gate_up_exps.weight"),
        ("experts.down_proj", "ffn_down_exps.weight"),
    ],
    outside: &[
        ("model.embed_tokens", "token_embd"),
        ("model.embed_tokens_per_layer", "per_layer_token_embd"),
        ("model.per_layer_model_projection", "per_layer_model_proj"),
        ("model.per_layer_projection_norm", "per_layer_proj_norm"),
        ("model.norm", "output_norm"),
        ("lm_head", "output"),
    ],
    first: |remap| remap.exclude("^(model\\.)?(audio_tower|embed_vision|embed_audio|vision_embedder|audio_embedder)\\."),
    ..Arch::USUAL
};

/// The base of the layers without a window: the part of each head that rotates goes in the factors of [`parts`].
pub(super) fn part_base(s: &Settings) -> Result<Option<f64>> {
    match (rope_kind(s.rope), s.rope["factor"].as_f64().unwrap_or(1.0)) {
        (Some("proportional"), 1.0) => Ok(Some(s.theta())),
        (None | Some("default"), _) if s.rope["partial_rotary_factor"].as_f64().unwrap_or(1.0) == 1.0 => Ok(None),
        _ => refuse(&format!("rope {}", s.rope)),
    }
}

/// The positions of both kinds of layers, where those without a window have heads of `head` values.
pub(super) fn parts(s: &Settings, head: u32) -> Result<config::Pairs> {
    let local_part = s.local["partial_rotary_factor"].as_f64().unwrap_or(1.0);
    if !matches!(rope_kind(s.local), None | Some("default")) || local_part != 1.0 {
        return refuse(&format!("rope {}", s.local));
    }
    let mut out = vec![
        ("rope.dimension_count", Value::U32(head)),
        ("rope.freq_base_swa", Value::F32(s.local["rope_theta"].as_f64().unwrap_or(1e4) as f32)),
    ];
    if rope_kind(s.rope) == Some("proportional") {
        let pairs = head as usize / 2;
        let turning = (s.rope["partial_rotary_factor"].as_f64().unwrap_or(1.0) * f64::from(head)) as usize / 2;
        let factors = (0..pairs).map(|i| Value::F32(if i < turning { 1.0 } else { STILL }));
        out.push((ROPE_FACTORS, Value::Array(factors.collect())));
    }
    Ok(out)
}

fn build(k: &Keys) -> Result<Config> {
    let bad = |why: String| Err(Error::Format(format!("{}: {why}", k.arch.name)));
    let mut c = gemma::usual(k)?;
    let Some(Value::Array(_)) = k.get("attention.sliding_window_pattern") else {
        return bad("without attention.sliding_window_pattern is not supported".into());
    };
    put_windows(&mut c, k, Some(k.int("attention.sliding_window")?), 6);
    c.value_norm = true;
    c.score_scale = Some(1.0);

    // Those of each kind of layer.
    let of = |i: usize| match k.get("attention.head_count_kv") {
        Some(Value::Array(each)) => each.get(i).and_then(Value::as_u64).map(|n| n as usize),
        _ => Some(c.kv_heads),
    };
    let mut kinds = [None, None];
    for (i, window) in c.windows.iter().enumerate() {
        let here = of(i).filter(|&n| n > 0 && c.heads.is_multiple_of(n));
        let kind = &mut kinds[usize::from(window.is_some())];
        if here.is_none() || kind.is_some() && *kind != here {
            return bad("attention.head_count_kv is not the same in all the layers of a kind".into());
        }
        *kind = here;
    }
    let size = |key: &str, other: usize| k.num(key).map_or(other, |n| n as usize);
    let local = size("attention.key_length_swa", c.head_dim);
    c.local_heads = kinds[1].map(|kv_heads| (kv_heads, local));
    c.kv_heads = kinds[0].unwrap_or(c.kv_heads);
    c.local_rope = Some(Rope {
        dims: size("rope.dimension_count_swa", local),
        base: k.num("rope.freq_base_swa").unwrap_or(10000.0) as f32,
        factors: None,
        ..c.rope.clone()
    });

    c.layer_inputs = size("embedding_length_per_layer_input", 0);
    c.sharing = size("attention.shared_kv_layers", 0);
    if c.sharing >= c.layers || (c.caching()..c.layers).any(|i| c.source(i).is_none()) {
        return bad(format!("no layer has the keys and values that the last {} read", c.sharing));
    }
    Ok(c)
}

/// What the layers without a window have of `key`: files have it by this name, or by the number of each layer.
fn global(s: &Settings, name: &str, key: &str) -> Result<Option<u32>> {
    let Some(each) = s.config["per_layer_config"].as_object() else {
        return Ok(config::int(s.config, name));
    };
    let mut found = None;
    for (i, kind) in s.config["layer_types"].as_array().into_iter().flatten().enumerate() {
        let here = each.get(&i.to_string()).and_then(|layer| config::int(layer, key));
        let full = kind == "full_attention";
        if !full && here.is_some() || full && found.is_some_and(|found| found != here) {
            return refuse(&format!("per_layer_config {}", s.config["per_layer_config"]));
        }
        if full {
            found = Some(here);
        }
    }
    Ok(found.flatten())
}

fn extra(s: &Settings) -> Result<config::Pairs> {
    let c = s.config;
    if c["use_bidirectional_attention"] == "all" {
        return refuse("attention to the tokens after");
    }
    if c["attention_bias"] == true {
        return refuse("attention_bias");
    }
    let head = match global(s, "global_head_dim", "head_dim")? {
        Some(head) => head,
        None if c["per_layer_config"].is_object() => s.head,
        None => 512,
    };
    let named = c["per_layer_config"].is_object() || c["attention_k_eq_v"] == true;
    let kv = s.need("num_key_value_heads")?;
    let wide = global(s, "num_global_key_value_heads", "num_key_value_heads")?.filter(|_| named).unwrap_or(kv);
    let windows: Vec<bool> = c["layer_types"].as_array().into_iter().flatten().map(|k| k == "sliding_attention").collect();
    let sharing = config::int(c, "num_kv_shared_layers").unwrap_or(0);
    let inter = s.need("intermediate_size")?;

    let mut out = vec![
        ("attention.key_length", Value::U32(head)),
        ("attention.value_length", Value::U32(head)),
        ("attention.key_length_swa", Value::U32(s.head)),
        ("attention.value_length_swa", Value::U32(s.head)),
        ("rope.dimension_count_swa", Value::U32(s.head)),
        ("attention.shared_kv_layers", Value::U32(sharing)),
        ("embedding_length_per_layer_input", Value::U32(config::int(c, "hidden_size_per_layer_input").unwrap_or(0))),
        ("feed_forward_length", Value::U32(inter)),
    ];
    if wide != kv {
        out.push(("attention.head_count_kv", Value::Array(windows.iter().map(|&w| Value::U32(if w { kv } else { wide })).collect())));
    }
    if c["use_double_wide_mlp"] == true {
        let each = (0..s.layers).map(|i| Value::U32(if i + sharing < s.layers { inter } else { 2 * inter }));
        out.push(("feed_forward_length", Value::Array(each.collect())));
    }
    out.extend(parts(s, head)?);
    out.extend(gemma::cap(s, "final_logit_softcapping")?);
    Ok(out)
}
