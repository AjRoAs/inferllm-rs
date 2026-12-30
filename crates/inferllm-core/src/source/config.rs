//! `config.json` of Hugging Face in the keys of GGUF. What this crate would run in another way than
//! transformers is an error.

use super::{Metadata, ROPE_FACTORS, bad};
use crate::model::DYNAMIC_FACTOR;
use forja::Result;
use forja::io::gguf::Value;
use serde_json::{Value as Json, json};

/// The settings of the text of a model that also reads images.
pub(super) fn text_config(mut config: Json) -> Json {
    let outer = config["model_type"].as_str().unwrap_or_default().to_string();
    let inner = match outer.as_str() {
        "qwen3_5" => "qwen3_5_text",
        "gemma3" => "gemma3_text",
        "mistral3" => "mistral",
        _ => return config,
    };
    if !config["text_config"].is_object() {
        return config;
    }
    let mut text = config["text_config"].take();
    if text["model_type"].is_null() {
        text["model_type"] = inner.into();
    }
    for key in [
        "tie_word_embeddings",
        "quantization_config",
        "bos_token_id",
        "eos_token_id",
        "pad_token_id",
    ] {
        if !config[key].is_null() {
            text[key] = config[key].take();
        }
    }
    text[WITHIN] = outer.into();
    text
}

/// Where [`text_config`] leaves the type of the whole model.
const WITHIN: &str = "within_model_type";

/// What the classes of transformers take for a key that is not in the file, and that files leave
/// out: `config.json` of Gemma 3 4B has five of these.
fn defaults(kind: &str) -> Json {
    match kind {
        "mistral" => json!({"num_key_value_heads": 8, "max_position_embeddings": 131072,
            "rms_norm_eps": 1e-6, "sliding_window": 4096}),
        "ministral3" => json!({"num_key_value_heads": 8, "head_dim": 128,
            "max_position_embeddings": 262144, "rms_norm_eps": 1e-5,
            "rope_parameters": {"rope_type": "yarn", "rope_theta": 1e6, "factor": 16.0,
                "original_max_position_embeddings": 16384, "beta_fast": 32.0, "beta_slow": 1.0,
                "mscale_all_dim": 1.0, "mscale": 1.0, "llama_4_scaling_beta": 0.1}}),
        "gemma" => json!({"hidden_size": 3072, "intermediate_size": 24576, "num_hidden_layers": 28,
            "num_attention_heads": 16, "num_key_value_heads": 16, "head_dim": 256,
            "max_position_embeddings": 8192, "rms_norm_eps": 1e-6, "vocab_size": 256000}),
        "gemma2" => json!({"hidden_size": 2304, "intermediate_size": 9216, "num_hidden_layers": 26,
            "num_attention_heads": 8, "num_key_value_heads": 4, "head_dim": 256,
            "max_position_embeddings": 8192, "rms_norm_eps": 1e-6, "vocab_size": 256000,
            "query_pre_attn_scalar": 256, "sliding_window": 4096,
            "final_logit_softcapping": 30.0, "attn_logit_softcapping": 50.0}),
        "gemma3_text" => json!({"hidden_size": 2304, "intermediate_size": 9216,
            "num_hidden_layers": 26, "num_attention_heads": 8, "num_key_value_heads": 4,
            "head_dim": 256, "max_position_embeddings": 131072, "rms_norm_eps": 1e-6,
            "vocab_size": 262208, "query_pre_attn_scalar": 256, "sliding_window": 4096,
            "rope_theta": 1e6, "rope_local_base_freq": 1e4}),
        _ => json!({}),
    }
}

/// With what the file leaves out.
pub(super) fn complete(config: &Json) -> Json {
    let mut out = config.clone();
    if let (Json::Object(all), Json::Object(missing)) =
        (&mut out, defaults(config["model_type"].as_str().unwrap_or_default()))
    {
        for (key, value) in missing {
            all.entry(key).or_insert(value);
        }
    }
    out
}

fn refuse<T>(what: &str) -> Result<T> {
    Err(bad(format!("config.json: {what} is not supported")))
}

/// `config.json` in the keys of GGUF.
pub(super) fn model_metadata(config: &Json) -> Result<Metadata> {
    let config = &complete(config);
    let arch = match config["model_type"].as_str().unwrap_or_default() {
        arch @ ("llama" | "qwen2" | "qwen3" | "gemma" | "gemma2" | "mamba") => arch,
        "mistral" if config[WITHIN] == "mistral3" => "mistral3",
        "mistral" | "mixtral" => "llama",
        "qwen2_moe" => "qwen2moe",
        "qwen3_moe" => "qwen3moe",
        "ministral3" => "mistral3",
        "gemma3_text" => "gemma3",
        "qwen3_5_text" => "qwen35",
        "hunyuan_v1_dense" => "hunyuan-dense",
        other => return refuse(&format!("model type {other:?}")),
    };
    if arch == "mamba" {
        let int = |key: &str| config[key].as_u64().and_then(|v| u32::try_from(v).ok());
        let need = |key: &str| int(key).ok_or_else(|| bad(format!("config.json: no {key}")));
        let embd = need("hidden_size")?;
        let layers = need("num_hidden_layers")?;
        let expand = int("expand").unwrap_or(2);
        let inner = int("intermediate_size").unwrap_or(embd * expand);
        let state = int("state_size").unwrap_or(16);
        let conv = int("conv_kernel").unwrap_or(4);
        let dt_rank = int("time_step_rank").unwrap_or_else(|| embd.div_ceil(16));
        let context = int("max_position_embeddings").unwrap_or(4096);
        let eps = config["layer_norm_epsilon"].as_f64().unwrap_or(1e-5);
        let mut out = Metadata::new();
        out.insert("general.architecture".into(), Value::String("mamba".into()));
        let mut put = |key: &str, v: Value| out.insert(format!("mamba.{key}"), v);
        for (key, v) in [
            ("block_count", layers),
            ("embedding_length", embd),
            ("context_length", context),
            ("ssm.inner_size", inner),
            ("ssm.state_size", state),
            ("ssm.conv_kernel", conv),
            ("ssm.time_step_rank", dt_rank),
        ] {
            put(key, Value::U32(v));
        }
        put("attention.layer_norm_rms_epsilon", Value::F32(eps as f32));
        return Ok(out);
    }
    // Better no text than a wrong one.
    let gemma = arch.starts_with("gemma");
    for key in ["hidden_act", "hidden_activation"] {
        // Gemma 2 and 3 do not read it.
        let ignored = gemma && arch != "gemma" && key == "hidden_act";
        let known = match config[key].as_str() {
            None => true,
            // Gemma 1 says `gelu` and means the approximation too.
            Some("gelu") => arch == "gemma",
            Some("gelu_pytorch_tanh") => gemma,
            Some("silu") => !gemma,
            Some(_) => false,
        };
        let known = known || ignored;
        if !known {
            return refuse(&format!("activation {}", config[key]));
        }
    }
    if config["use_bidirectional_attention"] == true || config["is_causal"] == false {
        return refuse("attention to the tokens after");
    }
    let int = |key: &str| config[key].as_u64().and_then(|v| u32::try_from(v).ok());
    let need = |key: &str| int(key).ok_or_else(|| bad(format!("config.json: no {key}")));
    let (embd, heads, layers) =
        (need("hidden_size")?, need("num_attention_heads")?, need("num_hidden_layers")?);
    if heads == 0 || int("num_key_value_heads") == Some(0) {
        return refuse("a model without attention heads");
    }
    let head = int("head_dim").unwrap_or(if arch == "qwen3" { 128 } else { embd / heads });

    // transformers 5 puts the base and the scaling together, and those of each kind of layer apart.
    let rope = [&config["rope_parameters"], &config["rope_scaling"]];
    let rope = rope.into_iter().find(|r| r.is_object()).unwrap_or(&Json::Null);
    let nested = rope["full_attention"].is_object() || rope["sliding_attention"].is_object();
    if nested && arch != "gemma3" {
        return refuse("positions that depend on the kind of layer");
    }
    let (rope, local) = match nested {
        true => (&rope["full_attention"], &rope["sliding_attention"]),
        false => (rope, &Json::Null),
    };
    let of = |key: &str| rope[key].as_f64().or(config[key].as_f64());
    let part = of("partial_rotary_factor").unwrap_or(1.0);
    if part != 1.0 && arch != "qwen35" {
        return refuse("partial_rotary_factor");
    }
    let rotated = (head as f64 * part) as u32;
    let context = int("max_position_embeddings").unwrap_or(4096);

    let mut out = Metadata::new();
    out.insert("general.architecture".into(), Value::String(arch.into()));
    let mut put = |key: &str, v: Value| out.insert(format!("{arch}.{key}"), v);
    let inter = int("moe_intermediate_size").or_else(|| int("intermediate_size"));
    let inter = inter.ok_or_else(|| bad("config.json: no intermediate_size"))?;
    for (key, v) in [
        ("block_count", layers),
        ("embedding_length", embd),
        ("feed_forward_length", inter),
        ("attention.head_count", heads),
        ("attention.head_count_kv", int("num_key_value_heads").unwrap_or(heads)),
        ("attention.key_length", head),
        ("attention.value_length", head),
        ("rope.dimension_count", rotated),
        ("context_length", context),
    ] {
        put(key, Value::U32(v));
    }
    if let Some(experts) = int("num_local_experts").or_else(|| int("num_experts"))
        && experts > 0
    {
        put("expert_count", Value::U32(experts));
        put("expert_used_count", Value::U32(int("num_experts_per_tok").unwrap_or(2)));
        // Mixtral always does, and those of Qwen only if they say so.
        let norm = config["norm_topk_prob"].as_bool().unwrap_or(arch == "llama");
        let mixed = config["mlp_only_layers"].as_array().is_some_and(|l| !l.is_empty());
        if mixed || int("decoder_sparse_step").is_some_and(|n| n != 1) {
            return refuse("a model with experts in only some of its layers");
        }
        put("expert_weights_norm", Value::Bool(norm));
    }
    let eps = config["rms_norm_eps"].as_f64().unwrap_or(1e-6);
    put("attention.layer_norm_rms_epsilon", Value::F32(eps as f32));

    if arch == "qwen35" {
        for (key, v) in linear_attention(config, need)? {
            put(key, v);
        }
        if let Some(kinds) = config["layer_types"].as_array() {
            let linear = kinds.iter().map(|kind| Value::Bool(kind == "linear_attention"));
            put("attention.recurrent_layers", Value::Array(linear.collect()));
        }
        let sections = rope["mrope_section"].as_array();
        let sections = sections.map(|s| s.iter().filter_map(Json::as_i64).collect());
        let sections: Vec<i64> = sections.unwrap_or(vec![11, 11, 10]);
        let sections = sections.into_iter().chain([0]).map(|n| Value::I32(n as i32));
        put("rope.dimension_sections", Value::Array(sections.collect()));
    }
    if matches!(arch, "gemma2" | "gemma3") {
        // GGUF has no place for it: `Config` and llama.cpp take this one.
        let wide = matches!((arch, layers), ("gemma2", 46) | ("gemma3", 62));
        let scalar = if wide { embd / heads } else { head };
        if config["query_pre_attn_scalar"].as_f64() != Some(scalar.into()) {
            let scalar = &config["query_pre_attn_scalar"];
            return refuse(&format!("query_pre_attn_scalar {scalar}"));
        }
        for key in ["attn_logit_softcapping", "final_logit_softcapping"] {
            match config[key].as_f64() {
                Some(cap) if cap > 0.0 && (arch == "gemma2" || key.starts_with("final")) => {
                    put(key, Value::F32(cap as f32));
                }
                None if arch == "gemma3" => {}
                _ => return refuse(&format!("{key} {}", config[key])),
            }
        }
    }
    if let Some((window, each)) = windows(config, arch, layers as usize)? {
        put("attention.sliding_window", Value::U32(window));
        if let Some(each) = each {
            let each = each.into_iter().map(Value::Bool).collect();
            put("attention.sliding_window_pattern", Value::Array(each));
        }
    }
    if arch == "gemma3" {
        if !matches!(rope_kind(local), None | Some("default")) {
            return refuse("scaling of the positions of the layers with a window");
        }
        let base = local["rope_theta"].as_f64().or(config["rope_local_base_freq"].as_f64());
        put("rope.freq_base_swa", Value::F32(base.unwrap_or(1e4) as f32));
    }

    let mut theta = of("rope_theta").unwrap_or(10000.0);
    let mut kind = rope_kind(rope);
    if let (Some("dynamic"), "hunyuan-dense", Some(alpha)) = (kind, arch, rope["alpha"].as_f64()) {
        // Not dynamic: a base for the longest context, whatever the length of the text is.
        if rope["factor"].as_f64().is_some_and(|f| f != 1.0) || head <= 2 {
            return refuse("rope scaling with alpha and a factor");
        }
        theta *= alpha.powf(head as f64 / (head as f64 - 2.0));
        kind = None;
    }
    put("rope.freq_base", Value::F32(theta as f32));
    let factor = || {
        let factor = rope["factor"].as_f64().filter(|&f| f >= 1.0);
        factor.ok_or_else(|| bad("config.json: rope scaling without a factor of 1 or more"))
    };
    if rope["llama_4_scaling_beta"].as_f64().is_some_and(|b| b != 0.0)
        && (arch, kind) != ("mistral3", Some("yarn"))
    {
        return refuse("llama_4_scaling_beta without YaRN");
    }
    match kind {
        None | Some("default") => {}
        Some("linear") => {
            put("rope.scaling.type", Value::String("linear".into()));
            put("rope.scaling.factor", Value::F32(factor()? as f32));
        }
        Some("dynamic") => {
            only_known(rope, &["original_max_position_embeddings"])?;
            put(DYNAMIC_FACTOR, Value::F32(factor()? as f32));
        }
        Some("yarn") => {
            for (key, v) in yarn(rope, factor()?, context)? {
                put(key, v);
            }
        }
        Some("llama3") => {
            let factors = llama3_factors(rope, theta as f32, head as usize)?;
            let factors = factors.into_iter().map(Value::F32).collect();
            out.insert(ROPE_FACTORS.into(), Value::Array(factors));
        }
        Some(other) => return refuse(&format!("rope scaling {other:?}")),
    }
    Ok(out)
}

/// Those of Qwen3.5.
fn linear_attention(
    config: &Json,
    need: impl Fn(&str) -> Result<u32>,
) -> Result<Vec<(&'static str, Value)>> {
    if config["attn_output_gate"] == false {
        return refuse("attention without a gate");
    }
    let heads = need("linear_num_value_heads")?;
    let every = config["full_attention_interval"].as_u64().unwrap_or(4) as u32;
    let all = [
        ("ssm.conv_kernel", need("linear_conv_kernel_dim")?),
        ("ssm.state_size", need("linear_key_head_dim")?),
        ("ssm.group_count", need("linear_num_key_heads")?),
        ("ssm.time_step_rank", heads),
        ("ssm.inner_size", need("linear_value_head_dim")?.saturating_mul(heads)),
        ("full_attention_interval", every),
    ];
    Ok(all.map(|(key, v)| (key, Value::U32(v))).into())
}

/// How many tokens a layer with a window sees, and which layers have it if they are not those that
/// the architecture takes by default.
fn windows(config: &Json, arch: &str, layers: usize) -> Result<Option<(u32, Option<Vec<bool>>)>> {
    let kinds = config["layer_types"].as_array();
    let is = |kind: &str| kinds.is_some_and(|k| k.iter().any(|x| x == kind));
    let other = |known: &[&str]| {
        let known = |k: &Json| k.as_str().is_some_and(|k| known.contains(&k));
        kinds.is_some_and(|k| !k.iter().all(known))
    };
    let window = || match config["sliding_window"].as_u64() {
        Some(w @ 1..=0xffff_ffff) => Ok(w as u32),
        _ => refuse(&format!("a window of {}", config["sliding_window"])),
    };
    let every = match arch {
        "gemma2" => 2,
        "gemma3" => 6,
        "llama" | "mistral3" if config["model_type"] != "llama" => {
            // Mistral has it in every layer or in none, whatever the kinds say.
            if other(&["full_attention", "sliding_attention"])
                || (is("full_attention") && is("sliding_attention"))
            {
                return refuse("attention with a window in some layers");
            }
            let none = config["sliding_window"].is_null();
            return if none { Ok(None) } else { Ok(Some((window()?, None))) };
        }
        _ => {
            let linear = if arch == "qwen35" { "linear_attention" } else { "full_attention" };
            if config["use_sliding_window"] == true || other(&["full_attention", linear]) {
                return refuse("attention with a window");
            }
            return Ok(None);
        }
    };
    if other(&["full_attention", "sliding_attention"]) || kinds.is_some_and(|k| k.len() != layers) {
        return refuse(&format!("layer_types {}", config["layer_types"]));
    }
    let usual = |every: usize| (1..=layers).map(|i| i % every != 0).collect::<Vec<_>>();
    let each: Vec<bool> = match (kinds, config["sliding_window_pattern"].as_u64()) {
        (Some(kinds), _) => kinds.iter().map(|k| k == "sliding_attention").collect(),
        (None, Some(0)) => return refuse("sliding_window_pattern 0"),
        (None, Some(n)) if arch == "gemma3" => usual(n as usize),
        _ => usual(every),
    };
    if arch == "gemma3" && !each.contains(&true) {
        return Ok(None);
    }
    Ok(Some((window()?, (each != usual(every)).then_some(each))))
}

fn rope_kind(rope: &Json) -> Option<&str> {
    rope["rope_type"].as_str().or(rope["type"].as_str())
}

/// Fails if there is something else in the settings of the positions.
fn only_known(rope: &Json, known: &[&str]) -> Result<()> {
    const ALWAYS: [&str; 7] = [
        "rope_type",
        "type",
        "rope_theta",
        "factor",
        "partial_rotary_factor",
        // Repeated by some files.
        "max_position_embeddings",
        // YaRN's own, which only says how the model was trained.
        "finetuned",
    ];
    for (key, value) in rope.as_object().into_iter().flatten() {
        if !value.is_null() && !ALWAYS.contains(&key.as_str()) && !known.contains(&key.as_str()) {
            return refuse(&format!("{key} {value} in the rope scaling"));
        }
    }
    Ok(())
}

/// YaRN in the keys of GGUF.
fn yarn(rope: &Json, factor: f64, context: u32) -> Result<Vec<(&'static str, Value)>> {
    only_known(
        rope,
        &[
            "original_max_position_embeddings",
            "beta_fast",
            "beta_slow",
            "mscale",
            "mscale_all_dim",
            "attention_factor",
            "truncate",
            "llama_4_scaling_beta",
        ],
    )?;
    if rope["truncate"] == false {
        return refuse("YaRN with truncate = false");
    }
    // 0 is as if it were not there.
    let some = |key: &str| rope[key].as_f64().filter(|&v| v != 0.0);
    let trained = some("original_max_position_embeddings").unwrap_or(context.into());
    let mut out = vec![
        ("rope.scaling.type", Value::String("yarn".into())),
        ("rope.scaling.factor", Value::F32(factor as f32)),
        ("rope.scaling.original_context_length", Value::U32(trained as u32)),
    ];
    for (key, ours) in [
        ("beta_fast", "rope.scaling.yarn_beta_fast"),
        ("beta_slow", "rope.scaling.yarn_beta_slow"),
        ("llama_4_scaling_beta", "attention.temperature_scale"),
    ] {
        out.extend(some(key).map(|v| (ours, Value::F32(v as f32))));
    }
    // `cos` and `sin` are multiplied by `grown(1) / grown(weight)` in llama.cpp, which does not read
    // another factor from the file: any other becomes the weight that gives it.
    let grown = |weight: f64| 1.0 + 0.1 * weight * factor.ln();
    let weight = match (some("attention_factor"), some("mscale"), some("mscale_all_dim")) {
        (None, Some(1.0), Some(all)) => all,
        (None, None, _) | (None, _, None) => 0.0,
        (given, scale, all) => {
            let wanted = given.unwrap_or_else(|| grown(scale.unwrap_or(0.0)) / grown(all.unwrap_or(0.0)));
            if wanted <= 0.0 || (factor == 1.0 && wanted != 1.0) {
                return refuse(&format!("attention_factor {wanted}"));
            }
            if factor == 1.0 { 0.0 } else { (grown(1.0) / wanted - 1.0) / (0.1 * factor.ln()) }
        }
    };
    if weight != 0.0 {
        out.push(("rope.scaling.yarn_log_multiplier", Value::F32(weight as f32)));
    }
    Ok(out)
}

/// The divisors of LLaMA 3.1: none for fast frequencies, `factor` for slow ones and something in
/// between for the others. In `f32`, as transformers and llama.cpp's converter calculate them.
fn llama3_factors(rope: &Json, theta: f32, head: usize) -> Result<Vec<f32>> {
    let get = |key: &str| {
        let v = rope[key].as_f64().map(|v| v as f32);
        v.ok_or_else(|| bad(format!("config.json: rope scaling without {key}")))
    };
    let (factor, low, high) = (
        get("factor")?,
        get("low_freq_factor")?,
        get("high_freq_factor")?,
    );
    let trained = get("original_max_position_embeddings")?;
    let one = |i: usize| {
        let frequency = 1.0 / theta.powf((2 * i) as f32 / head as f32);
        let length = 2.0 * std::f32::consts::PI / frequency;
        if length < trained / high {
            1.0
        } else if length > trained / low {
            factor
        } else {
            let part = (trained / length - low) / (high - low);
            1.0 / ((1.0 - part) / factor + part)
        }
    };
    Ok((0..head / 2).map(one).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Config;

    pub fn small_config(kind: &str) -> Json {
        json!({"model_type": kind, "hidden_size": 16, "num_attention_heads": 2,
            "num_key_value_heads": 1, "num_hidden_layers": 1, "intermediate_size": 32,
            "max_position_embeddings": 64, "rms_norm_eps": 1e-5, "vocab_size": 12,
            "rope_theta": 500000.0, "hidden_act": "silu"})
    }

    fn read(config: &Json) -> Result<Config> {
        Config::from_metadata(&model_metadata(&text_config(config.clone()))?)
    }

    /// The values that differ from 1 and 32 in `rope_freqs.weight` of Llama-3.2-1B-Instruct-BF16.gguf.
    #[test]
    fn llama3_divisors_are_those_of_the_converter() {
        let rope = json!({"factor": 32.0, "high_freq_factor": 4.0, "low_freq_factor": 1.0,
            "original_max_position_embeddings": 8192, "rope_type": "llama3"});
        let f = llama3_factors(&rope, 500000.0, 64).unwrap();
        assert!(
            f.len() == 32 && f[..15] == [1.0; 15] && f[18..] == [32.0; 14],
            "{f:?}"
        );
        for (a, b) in f[15..18].iter().zip([1.6513293, 3.2922628, 9.666731]) {
            assert!((a / b - 1.0f32).abs() < 3e-7, "{a} {b}");
        }
    }

    #[test]
    fn what_a_configuration_asks_for_is_not_ignored() {
        let mut config = small_config("llama");
        config["rope_scaling"] = json!({"type": "linear", "factor": 4.0});
        let c = read(&config).unwrap();
        assert_eq!((c.rope.base, c.rope.scale, c.eps), (500000.0, 0.25, 1e-5));
        assert_eq!((c.layers, c.embd, c.heads, c.kv_heads), (1, 16, 2, 1));
        assert_eq!((c.head_dim, c.context), (8, 64));
        // As transformers 5 writes it.
        config["rope_theta"] = Json::Null;
        config["rope_scaling"] = Json::Null;
        config["rope_parameters"] = json!({"rope_type": "default", "rope_theta": 20000.0});
        let c = read(&config).unwrap();
        assert_eq!((c.rope.base, c.rope.scale), (20000.0, 1.0));
        for (key, value) in [
            ("model_type", json!("bert")),
            ("hidden_act", json!("gelu")),
            ("use_sliding_window", json!(true)),
            ("use_bidirectional_attention", json!(true)),
            ("layer_types", json!(["full_attention", "sliding_attention"])),
            ("rope_scaling", json!({"rope_type": "yarn"})),
            ("rope_scaling", json!({"rope_type": "longrope", "factor": 4.0})),
            ("rope_scaling", json!({"rope_type": "yarn", "factor": 4.0, "truncate": false})),
            ("rope_scaling", json!({"rope_type": "yarn", "factor": 4.0, "new": 1})),
            ("rope_scaling", json!({"rope_type": "dynamic", "factor": 4.0, "beta_fast": 1})),
            ("rope_scaling", json!({"rope_type": "yarn", "factor": 4.0, "llama_4_scaling_beta": 0.1})),
            ("rope_parameters", json!({"full_attention": {"rope_type": "default"}})),
            (
                "rope_parameters",
                json!({"rope_type": "default", "partial_rotary_factor": 0.5}),
            ),
            ("num_hidden_layers", Json::Null),
        ] {
            let mut config = small_config("llama");
            config[key] = value.clone();
            assert!(read(&config).is_err(), "{key} {value}");
        }
    }

    #[test]
    fn mistral_has_a_window_in_every_layer_or_in_none() {
        let mut config = small_config("mistral");
        config["num_hidden_layers"] = json!(3);
        // The class has one if the file does not say.
        assert_eq!(read(&config).unwrap().windows, [Some(4096); 3]);
        config["sliding_window"] = json!(7);
        let c = read(&config).unwrap();
        assert_eq!((c.arch.as_str(), c.windows), ("llama", vec![Some(7); 3]));
        config["sliding_window"] = Json::Null;
        assert_eq!(read(&config).unwrap().windows, [None; 3]);
        config["layer_types"] = json!(["full_attention", "sliding_attention", "full_attention"]);
        assert!(read(&config).is_err());
    }

    /// As in Ministral 3 and Mistral Small 3.1.
    #[test]
    fn the_text_inside_mistral3() {
        let rope = json!({"beta_fast": 16.0, "beta_slow": 2.0, "factor": 16.0,
            "llama_4_scaling_beta": 0.1, "mscale": 1.0, "mscale_all_dim": 1.0, "type": "yarn",
            "original_max_position_embeddings": 16, "rope_theta": 1000000.0, "rope_type": "yarn"});
        let mut text = small_config("ministral3");
        text["rope_theta"] = Json::Null;
        text["rope_parameters"] = rope;
        let c = read(&json!({"model_type": "mistral3", "text_config": text})).unwrap();
        assert_eq!((c.arch.as_str(), c.query_growth), ("mistral3", Some((0.1, 16))));
        assert_eq!((c.rope.base, c.rope.scale, c.rope.interleaved), (1e6, 1.0 / 16.0, true));
        let yarn = c.rope.yarn.unwrap();
        assert_eq!((yarn.trained, yarn.beta_fast, yarn.beta_slow), (16, 16.0, 2.0));
        assert_eq!((yarn.magnitude, c.windows), (1.0, vec![None]));

        let mut text = small_config("mistral");
        text["sliding_window"] = Json::Null;
        let c = read(&json!({"model_type": "mistral3", "text_config": text})).unwrap();
        assert_eq!((c.arch.as_str(), c.rope.yarn, c.query_growth), ("mistral3", None, None));
    }

    /// `_compute_yarn_parameters` of transformers: `attention_factor`, or `mscale` over
    /// `mscale_all_dim` if both are there, or 1 + 0.1 ln(factor).
    #[test]
    fn yarn_multiplies_as_transformers() {
        let grown = |weight: f32| 1.0 + 0.1 * weight * 8.0f32.ln();
        for (settings, want) in [
            (json!({}), grown(1.0)),
            (json!({"mscale": 0.7}), grown(1.0)),
            (json!({"mscale_all_dim": 0.7}), grown(1.0)),
            (json!({"mscale": 1.0, "mscale_all_dim": 0.5}), grown(1.0) / grown(0.5)),
            (json!({"mscale": 0.7, "mscale_all_dim": 1.5}), grown(0.7) / grown(1.5)),
            (json!({"attention_factor": 1.0}), 1.0),
            (json!({"attention_factor": 1.9, "mscale": 1.0, "mscale_all_dim": 1.0}), 1.9),
            (json!({"attention_factor": 0.4}), 0.4),
        ] {
            let mut config = small_config("llama");
            config["rope_scaling"] = settings.clone();
            config["rope_scaling"]["rope_type"] = "yarn".into();
            config["rope_scaling"]["factor"] = 8.0.into();
            let yarn = read(&config).unwrap().rope.yarn.unwrap();
            assert!((yarn.magnitude / want - 1.0).abs() < 1e-6, "{settings}: {yarn:?}, {want}");
            // Those that the file does not give.
            assert_eq!((yarn.trained, yarn.beta_fast, yarn.beta_slow), (64, 32.0, 1.0));
        }
    }

    #[test]
    fn gemma_as_its_files_say() {
        // Only what `config.json` of Gemma 3 4B has.
        let config = json!({"model_type": "gemma3", "text_config": {"hidden_size": 2560,
            "intermediate_size": 10240, "model_type": "gemma3_text", "num_hidden_layers": 34,
            "rope_scaling": {"factor": 8.0, "rope_type": "linear"}, "sliding_window": 1024}});
        let c = read(&config).unwrap();
        assert_eq!((c.heads, c.kv_heads, c.head_dim, c.context), (8, 4, 256, 131072));
        assert_eq!((c.rope.base, c.rope.scale), (1e6, 0.125));
        let local = c.local_rope.unwrap();
        assert_eq!((local.base, local.scale), (1e4, 1.0));
        assert_eq!(c.windows.iter().filter(|w| w.is_none()).count(), 5);
        assert_eq!((c.windows[4], c.windows[5], c.windows[33]), (Some(1024), None, Some(1024)));
        assert!(c.gelu && c.logit_cap.is_none() && c.score_cap.is_none());

        // As transformers 5 writes it, with windows where they are not usual.
        let kinds = ["full_attention", "sliding_attention", "sliding_attention"];
        let mut config = json!({"model_type": "gemma3_text", "num_hidden_layers": 3,
            "layer_types": kinds, "rope_parameters": {
                "full_attention": {"rope_type": "default", "rope_theta": 5e5},
                "sliding_attention": {"rope_type": "default", "rope_theta": 2e4}}});
        let c = read(&config).unwrap();
        assert_eq!(c.windows, [None, Some(4096), Some(4096)]);
        assert_eq!((c.rope.base, c.local_rope.unwrap().base), (5e5, 2e4));
        config["layer_types"] = vec!["full_attention"; 3].into();
        assert_eq!(read(&config).unwrap().windows, [None; 3]);

        let mut config = json!({"model_type": "gemma2", "num_hidden_layers": 4,
            "sliding_window": 9, "final_logit_softcapping": 20.0, "hidden_act": "relu"});
        let c = read(&config).unwrap();
        assert_eq!((c.score_cap, c.logit_cap), (Some(50.0), Some(20.0)));
        assert_eq!(c.windows, [Some(9), None, Some(9), None]);
        config["layer_types"] = vec!["full_attention"; 4].into();
        assert_eq!(read(&config).unwrap().windows, [None; 4]);

        let gemma = json!({"model_type": "gemma", "hidden_act": "gelu", "hidden_activation": null});
        assert!(read(&gemma).unwrap().windows.iter().all(Option::is_none));
        for (kind, key, value) in [
            ("gemma2", "attn_logit_softcapping", Json::Null),
            ("gemma3_text", "attn_logit_softcapping", json!(50.0)),
            ("gemma3_text", "query_pre_attn_scalar", json!(168)),
            ("gemma3_text", "hidden_activation", json!("gelu")),
            ("gemma3_text", "use_bidirectional_attention", json!(true)),
            ("gemma3_text", "sliding_window", Json::Null),
            ("gemma3_text", "layer_types", json!(["full_attention"])),
            ("gemma2", "hidden_activation", json!("silu")),
            ("gemma", "hidden_act", json!("relu")),
        ] {
            let mut config = json!({"model_type": kind});
            config[key] = value.clone();
            assert!(read(&config).is_err(), "{kind} {key} {value}");
        }
        // Both 27B models divide by the size of a head as if they filled the embedding.
        let wide = json!({"model_type": "gemma3_text", "num_hidden_layers": 62, "hidden_size": 5376,
            "num_attention_heads": 32, "head_dim": 128, "query_pre_attn_scalar": 168});
        assert_eq!(read(&wide).unwrap().score_scale, Some(1.0 / 168f32.sqrt()));
    }
}
