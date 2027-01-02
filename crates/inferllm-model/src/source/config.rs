//! `config.json` of Hugging Face in the keys of GGUF. What this crate would run in another way than
//! transformers is an error.

use super::{Metadata, ROPE_FACTORS};
use crate::arch::{self, Arch};
use crate::model::DYNAMIC_FACTOR;
use forja::io::Weights;
use forja::io::gguf::Value;
use forja::{Result, Tensor};
use inferllm_base::{bad, read_json};
use serde_json::Value as Json;
use std::path::Path;

/// The settings of the text of a model that also reads images.
pub(super) fn text_config(mut config: Json) -> Json {
    let outer = config["model_type"].as_str().unwrap_or_default().to_string();
    let Some((_, inner)) = arch::outer(&outer) else {
        return config;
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

/// The architecture of a configuration.
fn arch_of(config: &Json) -> Option<&'static Arch> {
    if config["model_type"] == "gemma3_text" && config["use_bidirectional_attention"] == true {
        // GGUF has another name for it.
        return arch::named("gemma-embedding");
    }
    let kind = config["model_type"].as_str().unwrap_or_default();
    // The code of Jina comes with its models, which take the names of others or none.
    let roberta = || kind == "xlm-roberta" || kind.is_empty() && config["architectures"][0].as_str().is_some_and(|a| a.starts_with("XLMRoberta"));
    match config["position_embedding_type"].as_str() {
        Some("alibi") if kind == "bert" => return arch::named("jina-bert-v2"),
        Some("rotary") if roberta() => return arch::named("jina-bert-v3"),
        _ => {}
    }
    if kind == "nomic_bert" && int(config, "moe_every_n_layers").is_some_and(|n| n > 0) {
        return arch::named("nomic-bert-moe");
    }
    if kind == "llada" && int(config, "num_experts").is_some_and(|n| n > 0) {
        return arch::named("llada-moe");
    }
    if kind == "t5" && arch::reads_only(config) {
        return arch::named("t5encoder");
    }
    arch::of_hugging_face(kind, config[WITHIN].as_str())
}

/// Adds the keys that are not in the file. Files leave out what the classes of transformers take without them:
/// `config.json` of Gemma 3 4B has five.
pub(crate) fn fill(config: &mut Json, missing: Json) {
    if let (Json::Object(all), Json::Object(missing)) = (config, missing) {
        for (key, value) in missing {
            all.entry(key).or_insert(value);
        }
    }
}

/// With what the file leaves out.
pub(super) fn complete(config: &Json) -> Json {
    let mut out = config.clone();
    if let Some(arch) = arch_of(config) {
        (arch.defaults)(&mut out);
    }
    out
}

pub(crate) fn refuse<T>(what: &str) -> Result<T> {
    Err(bad(format!("config.json: {what} is not supported")))
}

/// A number that `config.json` may have.
pub(crate) fn int(config: &Json, key: &str) -> Option<u32> {
    config[key].as_u64().and_then(|v| u32::try_from(v).ok())
}

pub(crate) fn need(config: &Json, key: &str) -> Result<u32> {
    int(config, key).ok_or_else(|| bad(format!("config.json: no {key}")))
}

/// `config.json` and what was read of it already, for what an architecture has of its own.
pub(crate) struct Settings<'a> {
    pub config: &'a Json,
    /// The positions, and those of the layers with a window if they are apart.
    pub rope: &'a Json,
    pub local: &'a Json,
    pub layers: u32,
    pub embd: u32,
    pub heads: u32,
    /// The size of a head.
    pub head: u32,
}

impl Settings<'_> {
    pub fn need(&self, key: &str) -> Result<u32> {
        need(self.config, key)
    }
    fn rope(&self, key: &str) -> Option<f64> {
        self.rope[key].as_f64().or(self.config[key].as_f64())
    }
    /// The base of the positions.
    pub fn theta(&self) -> f64 {
        self.rope("rope_theta").unwrap_or(10000.0)
    }
}

/// `config.json` in the keys of GGUF.
pub(super) fn model_metadata(config: &Json) -> Result<Metadata> {
    let Some(arch) = arch_of(config) else {
        return refuse(&format!("model type {:?}", config["model_type"].as_str().unwrap_or_default()));
    };
    let config = complete(config);
    let out = (arch.translate)(arch, &config)?;
    if let Some(plan) = arch.plan {
        plan.check_kinds(&config, &out)?;
    }
    Ok(out)
}

/// That of the architectures with attention.
pub(crate) fn usual(arch: &Arch, config: &Json) -> Result<Metadata> {
    // Better no text than a wrong one.
    for (key, known) in arch.activations {
        if config[key].as_str().is_some_and(|a| !known.contains(&a)) {
            return refuse(&format!("activation {}", config[key]));
        }
    }
    if !arch.both_ways && (config["use_bidirectional_attention"] == true || config["is_causal"] == false) {
        return refuse("attention to the tokens after");
    }
    let int = |key: &str| int(config, key);
    let need = |key: &str| need(config, key);
    let (embd, heads, layers) =
        (need("hidden_size")?, need("num_attention_heads")?, need("num_hidden_layers")?);
    if heads == 0 || int("num_key_value_heads") == Some(0) {
        return refuse("a model without attention heads");
    }
    let head = int("head_dim").unwrap_or(embd / heads);

    // transformers 5 puts the base and the scaling together, and those of each kind of layer apart.
    let rope = [&config["rope_parameters"], &config["rope_scaling"]];
    let rope = rope.into_iter().find(|r| r.is_object()).unwrap_or(&Json::Null);
    let nested = rope["full_attention"].is_object() || rope["sliding_attention"].is_object();
    if nested && !arch.local_rope {
        return refuse("positions that depend on the kind of layer");
    }
    let (rope, local) = match nested {
        true => (&rope["full_attention"], &rope["sliding_attention"]),
        false => (rope, &Json::Null),
    };
    let settings = Settings { config, rope, local, layers, embd, heads, head };
    let part = settings.rope("partial_rotary_factor").unwrap_or(1.0);
    if part != 1.0 && !arch.partial_rope {
        return refuse("partial_rotary_factor");
    }
    let rotated = (head as f64 * part) as u32;
    let context = int("max_position_embeddings").unwrap_or(4096);

    let mut out = Metadata::new();
    out.insert("general.architecture".into(), Value::String(arch.name.into()));
    let mut put = |key: &str, v: Value| {
        // Few are not of the architecture.
        out.insert(if key == ROPE_FACTORS || key.starts_with("tokenizer.") || key.starts_with("diffusion.") { key.into() } else { format!("{}.{key}", arch.name) }, v);
    };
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
        // llama.cpp needs it in many, and ignores it in the others.
        put("expert_feed_forward_length", Value::U32(inter));
        let norm = config["norm_topk_prob"] == true;
        let mixed = config["mlp_only_layers"].as_array().is_some_and(|l| !l.is_empty());
        if mixed || int("decoder_sparse_step").is_some_and(|n| n != 1) {
            return refuse("a model with experts in only some of its layers");
        }
        put("expert_weights_norm", Value::Bool(norm));
    }
    let (theirs, ours) = arch.norm_eps;
    if arch.plan.is_some() && !config[theirs].is_number() {
        return refuse(&format!("{} without {theirs}", arch.name));
    }
    let eps = config[theirs].as_f64().unwrap_or(1e-6);
    put(ours, Value::F32(eps as f32));

    if arch.both_ways {
        put("attention.causal", Value::Bool(false));
    }
    if classifies(config) {
        let labels = config["id2label"].as_object().map(|all| all.iter().map(|(i, v)| (i.parse().unwrap_or(0u32), v)).collect());
        let mut labels: Vec<(u32, &Json)> = labels.unwrap_or_default();
        labels.sort_by_key(|(i, _)| *i);
        let labels: Vec<Value> = labels.into_iter().map(|(_, v)| Value::String(v.as_str().map_or_else(|| v.to_string(), str::to_string))).collect();
        if config["problem_type"] == "regression" && labels.len() > 1 {
            return refuse("a classifier that gives several numbers and not classes");
        }
        put("classifier.output_labels", Value::Array(labels));
        if config["problem_type"] == "multi_label_classification" {
            put("classifier.multi_label", Value::Bool(true));
        }
    }
    for (key, v) in (arch.extra)(&settings)? {
        put(key, v);
    }
    for &(ours, theirs) in arch.plan.iter().flat_map(|p| &p.keys).filter(|(key, _)| *key != ours) {
        // Without it there is no key, and the file of the architecture says what then.
        if let Some(v) = value(&config[theirs]) {
            put(ours, v);
        }
    }
    if let Some((window, each)) = (arch.windows)(config, layers as usize)? {
        put("attention.sliding_window", Value::U32(window));
        if let Some(each) = each {
            let each = each.into_iter().map(Value::Bool).collect();
            put("attention.sliding_window_pattern", Value::Array(each));
        }
    }

    let (mut theta, mut kind) = (settings.theta(), rope_kind(rope));
    if let Some(base) = (arch.rope_base)(&settings)? {
        (theta, kind) = (base, None);
    }
    put("rope.freq_base", Value::F32(theta as f32));
    let factor = || {
        let factor = rope["factor"].as_f64().filter(|&f| f >= 1.0);
        factor.ok_or_else(|| bad("config.json: rope scaling without a factor of 1 or more"))
    };
    if rope["llama_4_scaling_beta"].as_f64().is_some_and(|b| b != 0.0)
        && !(arch.query_growth && kind == Some("yarn"))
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

/// Whether the model ends in a classifier.
pub(crate) fn classifies(config: &Json) -> bool {
    config["architectures"][0].as_str().is_some_and(|a| a.ends_with("ForSequenceClassification"))
}

/// What the files of Sentence Transformers say of the vector of a text, if they are there, and the matrices that they multiply
/// it by.
pub(super) fn modules(dir: &Path, arch: &Arch) -> Result<(Metadata, Vec<(String, Tensor)>)> {
    let path = dir.join("modules.json");
    let modules = if path.is_file() { read_json(&path)? } else { Json::Null };
    let (mut out, mut dense, mut count, mut ended) = (Metadata::new(), Vec::new(), 1, false);
    for module in modules.as_array().into_iter().flatten() {
        let kind = module["type"].as_str().unwrap_or_default().rsplit('.').next().unwrap_or_default();
        match kind {
            "Transformer" => {}
            "Normalize" => ended = true,
            "Dense" if count < 3 && !ended => {
                count += 1;
                let dir = dir.join(module["path"].as_str().unwrap_or_default());
                let how = read_json(&dir.join("config.json"))?;
                if !how["activation_function"].as_str().is_some_and(|f| f.ends_with(".Identity")) {
                    return Err(bad(format!("modules.json: a Dense with {} is not supported", how["activation_function"])));
                }
                let weights = Weights::open(&dir)?;
                let weight = weights.tensor("linear.weight")?;
                // The names of llama.cpp for those of EmbeddingGemma.
                for (key, size) in [("in", weight.shape()[1]), ("out", weight.shape()[0])] {
                    out.insert(format!("{}.dense_{count}_feat_{key}", arch.name), Value::U32(size as u32));
                }
                dense.push((format!("dense_{count}.weight"), weight));
                dense.extend(weights.find("linear.bias")?.map(|bias| (format!("dense_{count}.bias"), bias)));
            }
            "Pooling" => {
                let how = read_json(&dir.join(module["path"].as_str().unwrap_or_default()).join("config.json"))?;
                let on = |key: &str| how[key] == true;
                let all = ["mean_tokens", "cls_token", "lasttoken", "max_tokens", "mean_sqrt_len_tokens", "weightedmean_tokens"];
                let asked: Vec<usize> = (0..all.len()).filter(|&i| on(&format!("pooling_mode_{}", all[i]))).collect();
                let pooling = match (&asked[..], how["pooling_mode"].as_str()) {
                    (&[one @ 0..3], _) => one as u32 + 1,
                    ([], Some("mean")) => 1,
                    ([], Some("cls")) => 2,
                    ([], Some("lasttoken")) => 3,
                    _ => return Err(bad(format!("{} of modules.json: a pooling other than mean, cls and lasttoken is not supported", module["path"]))),
                };
                out.insert(format!("{}.pooling_type", arch.name), Value::U32(pooling));
            }
            other => return Err(bad(format!("modules.json: {other} is not supported there"))),
        }
    }
    Ok((out, dense))
}

/// Something of `config.json` in GGUF, `None` if it is not there or GGUF has nothing like it.
fn value(v: &Json) -> Option<Value> {
    Some(match v {
        Json::Bool(b) => Value::Bool(*b),
        Json::String(s) => Value::String(s.clone()),
        Json::Array(all) => Value::Array(all.iter().map(value).collect::<Option<_>>()?),
        v => match v.as_u64().and_then(|n| u32::try_from(n).ok()) {
            Some(n) => Value::U32(n),
            None => Value::F32(v.as_f64()? as f32),
        },
    })
}

/// Keys of GGUF, without the name of the architecture, and their values.
pub(crate) type Pairs = Vec<(&'static str, Value)>;

/// How many tokens a layer with a window sees, and which layers have it if they are not those that the architecture
/// takes by default. `None` if there is no window.
pub(crate) type Windows = Option<(u32, Option<Vec<bool>>)>;

/// Whether `layer_types` has something that is not in `known`.
fn other_layers(config: &Json, known: &[&str]) -> bool {
    let known = |k: &Json| k.as_str().is_some_and(|k| known.contains(&k));
    config["layer_types"].as_array().is_some_and(|k| !k.iter().all(known))
}

fn window(config: &Json) -> Result<u32> {
    match config["sliding_window"].as_u64() {
        Some(w @ 1..=0xffff_ffff) => Ok(w as u32),
        _ => refuse(&format!("a window of {}", config["sliding_window"])),
    }
}

/// Every layer sees all the text, or is of the kind `other`, which sees it in another way.
pub(crate) fn no_window(config: &Json, other: &str) -> Result<Windows> {
    if config["use_sliding_window"] == true || other_layers(config, &["full_attention", other]) {
        return refuse("attention with a window");
    }
    Ok(None)
}

/// Mistral has it in every layer or in none, whatever the kinds say.
pub(crate) fn window_everywhere(config: &Json) -> Result<Windows> {
    let is = |kind: &str| config["layer_types"].as_array().is_some_and(|k| k.iter().any(|x| x == kind));
    if other_layers(config, &["full_attention", "sliding_attention"])
        || (is("full_attention") && is("sliding_attention"))
    {
        return refuse("attention with a window in some layers");
    }
    if config["sliding_window"].is_null() { Ok(None) } else { Ok(Some((window(config)?, None))) }
}

/// All the layers but the last of each group of `every` have it, or those that `layer_types` says. If it is `free`, the
/// file can also have groups of another size, or no window at all.
pub(crate) fn window_in_groups(config: &Json, layers: usize, every: usize, free: bool) -> Result<Windows> {
    let kinds = config["layer_types"].as_array();
    if other_layers(config, &["full_attention", "sliding_attention"]) || kinds.is_some_and(|k| k.len() != layers) {
        return refuse(&format!("layer_types {}", config["layer_types"]));
    }
    let usual = |every: usize| (1..=layers).map(|i| i % every != 0).collect::<Vec<_>>();
    let each: Vec<bool> = match (kinds, config["sliding_window_pattern"].as_u64()) {
        (Some(kinds), _) => kinds.iter().map(|k| k == "sliding_attention").collect(),
        (None, Some(0)) => return refuse("sliding_window_pattern 0"),
        (None, Some(n)) if free => usual(n as usize),
        _ => usual(every),
    };
    if free && !each.contains(&true) {
        return Ok(None);
    }
    Ok(Some((window(config)?, (each != usual(every)).then_some(each))))
}

pub(crate) fn rope_kind(rope: &Json) -> Option<&str> {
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
fn yarn(rope: &Json, factor: f64, context: u32) -> Result<Pairs> {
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
    if rope["truncate"] == false {
        out.push(("rope.scaling.yarn_truncate", Value::Bool(false)));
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
    use serde_json::json;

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

    /// As in Mistral Small 4, which is also inside `mistral3`.
    #[test]
    fn mistral4_as_its_file_says() {
        let config = json!({"model_type": "mistral3", "text_config": {"model_type": "mistral4", "hidden_size": 4096,
            "intermediate_size": 12288, "num_hidden_layers": 36, "num_attention_heads": 32, "num_key_value_heads": 32, "head_dim": 128,
            "sliding_window": null, "hidden_act": "silu", "rope_interleave": true}});
        let c = read(&config).unwrap();
        assert_eq!((c.arch.as_str(), c.head_dim, c.kv_heads, c.rope.dims, c.query_growth), ("mistral4", 128, 1, 64, Some((0.1, 8192))));
        let latent = c.latent.unwrap();
        assert!(latent.rank == 256 && latent.value == 128 && (latent.growth - 1.0).abs() < 1e-6);
        let moe = c.moe.unwrap();
        assert_eq!((moe.experts, moe.top_k, moe.normalize, moe.sigmoid, moe.dense), (128, 4, true, false, 0));
        let rope = |key: &str, value: Json| {
            let mut rope = json!({"rope_type": "yarn", "rope_theta": 10000.0, "factor": 128.0, "original_max_position_embeddings": 8192,
                "mscale": 1.0, "mscale_all_dim": 1.0, "llama_4_scaling_beta": 0.1, "partial_rotary_factor": 0.5});
            rope[key] = value;
            rope
        };
        let with = |key: &str, value: &Json| {
            let mut config = config.clone();
            config["text_config"][key] = value.clone();
            read(&config)
        };
        // It is not as if the file did not say it.
        assert_eq!(with("rope_parameters", &rope("llama_4_scaling_beta", json!(0.0))).unwrap().query_growth, None);
        for (key, value) in [
            ("n_group", json!(4)),
            ("rms_norm_eps", json!(1e-5)),
            ("rope_interleave", json!(false)),
            ("rope_parameters", json!({"rope_type": "default", "rope_theta": 10000.0})),
            ("rope_parameters", rope("rope_type", json!("linear"))),
            ("rope_parameters", rope("llama_4_scaling_beta", Json::Null)),
            ("rope_parameters", rope("original_max_position_embeddings", Json::Null)),
            ("rope_parameters", rope("partial_rotary_factor", json!(0.25))),
            ("rope_parameters", rope("mscale", json!(0.5))),
        ] {
            assert!(with(key, &value).is_err(), "{key} {value}");
        }
    }

    #[test]
    fn granite_swash_as_its_files_say() {
        let config = json!({"model_type": "granite_swa", "hidden_size": 2560, "intermediate_size": 8192, "num_hidden_layers": 6,
            "num_attention_heads": 20, "hidden_act": "silu", "embedding_multiplier": 12, "residual_multiplier": 0.28,
            "logits_scaling": 10, "attention_multiplier": 0.0078125, "rope_theta": 10000});
        let c = read(&config).unwrap();
        let w = Some(128);
        assert_eq!((c.arch.as_str(), c.windows, c.unrotated), ("granite_swa", vec![None, w, w, w, None, w], vec![false; 6]));
        assert_eq!((c.sinks, c.kv_heads, c.context, c.score_scale, c.logit_scale), (true, 4, 8192, Some(0.0078125), Some(0.1)));
        let with = |key: &str, value: &Json| {
            let mut config = config.clone();
            config[key] = value.clone();
            read(&config)
        };
        let c = with("layer_rope_theta", &json!([0, 500, 500.0, 0, 500, 0])).unwrap();
        assert_eq!((c.rope.base, c.unrotated), (500.0, vec![true, false, false, true, false, true]));
        for (key, value) in [
            ("layer_rope_theta", json!([500, 500, 500, 500, 500, 600])),
            ("layer_rope_theta", json!([500, 500])),
            ("layer_types", json!(["full_attention"])),
            ("sliding_window", Json::Null),
            ("sliding_window", json!(0)),
            ("hidden_act", json!("gelu")),
        ] {
            assert!(with(key, &value).is_err(), "{key} {value}");
        }
        let mut moe = config.clone();
        moe["model_type"] = "granitemoe_swa".into();
        let c = read(&moe).unwrap();
        // The defaults of the class are not those of the other.
        assert_eq!((c.arch.as_str(), c.kv_heads, c.context, c.moe.unwrap()), ("granite_swa", 20, 2048, crate::model::MoeConfig::new(8, 2, true)));

        // A file that does not say which layers have a window is an error, as in llama.cpp.
        let all = model_metadata(&config).unwrap();
        let fails = |key: &str, value: Option<Value>| {
            let mut all = all.clone();
            let key = format!("granite_swa.attention.{key}");
            match value {
                Some(value) => all.insert(key, value),
                None => all.remove(&key),
            };
            Config::from_metadata(&all).unwrap_err().to_string()
        };
        for (key, value) in [
            ("sliding_window_pattern", None),
            ("sliding_window_pattern", Some(Value::Array(vec![Value::Bool(true); 5]))),
            ("sliding_window", None),
            ("sliding_window", Some(Value::U32(0))),
            ("rope_pattern", Some(Value::Array(vec![Value::Bool(true); 5]))),
        ] {
            let why = fails(key, value);
            assert!(why.contains("granite_swa"), "{key}: {why}");
        }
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
    fn pooling_of_sentence_transformers() {
        let dir = std::env::temp_dir().join(format!("inferllm-pooling-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("1_Pooling")).unwrap();
        let arch = crate::arch::named("bert").unwrap();
        let read = |kind: &str, how: Json| {
            let modules = json!([{"path": "", "type": "sentence_transformers.models.Transformer"},
                {"path": "1_Pooling", "type": format!("sentence_transformers.models.{kind}")}]);
            std::fs::write(dir.join("modules.json"), modules.to_string()).unwrap();
            std::fs::write(dir.join("1_Pooling/config.json"), how.to_string()).unwrap();
            super::modules(&dir, arch).map(|m| m.0.get("bert.pooling_type").and_then(Value::as_u64))
        };
        let mode = |on: &str| json!({"pooling_mode_mean_tokens": on == "mean", "pooling_mode_cls_token": on == "cls",
            "pooling_mode_lasttoken": on == "last", "pooling_mode_max_tokens": on == "max"});
        for (name, want) in [("mean", 1), ("cls", 2), ("last", 3)] {
            assert_eq!(read("Pooling", mode(name)).unwrap(), Some(want));
        }
        assert_eq!(read("Pooling", json!({"pooling_mode": "mean"})).unwrap(), Some(1));
        assert!(read("Pooling", mode("max")).is_err() && read("Pooling", json!({})).is_err() && read("Dense", json!({})).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(modules(&dir, arch).unwrap().0.is_empty());
    }

    /// Mellum 2, K-EXAONE and Flint: what the published files say, and what is refused.
    #[test]
    fn experts_with_windows() {
        let rope = |sliding: Json| json!({"full_attention": {"rope_type": "yarn", "rope_theta": 5e5, "factor": 16.0,
            "original_max_position_embeddings": 8192, "attention_factor": 1.2772588722239782}, "sliding_attention": sliding});
        let local = json!({"rope_type": "default", "rope_theta": 2e4});
        let kinds = ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"];
        let mellum = json!({"model_type": "mellum", "num_hidden_layers": 4, "layer_types": kinds, "rope_parameters": rope(local.clone())});
        let exaone = json!({"model_type": "exaone_moe", "num_hidden_layers": 4, "head_dim": 128, "sliding_window": 128,
            "sliding_window_pattern": "LLLG", "scoring_func": "sigmoid"});
        let flint = json!({"model_type": "flint", "no_rope_layer_indices": (0..49).filter(|i| i % 4 == 1 || *i == 0 || *i == 48).collect::<Vec<_>>(),
            "router_score_function": "sigmoid", "softmax_type": "learnable"});

        let c = read(&mellum).unwrap();
        let (yarn, own) = (c.rope.yarn.unwrap(), c.local_rope.unwrap());
        assert!((yarn.magnitude - 1.2772589).abs() < 1e-6 && c.rope.scale == 1.0 / 16.0);
        assert!(own.yarn.is_none() && (own.base, own.scale) == (2e4, 1.0));
        assert_eq!(c.windows, [Some(1024), Some(1024), Some(1024), None]);
        let moe = c.moe.unwrap();
        assert_eq!((moe.experts, moe.top_k, moe.sigmoid, moe.normalize, moe.dense), (64, 8, false, true, 0));
        // Without windows if the file does not say.
        assert_eq!(read(&json!({"model_type": "mellum", "num_hidden_layers": 4})).unwrap().windows, [None; 4]);

        let c = read(&exaone).unwrap();
        assert_eq!((c.windows, c.unrotated), (vec![Some(128), Some(128), Some(128), None], vec![false, false, false, true]));
        let moe = c.moe.unwrap();
        assert_eq!((moe.sigmoid, moe.normalize, moe.dense, moe.scale), (true, true, 1, 2.5));

        let c = read(&flint).unwrap();
        assert!(c.sinks && c.unrotated.iter().zip(&c.windows).all(|(still, w)| *w == (!still).then_some(513)));
        assert_eq!(c.unrotated.iter().filter(|still| **still).count(), 14);
        let moe = c.moe.unwrap();
        assert_eq!((moe.sigmoid, moe.normalize, moe.dense, moe.scale), (true, true, 2, 1.0));

        for (base, key, value) in [
            (&mellum, "mlp_layer_types", json!(["dense", "sparse", "sparse", "sparse"])),
            (&mellum, "use_sliding_window", json!(false)),
            (&mellum, "rope_parameters", rope(json!({"rope_type": "yarn", "rope_theta": 1e4, "factor": 2.0}))),
            (&mellum, "rope_parameters", rope(json!({"rope_type": "default", "rope_theta": 1e4, "partial_rotary_factor": 0.5}))),
            (&mellum, "rope_parameters", rope(Json::Null)),
            (&mellum, "rope_parameters", local.clone()),
            (&mellum, "rope_scaling", local.clone()),
            (&exaone, "scoring_func", json!("softmax")),
            (&exaone, "mlp_layer_types", json!(["sparse", "dense", "sparse", "sparse"])),
            (&exaone, "mlp_layer_types", json!(["dense", "sparse"])),
            (&exaone, "sliding_window", Json::Null),
            (&exaone, "sliding_window_pattern", json!("LLG")),
            (&flint, "router_score_function", json!("softmax")),
            (&flint, "softmax_type", json!("fixed")),
            (&flint, "router_expert_bias", json!(true)),
            (&flint, "no_rope_layer_indices", json!([0, 1])),
            (&flint, "mlp_only_layers", json!([0, 2])),
            (&flint, "decoder_sparse_step", json!(2)),
            (&flint, "use_sliding_window", json!(false)),
        ] {
            let mut config = base.clone();
            config[key] = value.clone();
            assert!(read(&config).is_err(), "{key} {value} of {}", base["model_type"]);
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
        assert!(c.activation == crate::model::Activation::Gelu && c.logit_cap.is_none() && c.score_cap.is_none());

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
            ("gemma2", "use_bidirectional_attention", json!(true)),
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
