//! Where a model comes from: a GGUF file, or a directory of Hugging Face with `config.json`,
//! `tokenizer.json` and its weights, quantized with GPTQ, AWQ, bitsandbytes... or not.
//!
//! Inside, both look like GGUF: the weights take its names and the JSON files become its metadata,
//! so the rest of the crate knows only one format.

use crate::delta::DeltaState;
use crate::model::{HEAD, Layer, Shares, TABLE};
use crate::{Config, Model, Template, Tokenizer};
use forja::io::gguf::{self, Value};
use forja::io::{Remap, Storage, Weight, Weights};
use forja::nn::KvCache;
use forja::placement::Blocks;
use forja::{DType, Device, Error, Result, Setup, Tensor};
use serde_json::{Value as Json, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pub type Metadata = BTreeMap<String, Value>;

/// The key for the divisors of the rotary frequencies, which GGUF has as a tensor instead.
pub const ROPE_FACTORS: &str = "rope_freqs";
const ROPE_FACTORS_TENSOR: &str = "rope_freqs.weight";

pub struct Source {
    /// By the names of GGUF, so `--quant output=q8_0` works with both formats.
    pub weights: Weights,
    pub metadata: Metadata,
    /// The directory, if it is one of Hugging Face.
    pub dir: Option<PathBuf>,
    /// Whether the file has the table of embeddings again as the output matrix.
    tied: bool,
}

/// Names in a layer: Hugging Face's, after `model.layers.N.`, and GGUF's, after `blk.N.`.
const IN_LAYER: [(&str, &str); 24] = [
    ("self_attn.q_proj", "attn_q"),
    ("self_attn.k_proj", "attn_k"),
    ("self_attn.v_proj", "attn_v"),
    ("self_attn.o_proj", "attn_output"),
    ("self_attn.q_norm", "attn_q_norm"),
    ("self_attn.k_norm", "attn_k_norm"),
    ("mlp.gate_proj", "ffn_gate"),
    ("mlp.up_proj", "ffn_up"),
    ("mlp.down_proj", "ffn_down"),
    ("input_layernorm", "attn_norm"),
    ("post_attention_layernorm", "ffn_norm"),
    // Hy-MT2.
    ("self_attn.query_layernorm", "attn_q_norm"),
    ("self_attn.key_layernorm", "attn_k_norm"),
    // Qwen3.5, which has no `ffn_norm`: see `names`.
    ("post_attention_layernorm", "post_attention_norm"),
    ("linear_attn.in_proj_qkv", "attn_qkv"),
    ("linear_attn.in_proj_z", "attn_gate"),
    ("linear_attn.in_proj_a", "ssm_alpha"),
    ("linear_attn.in_proj_b", "ssm_beta"),
    ("linear_attn.out_proj", "ssm_out"),
    ("linear_attn.conv1d", "ssm_conv1d"),
    ("linear_attn.norm", "ssm_norm"),
    // GLM: a norm after attention and another after the feed-forward layer, whose first two matrices
    // are one.
    ("post_self_attn_layernorm", "post_attention_norm"),
    ("post_mlp_layernorm", "post_ffw_norm"),
    ("mlp.gate_up_proj", "ffn_gate_up"),
];
/// The same for tensors that are not the weight or the bias of a module.
const ALONE: [(&str, &str); 2] = [("linear_attn.A_log", "ssm_a"), ("linear_attn.dt_bias", "ssm_dt.bias")];
const OUTSIDE: [(&str, &str); 3] = [
    ("model.embed_tokens", "token_embd"),
    ("model.norm", "output_norm"),
    ("lm_head", "output"),
];

/// The names that GPTQModel 7.15 writes instead of those of Hugging Face, to the latter.
const GPTQMODEL: [(&str, &str); 4] = [
    (r"\.self_attn\.([qkv])\.", ".self_attn.${1}_proj."),
    (r"\.self_attn\.out\.", ".self_attn.o_proj."),
    (r"\.mlp\.(gate|up|down)\.", ".mlp.${1}_proj."),
    (r"^model\.token_embedding\.", "model.embed_tokens."),
];

/// The name that Hugging Face gives to a tensor: `blk.0.attn_q.weight` is
/// `model.layers.0.self_attn.q_proj.weight`. `None` if it is not one of these models.
pub fn hugging_face_name(gguf: &str) -> Option<String> {
    for (theirs, ours) in ALONE {
        let layer = gguf.strip_suffix(ours).and_then(|g| g.strip_prefix("blk."));
        if let Some(layer) = layer.and_then(|l| l.strip_suffix('.')) {
            return layer.parse::<usize>().ok().map(|i| format!("model.layers.{i}.{theirs}"));
        }
    }
    let (module, end) = gguf.rsplit_once('.')?;
    let Some(rest) = module.strip_prefix("blk.") else {
        let (theirs, _) = OUTSIDE.iter().find(|(_, ours)| *ours == module)?;
        return Some(format!("{theirs}.{end}"));
    };
    let (layer, module) = rest.split_once('.')?;
    layer.parse::<usize>().ok()?;
    let (theirs, _) = IN_LAYER.iter().find(|(_, ours)| *ours == module)?;
    Some(format!("model.layers.{layer}.{theirs}.{end}"))
}

/// From the names of Hugging Face to those of GGUF, and what GGUF stores in another way. If `tied`,
/// the output matrix is left out.
fn names(tied: bool, arch: &str) -> Result<Remap> {
    names_after(Remap::new(), tied, arch)
}

/// Adds to `remap` the changes from the names of Hugging Face, `model.layers.0.mlp.up_proj.weight`,
/// to those that [`Model::with_config`] reads. For a language model inside a larger network: rename
/// its part to these names first.
pub fn gguf_names(remap: Remap, tied: bool) -> Result<Remap> {
    names_after(remap, tied, "")
}

fn names_after(mut remap: Remap, tied: bool, arch: &str) -> Result<Remap> {
    let escape = |s: &str| s.replace('.', "\\.");
    for (from, to) in GPTQMODEL {
        remap = remap.rename(from, to)?;
    }
    let qwen35 = arch == "qwen35";
    if qwen35 {
        remap = remap
            // Only the text: without what reads images or guesses several tokens at once.
            .exclude("^model\\.visual\\.|^mtp\\.")?
            .rename("^model\\.language_model\\.", "model.")?;
        for (theirs, ours) in ALONE {
            let from = format!("^model\\.layers\\.(\\d+)\\.{}$", escape(theirs));
            remap = remap.rename(&from, &format!("blk.$1.{ours}"))?;
        }
    }
    for (theirs, ours) in IN_LAYER {
        // One name with two meanings.
        let other = if qwen35 { "ffn_norm" } else { "post_attention_norm" };
        if theirs == "post_attention_layernorm" && ours == other {
            continue;
        }
        let from = format!("^model\\.layers\\.(\\d+)\\.{}\\.", escape(theirs));
        remap = remap.rename(&from, &format!("blk.$1.{ours}."))?;
    }
    for (theirs, ours) in OUTSIDE {
        remap = remap.rename(&format!("^{}\\.", escape(theirs)), &format!("{ours}."))?;
    }
    if tied {
        remap = remap.exclude("^output\\.weight$")?;
    }
    if qwen35 {
        // In F32, or the sums would lose what the file has.
        let whole = |t: Tensor| t.to_dtype(DType::F32);
        remap = remap
            .map("(^output|_q|_k|attn|attention)_norm\\.weight$", move |t| &whole(t) + 1.0)?
            .map("\\.ssm_a$", move |t| whole(t).exp().neg())?
            .map("\\.ssm_conv1d\\.weight$", |t| {
                let shape = [t.shape()[0], t.len() / t.shape()[0].max(1)];
                t.reshape(&shape)
            })?;
    }
    remap
        // Older files keep the frequencies, which the configuration gives.
        .exclude("rotary_emb\\.inv_freq$")?
        // For activations and caches in 4 or 8 bits, which stay in floating point here.
        .exclude("\\.(input|output|k|v)_(scale|zero_point|global_scale)$")
}

/// Fails on weights that would load as something else: tensors this crate does not know, such as
/// the scales of an unknown quantization, and codes without a scale.
fn check(weights: &Weights, config: &Json) -> Result<()> {
    let method = match &config["quantization_config"] {
        Json::Null => String::new(),
        q => format!(
            " (quantized with {} {})",
            q["quant_method"].as_str().unwrap_or("an unknown method"),
            q["format"].as_str().unwrap_or_default()
        ),
    };
    for name in weights.names() {
        let known = (name.ends_with(".weight") || name.ends_with(".bias") || name.ends_with(".ssm_a"))
            && hugging_face_name(name).is_some();
        if !known {
            return Err(bad(format!("tensor {name} is not supported{method}")));
        }
        match weights.info(name).and_then(|i| i.stored) {
            Some(Storage::Blocks(_)) => {}
            Some(Storage::Plain(d)) if d.is_float() => {}
            other => {
                return Err(bad(format!(
                    "{name} is stored as {other:?}, not weights{method}"
                )));
            }
        }
    }
    Ok(())
}

/// Whether the output matrix is a copy of the table of embeddings. If a file says that they are
/// the same but has two that differ, transformers uses both.
fn repeats_the_table(path: &Path) -> Result<bool> {
    let w = Weights::open(path)?;
    let (table, head) = ("model.embed_tokens.weight", "lm_head.weight");
    if !w.contains(head) || w.info(table) != w.info(head) {
        return Ok(false);
    }
    Ok(w.tensor(table)?.to_bytes() == w.tensor(head)?.to_bytes())
}

/// Swaps the rows of a query or key matrix, or its bias, from the order of Hugging Face, where the
/// first half of a head rotates with the second, to that of `llama` in GGUF, where neighbours do.
fn interleave(t: Tensor, heads: usize) -> Tensor {
    let shape = t.shape().to_vec();
    let columns: usize = shape[1..].iter().product();
    t.reshape(&[heads, 2, shape[0] / heads / 2, columns])
        .permute(&[0, 2, 1, 3])
        .reshape(&shape)
}

fn bad(why: impl std::fmt::Display) -> Error {
    Error::Format(why.to_string())
}

fn read_json(path: &Path) -> Result<Json> {
    let text = std::fs::read(path).map_err(|e| bad(format!("{}: {e}", path.display())))?;
    serde_json::from_slice(&text).map_err(|e| bad(format!("{}: {e}", path.display())))
}

impl Source {
    /// Opens a GGUF file, or the directory of a model of Hugging Face or a file of weights in it,
    /// with the device and the types of `setup`.
    pub fn open(path: impl AsRef<Path>, setup: &Setup) -> Result<Source> {
        let path = path.as_ref();
        let weights = setup.open(path)?;
        if let Some(g) = weights.gguf() {
            let metadata = g.metadata.clone();
            return Ok(Source {
                weights,
                metadata,
                dir: None,
                tied: false,
            });
        }
        let dir = if path.is_dir() {
            path
        } else {
            path.parent().unwrap_or(Path::new(""))
        };
        let config = text_config(read_json(&dir.join("config.json"))?);
        let mut metadata = model_metadata(&config)?;
        let arch = metadata["general.architecture"].as_str().unwrap_or_default().to_string();
        let tied = config["tie_word_embeddings"] == true && repeats_the_table(path)?;
        let weights = weights.remap(names(tied, &arch)?)?;
        check(&weights, &config)?;
        let optional = |name: &str| {
            let path = dir.join(name);
            if path.is_file() {
                read_json(&path)
            } else {
                Ok(Json::Null)
            }
        };
        let mut about = optional("tokenizer_config.json")?;
        if let Ok(template) = std::fs::read_to_string(dir.join("chat_template.jinja")) {
            about["chat_template"] = template.into();
        }
        metadata.extend(tokenizer_metadata(&tokenizer_json(dir, &about)?, &about, &config)?);
        Ok(Source {
            weights,
            metadata,
            dir: Some(dir.to_path_buf()),
            tied,
        })
    }

    pub fn tokenizer(&self) -> Result<Tokenizer> {
        Tokenizer::from_metadata(&self.metadata)
    }

    /// The chat template.
    pub fn template(&self) -> Result<Template> {
        Template::from_metadata(&self.metadata, &self.tokenizer()?)
    }

    /// Decides which device holds each layer, when `--device` gives several, for sequences of up to
    /// `context` tokens with a cache stored as `cache`. [`Source::load`] then reads them there.
    pub fn place(self, setup: &Setup, context: usize, cache: Option<DType>) -> Result<Source> {
        setup.check_parts(&[])?;
        if !setup.devices.is_split() {
            return Ok(self);
        }
        let config = self.config()?;
        let entries = config.kv_heads * config.head_dim * context.max(64);
        let mut blocks = Blocks::new("blk.")
            .output(["output.", "output_norm."])
            .state([cache.unwrap_or(DType::F32).bytes(entries); 2]);
        if !self.weights.contains(HEAD) {
            blocks = blocks.tied(TABLE);
        }
        let state = [1, config.embd];
        let (weights, placement) = setup.place(self.weights, &blocks, &state, |w| {
            // The last layer of a group of Qwen3.5 has attention, whose cache grows: the others are
            // counted as if they were like the first.
            let (layer, config) = (Layer::load(w, 0, &config, 0)?, config.clone());
            let mut cache = cache.map_or_else(KvCache::new, KvCache::with_dtype);
            let mut delta = DeltaState::default();
            Ok(Box::new(move |x| {
                let at = cache.len();
                let places = config.places(&[at], x.device());
                config.step(&layer, x, &places, &mut Shares::one(1, &mut cache, Some(&mut delta)))
            }))
        })?;
        for m in placement.measured() {
            let (name, block, copy) = (m.device.name(), m.block, m.copy);
            eprintln!("{name}: {block:.1?} a layer and token, {copy:.1?} to copy the state both ways");
        }
        eprintln!("{placement}");
        Ok(Source { weights, ..self })
    }

    fn config(&self) -> Result<Config> {
        let mut config = Config::from_metadata(&self.metadata)?;
        if self.dir.is_some() {
            // The rows of queries and keys are read as they are: reordering them, as the converter
            // to GGUF does, would open the weights that are in blocks.
            config.rope.interleaved = false;
        }
        Ok(config)
    }

    /// Reads the weights.
    pub fn load(&self) -> Result<Model> {
        Model::with_config(&self.weights, self.config()?)
    }

    /// Writes the weights as they are loaded. A model of Hugging Face becomes a GGUF file, like
    /// llama.cpp's converter makes them.
    pub fn save(self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        if self.dir.is_none() {
            return self.weights.save(path);
        }
        if path.extension().is_none_or(|e| e != "gguf") {
            return Err(bad("a model of Hugging Face converts only to .gguf"));
        }
        let config = Config::from_metadata(&self.metadata)?;
        let mut remap = names(self.tied, &config.arch)?;
        if config.rope.interleaved {
            let (heads, kv_heads) = (config.heads, config.kv_heads);
            remap = remap
                .map("\\.attn_q\\.", move |t| interleave(t, heads))?
                .map("\\.attn_k\\.", move |t| interleave(t, kv_heads))?;
        }
        let weights = self.weights.to(&Device::cpu()).remap(remap)?;
        let mut tensors = BTreeMap::new();
        for name in weights.names() {
            let Weight::Tensor(t) = weights.weight(name)? else {
                let storage = weights.info(name).and_then(|i| i.loads);
                let storage = storage.map_or("its type".into(), |s| s.to_string());
                return Err(bad(format!(
                    "{name}: GGUF has no {storage}, choose another with --quant"
                )));
            };
            // llama.cpp multiplies by vectors in F32 only.
            let t = if t.rank() == 1 {
                t.to_dtype(DType::F32)
            } else {
                t
            };
            tensors.insert(name.to_string(), t);
        }
        let mut metadata = self.metadata;
        if metadata.remove(ROPE_FACTORS).is_some() {
            let f = config.rope.factors.expect("read from the same key");
            let len = f.len();
            let factors = Tensor::from_vec(f, &[len], &Device::cpu());
            tensors.insert(ROPE_FACTORS_TENSOR.into(), factors);
        }
        metadata.insert("general.quantization_version".into(), Value::U32(2));
        gguf::save(path, &metadata, &tensors)
    }

    /// Writes a directory of Hugging Face like this one with some tensors changed, and
    /// `quantization` as what `config.json` says of them. `changed` has the names of
    /// Hugging Face. The tensors of its layers replace all those that the layer had.
    pub fn save_as(
        &self,
        out: &Path,
        changed: BTreeMap<String, Tensor>,
        quantization: Json,
    ) -> Result<()> {
        let dir = self
            .dir
            .as_ref()
            .ok_or_else(|| bad("only a directory of Hugging Face can be written as another one"))?;
        std::fs::create_dir_all(out)?;
        if out.canonicalize()? == dir.canonicalize()? {
            return Err(bad("the output is the directory of the model"));
        }
        let original = Weights::open(dir)?;
        let layers: std::collections::BTreeSet<&str> = changed
            .keys()
            .filter_map(|n| n.strip_suffix(".scales"))
            .collect();
        let mut tensors = BTreeMap::new();
        for name in original.names() {
            let layer = name.rsplit_once('.').map_or("", |(l, _)| l);
            if !changed.contains_key(name) && !(layers.contains(layer) && name.ends_with(".weight"))
            {
                tensors.insert(name.to_string(), original.tensor(name)?);
            }
        }
        tensors.extend(changed);
        // transformers asks for the format.
        let format = [("format".to_string(), "pt".to_string())].into();
        forja::io::save_with_metadata(out.join("model.safetensors"), &tensors, &format)?;
        for entry in std::fs::read_dir(dir)? {
            let entry = entry?;
            let name = entry.file_name().to_string_lossy().into_owned();
            let kept = [".json", ".txt", ".model", ".jinja"]
                .iter()
                .any(|e| name.ends_with(e));
            if kept
                && !name.ends_with(".index.json")
                && name != "config.json"
                && entry.path().is_file()
            {
                std::fs::copy(entry.path(), out.join(&name))?;
            }
        }
        let mut config = read_json(&dir.join("config.json"))?;
        config["quantization_config"] = quantization;
        let text = serde_json::to_string_pretty(&config).map_err(bad)?;
        Ok(std::fs::write(out.join("config.json"), text + "\n")?)
    }
}

impl Config {
    /// From what `config.json` of Hugging Face says of a language model.
    pub fn from_hugging_face(config: &Json) -> Result<Config> {
        Config::from_metadata(&model_metadata(config)?)
    }
}

impl Tokenizer {
    /// From a directory of Hugging Face, with `tokenizer.json` or with `vocab.json` and
    /// `merges.txt`.
    pub fn from_hugging_face(dir: &Path) -> Result<Tokenizer> {
        let path = dir.join("tokenizer_config.json");
        let about = if path.is_file() { read_json(&path)? } else { Json::Null };
        let file = tokenizer_json(dir, &about)?;
        Tokenizer::from_metadata(&tokenizer_metadata(&file, &about, &Json::Null)?)
    }
}

/// `tokenizer.json`, or the same made of the older `vocab.json`, `merges.txt` and
/// `tokenizer_config.json`, which is `about`. Those do not say how to cut text into words, so only
/// the tokenizer of Qwen is known.
fn tokenizer_json(dir: &Path, about: &Json) -> Result<Json> {
    let path = dir.join("tokenizer.json");
    if path.is_file() || !dir.join("vocab.json").is_file() {
        return read_json(&path);
    }
    let class = about["tokenizer_class"].as_str().unwrap_or("of an unknown class");
    if !class.starts_with("Qwen2Tokenizer") {
        return Err(bad(format!("a tokenizer {class} without tokenizer.json is not supported")));
    }
    let path = dir.join("merges.txt");
    let merges = std::fs::read_to_string(&path);
    let merges = merges.map_err(|e| bad(format!("{}: {e}", path.display())))?;
    let merges = merges.lines().filter(|l| !l.is_empty() && !l.starts_with("#version"));
    let added = about["added_tokens_decoder"].as_object().into_iter().flatten();
    let added = added.map(|(id, token)| {
        let id: u64 = id.parse().map_err(|_| bad(format!("added token {id:?} is not a number")))?;
        Ok(json!({"id": id, "content": token["content"], "special": token["special"]}))
    });
    Ok(json!({
        "added_tokens": added.collect::<Result<Vec<_>>>()?,
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": SPLITS[0].0}}, {"type": "ByteLevel"}]},
        "model": {"type": "BPE", "vocab": read_json(&dir.join("vocab.json"))?,
            "merges": merges.collect::<Vec<_>>()},
    }))
}

/// The settings of the text of a model that also reads images.
fn text_config(mut config: Json) -> Json {
    if config["model_type"] != "qwen3_5" || !config["text_config"].is_object() {
        return config;
    }
    let mut text = config["text_config"].take();
    text["tie_word_embeddings"] = config["tie_word_embeddings"].take();
    text["quantization_config"] = config["quantization_config"].take();
    text
}

/// `config.json` in the keys of GGUF.
fn model_metadata(config: &Json) -> Result<Metadata> {
    let arch = match config["model_type"].as_str().unwrap_or_default() {
        arch @ ("llama" | "qwen2" | "qwen3") => arch,
        "qwen3_5_text" => "qwen35",
        "hunyuan_v1_dense" => "hunyuan-dense",
        other => {
            return Err(bad(format!(
                "config.json: model type {other:?} is not supported"
            )));
        }
    };
    // Better no text than a wrong one.
    let refuse = |what: &str| Err(bad(format!("config.json: {what} is not supported")));
    if !matches!(config["hidden_act"].as_str(), None | Some("silu")) {
        return refuse(&format!("activation {}", config["hidden_act"]));
    }
    let windows = config["layer_types"].as_array();
    if config["use_sliding_window"] == true
        || windows.is_some_and(|w| {
            let known = |kind: &Json| {
                kind == "full_attention" || (arch == "qwen35" && kind == "linear_attention")
            };
            !w.iter().all(known)
        })
    {
        return refuse("attention with a window");
    }
    let int = |key: &str| config[key].as_u64().and_then(|v| u32::try_from(v).ok());
    let need = |key: &str| int(key).ok_or_else(|| bad(format!("config.json: no {key}")));
    let (embd, heads) = (need("hidden_size")?, need("num_attention_heads")?);
    if heads == 0 || int("num_key_value_heads") == Some(0) {
        return refuse("a model without attention heads");
    }
    let head = int("head_dim").unwrap_or(if arch == "qwen3" { 128 } else { embd / heads });
    // transformers 5 puts the base and the scaling together.
    let rope = [&config["rope_parameters"], &config["rope_scaling"]];
    let rope = rope
        .into_iter()
        .find(|r| r.is_object())
        .unwrap_or(&Json::Null);
    let of = |key: &str| config[key].as_f64().or(rope[key].as_f64());
    let part = of("partial_rotary_factor").unwrap_or(1.0);
    if part != 1.0 && arch != "qwen35" {
        return refuse("partial_rotary_factor");
    }
    let rotated = (head as f64 * part) as u32;
    let mut out = Metadata::new();
    out.insert("general.architecture".into(), Value::String(arch.into()));
    let mut put = |key: &str, v: Value| out.insert(format!("{arch}.{key}"), v);
    for (key, v) in [
        ("block_count", need("num_hidden_layers")?),
        ("embedding_length", embd),
        ("feed_forward_length", need("intermediate_size")?),
        ("attention.head_count", heads),
        (
            "attention.head_count_kv",
            int("num_key_value_heads").unwrap_or(heads),
        ),
        ("attention.key_length", head),
        ("attention.value_length", head),
        ("rope.dimension_count", rotated),
        (
            "context_length",
            int("max_position_embeddings").unwrap_or(4096),
        ),
    ] {
        put(key, Value::U32(v));
    }
    let eps = config["rms_norm_eps"].as_f64().unwrap_or(1e-6);
    put("attention.layer_norm_rms_epsilon", Value::F32(eps as f32));
    if arch == "qwen35" {
        if config["attn_output_gate"] == false {
            return refuse("attention without a gate");
        }
        let heads = need("linear_num_value_heads")?;
        for (key, v) in [
            ("ssm.conv_kernel", need("linear_conv_kernel_dim")?),
            ("ssm.state_size", need("linear_key_head_dim")?),
            ("ssm.group_count", need("linear_num_key_heads")?),
            ("ssm.time_step_rank", heads),
            ("ssm.inner_size", need("linear_value_head_dim")?.saturating_mul(heads)),
            ("full_attention_interval", int("full_attention_interval").unwrap_or(4)),
        ] {
            put(key, Value::U32(v));
        }
        if let Some(kinds) = windows {
            let linear = kinds.iter().map(|kind| Value::Bool(kind == "linear_attention"));
            put("attention.recurrent_layers", Value::Array(linear.collect()));
        }
        let sections = rope["mrope_section"].as_array().map(|s| s.iter().filter_map(Json::as_i64).collect());
        let sections: Vec<i64> = sections.unwrap_or(vec![11, 11, 10]);
        let sections = sections.into_iter().chain([0]).map(|n| Value::I32(n as i32));
        put("rope.dimension_sections", Value::Array(sections.collect()));
    }
    let mut theta = of("rope_theta").unwrap_or(10000.0);
    let mut kind = rope["rope_type"].as_str().or(rope["type"].as_str());
    if let (Some("dynamic"), "hunyuan-dense", Some(alpha)) = (kind, arch, rope["alpha"].as_f64()) {
        // Not dynamic: a base for the longest context, whatever the length of the text is.
        if rope["factor"].as_f64().is_some_and(|f| f != 1.0) || head <= 2 {
            return refuse("rope scaling with alpha and a factor");
        }
        theta *= alpha.powf(head as f64 / (head as f64 - 2.0));
        kind = None;
    }
    put("rope.freq_base", Value::F32(theta as f32));
    match kind {
        None | Some("default") => {}
        Some("linear") => {
            let factor = rope["factor"].as_f64();
            let factor = factor.ok_or_else(|| bad("config.json: rope scaling without factor"))?;
            put("rope.scaling.type", Value::String("linear".into()));
            put("rope.scaling.factor", Value::F32(factor as f32));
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

/// The regular expressions that cut text into words, and llama.cpp's names for them. Where there are
/// several, one in each line, each one cuts what the ones before left.
const SPLITS: [(&str, &str); 4] = [
    (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        "qwen2",
    ),
    (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        "llama-bpe",
    ),
    (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        "qwen35",
    ),
    (
        "\\p{N}{1,3}\n\
         [一-龥぀-ゟ゠-ヿ]+\n\
         [!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|\
         [^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+",
        "hunyuan-dense",
    ),
];

/// Every object in `part` of `tokenizer.json`, whose parts may be sequences of others.
fn steps<'a>(part: &'a Json, list: &str) -> Vec<&'a Json> {
    match part[list].as_array() {
        Some(all) => all.iter().flat_map(|p| steps(p, list)).collect(),
        None => vec![part],
    }
}

/// `tokenizer.json` in the keys of GGUF, with `tokenizer_config.json` in `about`. Only BPE, of
/// bytes or of characters.
fn tokenizer_metadata(file: &Json, about: &Json, config: &Json) -> Result<Metadata> {
    const NORMAL: i32 = 1;
    const CONTROL: i32 = 3;
    const USER_DEFINED: i32 = 4;
    const UNUSED: i32 = 5;
    const BYTE: i32 = 6;
    let bad = |why: &str| bad(format!("tokenizer.json: {why}"));
    let model = &file["model"];
    let pre = steps(&file["pre_tokenizer"], "pretokenizers");
    let normal = steps(&file["normalizer"], "normalizers");
    // The BPE of SentencePiece: characters, with `▁` for a space, and tokens of one byte.
    let characters = file["pre_tokenizer"].is_null()
        && model["byte_fallback"] == true
        && matches!(&normal[..], [n] if n["type"] == "Replace"
            && n["pattern"]["String"] == " " && n["content"] == "\u{2581}");
    if model["type"] != "BPE"
        || !(characters || pre.iter().any(|p| p["type"] == "ByteLevel"))
    {
        return Err(bad("only BPE of bytes, or of characters without a prefix, is supported"));
    }
    let regex = pre.iter().filter_map(|p| p["pattern"]["Regex"].as_str());
    let regex = regex.collect::<Vec<_>>().join("\n");
    let (_, pre) = SPLITS
        .iter()
        .find(|(r, _)| *r == regex || characters)
        .ok_or_else(|| bad(&format!("words cut by {regex:?} are not supported")))?;

    let vocabulary = model["vocab"]
        .as_object()
        .ok_or_else(|| bad("no vocabulary"))?;
    let mut added = file["added_tokens"].as_array().cloned().unwrap_or_default();
    // Those of Qwen3.5 are not all in `tokenizer.json`.
    for (id, token) in about["added_tokens_decoder"].as_object().into_iter().flatten() {
        let id = id.parse::<u64>().map_err(|_| bad("an added token without a number"))?;
        if !added.iter().any(|t| t["id"] == id) {
            let mut token = token.clone();
            token["id"] = id.into();
            added.push(token);
        }
    }
    let mut all: Vec<(u64, &str, i32)> = Vec::with_capacity(vocabulary.len() + added.len());
    let number = |id: &Json| id.as_u64().ok_or_else(|| bad("a token without a number"));
    for (token, id) in vocabulary {
        let byte = characters && token.len() == 6 && token.starts_with("<0x");
        all.push((number(id)?, token, if byte { BYTE } else { NORMAL }));
    }
    for t in &added {
        let text = t["content"]
            .as_str()
            .ok_or_else(|| bad("an added token without text"))?;
        // As llama.cpp's converter: some files forget to say that `<|...|>` is special.
        let special = t["special"] == true || (text.starts_with("<|") && text.ends_with("|>"));
        all.push((
            number(&t["id"])?,
            text,
            if special { CONTROL } else { USER_DEFINED },
        ));
    }
    let size = all.iter().map(|t| t.0.saturating_add(1)).max().unwrap_or(0);
    // The table of embeddings may have more rows.
    let size = size.max(config["vocab_size"].as_u64().unwrap_or(0));
    if size > 1 << 24 {
        return Err(bad("numbers of tokens too large"));
    }
    let mut tokens: Vec<Value> = (0..size)
        .map(|i| Value::String(format!("[PAD{i}]")))
        .collect();
    let mut types = vec![Value::I32(UNUSED); size as usize];
    let mut ids = BTreeMap::new();
    for (id, token, kind) in all {
        tokens[id as usize] = Value::String(token.into());
        types[id as usize] = Value::I32(kind);
        ids.insert(token, id);
    }
    let merges = model["merges"].as_array().ok_or_else(|| bad("no merges"))?;
    let merge = |m: &Json| match (m.as_str(), m[0].as_str(), m[1].as_str()) {
        (Some(both), ..) => Ok(Value::String(both.into())),
        (_, Some(a), Some(b)) => Ok(Value::String(format!("{a} {b}"))),
        _ => Err(bad(&format!("merge {m}"))),
    };
    let merges = merges.iter().map(merge).collect::<Result<Vec<_>>>()?;
    // What two pieces make says how soon they join, and those that no pair makes never do.
    let mut scores = vec![Value::F32(f32::MIN); if characters { size as usize } else { 0 }];
    if characters {
        for (rank, m) in merges.iter().enumerate().rev() {
            let id = ids.get(m.as_str().unwrap_or_default().replacen(' ', "", 1).as_str());
            let id = *id.ok_or_else(|| bad("a merge that makes no token"))?;
            scores[id as usize] = Value::F32(-(rank as f32));
        }
    }

    // A template that starts with a special token is what adds BOS.
    let first = steps(&file["post_processor"], "processors")
        .into_iter()
        .find_map(|p| p["single"][0]["SpecialToken"]["id"].as_str())
        .and_then(|token| ids.get(token).copied());
    // As text, or as an object that describes it.
    let named = |key: &str| {
        let token = &about[key];
        let text = token.as_str().or(token["content"].as_str())?;
        ids.get(text).copied()
    };
    // Several in LLaMA 3. The tokenizer knows the others by their names.
    let number = |key: &str| config[key].as_u64().or(config[key][0].as_u64());
    let bos = first.or(named("bos_token")).or(number("bos_token_id"));
    let eos = named("eos_token").or(number("eos_token_id"));

    let key = |k: &str| format!("tokenizer.ggml.{k}");
    let mut out: Metadata = [
        (key("model"), Value::String("gpt2".into())),
        (key("pre"), Value::String(pre.to_string())),
        (key("tokens"), Value::Array(tokens)),
        (key("token_type"), Value::Array(types)),
        (key("merges"), Value::Array(merges)),
        (key("add_bos_token"), Value::Bool(first.is_some())),
    ]
    .into();
    if characters {
        out.insert(key("model"), Value::String("llama".into()));
        out.insert(key("scores"), Value::Array(scores));
        out.insert(key("add_space_prefix"), Value::Bool(false));
        out.remove(&key("pre"));
        out.remove(&key("merges"));
    }
    for (name, id) in [("bos_token_id", bos), ("eos_token_id", eos)] {
        if let Some(id) = id.filter(|&id| id < size) {
            out.insert(key(name), Value::U32(id as u32));
        }
    }
    if let Some(template) = about["chat_template"].as_str() {
        out.insert(
            "tokenizer.chat_template".into(),
            Value::String(template.into()),
        );
    }
    Ok(out)
}

/// The configuration of GPTQ or AWQ weights with `lm_head` left out, which this crate never
/// quantizes that way.
pub(crate) fn without_head(mut quantization: Json) -> Json {
    if quantization["quant_method"] == "awq" {
        quantization["modules_to_not_convert"] = json!(["lm_head"]);
    }
    quantization
}

#[cfg(test)]
mod tests {
    use super::*;

    fn small_config(kind: &str) -> Json {
        json!({"model_type": kind, "hidden_size": 16, "num_attention_heads": 2,
            "num_key_value_heads": 1, "num_hidden_layers": 1, "intermediate_size": 32,
            "max_position_embeddings": 64, "rms_norm_eps": 1e-5, "vocab_size": 12,
            "rope_theta": 500000.0, "hidden_act": "silu", "bos_token_id": 9, "eos_token_id": [8, 9]})
    }

    fn small_tokenizer() -> Json {
        json!({
            "added_tokens": [{"id": 7, "content": "<tool>", "special": false},
                {"id": 8, "content": "<|end|>", "special": false},
                {"id": 9, "content": "<s>", "special": true}],
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": SPLITS[1].0}}, {"type": "ByteLevel"}]},
            "post_processor": {"type": "Sequence", "processors": [{"type": "ByteLevel"},
                {"type": "TemplateProcessing", "single": [
                    {"SpecialToken": {"id": "<s>", "type_id": 0}},
                    {"Sequence": {"id": "A", "type_id": 0}}]}]},
            "model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "Ġ": 2, "ab": 3, "Ġab": 4, "1": 5},
                "merges": [["a", "b"], "Ġ ab"]},
        })
    }

    #[test]
    fn characters_with_bytes_for_the_rest() {
        let file = json!({
            "added_tokens": [{"id": 0, "content": "<unk>", "special": true},
                {"id": 9, "content": "<|x|>", "special": true}],
            "normalizer": {"type": "Sequence", "normalizers": [
                {"type": "Replace", "pattern": {"String": " "}, "content": "\u{2581}"}]},
            "pre_tokenizer": null,
            "model": {"type": "BPE", "byte_fallback": true, "vocab": {"<unk>": 0, "a": 1, "b": 2,
                "\u{2581}": 3, "ab": 4, "\u{2581}a": 5, "<0x0A>": 6, "<0xC3>": 7, "<0xB1>": 8},
                "merges": ["\u{2581} a", "a b"]},
        });
        let read = |f: &Json| Tokenizer::from_metadata(&tokenizer_metadata(f, &Json::Null, &Json::Null)?);
        let t = read(&file).unwrap();
        // The space joins before the b does.
        let ids = t.encode_raw("ab ab<|x|>\nñ", true);
        assert_eq!(ids, [4, 5, 2, 9, 6, 7, 8]);
        assert_eq!(t.decode(&ids, false), "ab ab\nñ");
        let mut other = file.clone();
        other["normalizer"]["normalizers"][0]["type"] = json!("Prepend");
        assert!(read(&other).is_err());
        let mut other = file;
        other["model"]["merges"] = json!(["b b"]);
        assert!(read(&other).is_err());
    }

    /// A model with one layer in a directory of its own.
    fn small_model(name: &str, config: &Json, extra: &[(&str, Tensor)]) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("inferllm-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut n = 0.0;
        let mut tensor = |shape: &[usize]| {
            let len: usize = shape.iter().product();
            let values = (0..len).map(|i| ((i as f32 + n) * 0.7).sin()).collect();
            n += len as f32;
            Tensor::from_vec(values, shape, &Device::cpu())
        };
        let shapes: [(&str, &[usize]); 12] = [
            ("token_embd.weight", &[12, 16]),
            ("output_norm.weight", &[16]),
            ("output.weight", &[12, 16]),
            ("blk.0.attn_norm.weight", &[16]),
            ("blk.0.ffn_norm.weight", &[16]),
            ("blk.0.attn_q.weight", &[16, 16]),
            ("blk.0.attn_k.weight", &[8, 16]),
            ("blk.0.attn_v.weight", &[8, 16]),
            ("blk.0.attn_output.weight", &[16, 16]),
            ("blk.0.ffn_gate.weight", &[32, 16]),
            ("blk.0.ffn_up.weight", &[32, 16]),
            ("blk.0.ffn_down.weight", &[16, 32]),
        ];
        let mut tensors: BTreeMap<String, Tensor> = shapes
            .map(|(n, s)| (hugging_face_name(n).unwrap(), tensor(s)))
            .into();
        tensors.extend(extra.iter().map(|(n, t)| (n.to_string(), t.clone())));
        forja::io::save(dir.join("model.safetensors"), &tensors).unwrap();
        std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
        std::fs::write(dir.join("tokenizer.json"), small_tokenizer().to_string()).unwrap();
        dir
    }

    fn logits(source: &Source) -> Vec<f32> {
        let model = source.load().unwrap();
        model
            .forward(&[3, 5, 0, 1, 4], &mut model.session(None))
            .to_vec()
    }

    #[test]
    fn names_go_both_ways() {
        let gguf = "blk.11.attn_q.weight";
        assert_eq!(
            hugging_face_name(gguf).unwrap(),
            "model.layers.11.self_attn.q_proj.weight"
        );
        assert_eq!(
            hugging_face_name("output.weight").unwrap(),
            "lm_head.weight"
        );
        for none in [
            "blk.0.other.weight",
            "blk.x.attn_q.weight",
            "rope_freqs.weight",
            "weight",
        ] {
            assert_eq!(hugging_face_name(none), None, "{none}");
        }
    }

    /// A norm that is not found is only a model without it, so nothing else would notice.
    #[test]
    fn the_norms_of_glm_have_their_places() {
        let one = |n: &str| (format!("model.layers.0.{n}.weight"), Tensor::zeros(&[1], &Device::cpu()));
        let theirs = [
            "input_layernorm",
            "post_self_attn_layernorm",
            "post_attention_layernorm",
            "post_mlp_layernorm",
            "mlp.gate_up_proj",
        ];
        let file =
            std::env::temp_dir().join(format!("inferllm-glm-{}.safetensors", std::process::id()));
        forja::io::save(&file, &theirs.map(one).into()).unwrap();
        let names = gguf_names(Remap::new(), false).unwrap();
        let w = Weights::open(&file).unwrap().remap(names).unwrap();
        let mut ours =
            ["attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm", "ffn_gate_up"]
                .map(|n| format!("blk.0.{n}.weight"));
        ours.sort();
        assert!(w.names().eq(ours));
        std::fs::remove_file(file).unwrap();
    }

    #[test]
    fn names_of_gptqmodel_are_known() {
        let one = |n: &str| (format!("{n}.weight"), Tensor::zeros(&[1], &Device::cpu()));
        let theirs = [
            "model.layers.1.self_attn.k",
            "model.layers.1.self_attn.out",
            "model.layers.1.mlp.down",
            "model.layers.1.mlp.gate",
            "model.token_embedding",
        ];
        let file =
            std::env::temp_dir().join(format!("inferllm-names-{}.safetensors", std::process::id()));
        forja::io::save(&file, &theirs.map(one).into()).unwrap();
        let w = Weights::open(&file)
            .unwrap()
            .remap(names(false, "llama").unwrap())
            .unwrap();
        let ours = [
            "blk.1.attn_k",
            "blk.1.attn_output",
            "blk.1.ffn_down",
            "blk.1.ffn_gate",
            "token_embd",
        ];
        assert!(w.names().eq(ours.map(|n| format!("{n}.weight"))));
        std::fs::remove_file(file).unwrap();
    }

    /// The GGUF copy has other rows in Q and K and rotates them in another way: the same model.
    #[test]
    fn a_directory_and_its_gguf_copy_give_the_same_logits() {
        for kind in ["llama", "qwen2"] {
            let mut config = small_config(kind);
            config["rope_scaling"] = json!({"rope_type": "llama3", "factor": 8.0,
                "low_freq_factor": 1.0, "high_freq_factor": 4.0,
                "original_max_position_embeddings": 32});
            let old = json!({"type": "linear", "factor": 2.0});
            for scaling in [config["rope_scaling"].clone(), old] {
                config["rope_scaling"] = scaling;
                let bias = |len: usize| {
                    let v = (0..len).map(|i| i as f32 * 0.1).collect();
                    Tensor::from_vec(v, &[len], &Device::cpu())
                };
                let extra = [
                    ("model.layers.0.self_attn.q_proj.bias", bias(16)),
                    ("model.layers.0.self_attn.k_proj.bias", bias(8)),
                    ("model.layers.0.self_attn.rotary_emb.inv_freq", bias(4)),
                    ("model.layers.0.self_attn.k_proj.k_scale", bias(1)),
                    ("model.layers.0.mlp.up_proj.input_scale", bias(1)),
                ];
                let dir = small_model(&format!("copy-{kind}"), &config, &extra);
                let setup = Setup::default();
                let theirs = Source::open(&dir, &setup).unwrap();
                let want = logits(&theirs);
                let file = dir.join("copy.gguf");
                theirs.save(&file).unwrap();
                let ours = Source::open(&file, &setup).unwrap();
                assert!(ours.dir.is_none());
                for (a, b) in want.iter().zip(logits(&ours)) {
                    assert!(
                        (a - b).abs() < 1e-5,
                        "{kind} {}: {a} {b}",
                        config["rope_scaling"]
                    );
                }
                let again = ours.tokenizer().unwrap();
                assert_eq!(again.encode("ab ab<|end|>", true), [9, 3, 4, 8]);
                std::fs::remove_dir_all(dir).unwrap();
            }
        }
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

    /// Two calls with states give the logits of one with tokens.
    #[test]
    fn states_run_like_tokens() {
        let dir = small_model("states", &small_config("qwen2"), &[]);
        let model = Source::open(&dir, &Setup::default()).unwrap().load().unwrap();
        let want = model.forward(&[3, 5, 0, 1, 4], &mut model.session(None)).to_vec();
        let mut session = model.session(None);
        model.advance(&model.embed(&[3, 5, 0]), &mut session);
        let state = model.advance(&model.embed(&[1, 4]), &mut session);
        assert_eq!((state.shape(), session.len()), (&[1, 16][..], 5));
        for (a, b) in want.iter().zip(model.output(&state).to_vec()) {
            assert!((a - b).abs() < 1e-5, "{a} {b}");
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// The tables of an image are those of each axis, by sections, and in a text they change nothing.
    #[test]
    fn positions_with_three_axes() {
        let dir = small_model("axes", &small_config("qwen2"), &[]);
        let mut model = Source::open(&dir, &Setup::default()).unwrap().load().unwrap();
        let half = model.config.head_dim / 2;
        let axes = [half - half / 4 - half / 2, half / 4, half / 2];
        model.config.axes = Some(axes);
        let x = model.embed(&[3, 5, 0, 1]);
        let run = |at: &[[usize; 3]]| model.advance_at(&x, at, &mut model.session(None)).to_vec();
        let text = model.advance(&x, &mut model.session(None)).to_vec();
        assert_eq!(run(&[[0; 3], [1; 3], [2; 3], [3; 3]]), text);
        assert_ne!(run(&[[0; 3], [1, 1, 2], [1, 2, 1], [3; 3]]), text);
        // What a session keeps for a text is not used at other positions.
        let mut session = model.session(None);
        model.advance_at(&x, &[[0; 3], [1; 3], [2; 3], [3; 3]], &mut session);
        session.truncate(0);
        let at = [[0; 3], [1, 1, 2], [1, 2, 1], [3; 3]];
        assert_eq!(model.advance_at(&x, &at, &mut session).to_vec(), run(&at));
        session.truncate(0);
        let at = [[7; 3], [8; 3], [9; 3], [10; 3]];
        assert_eq!(model.advance_at(&x, &at, &mut session).to_vec(), run(&at));
        // Against the definition: a table for each axis, and the sections one after another.
        let at = [[4, 5, 6], [7, 8, 9]];
        let (cos, sin) = model.config.tables_at(&at, &Device::cpu());
        for (row, p) in at.iter().enumerate() {
            let mut column = 0;
            for (axis, count) in axes.into_iter().enumerate() {
                let (c, s) = model.config.rope.tables(&[p[axis]], &Device::cpu());
                for i in column..column + count {
                    assert_eq!(cos.to_vec()[row * half + i], c.to_vec()[i]);
                    assert_eq!(sin.to_vec()[row * half + i], s.to_vec()[i]);
                }
                column += count;
            }
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_tokenizer_in_the_older_files() {
        let dir = std::env::temp_dir().join(format!("inferllm-older-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let write = |name: &str, text: &str| std::fs::write(dir.join(name), text).unwrap();
        let about = json!({"tokenizer_class": "Qwen2Tokenizer", "eos_token": "<|end|>",
            "added_tokens_decoder": {"8": {"content": "<|end|>", "special": true}}});
        write("vocab.json", &small_tokenizer()["model"]["vocab"].to_string());
        write("merges.txt", "#version: 0.2\na b\nĠ ab\n");
        write("tokenizer_config.json", &about.to_string());
        let t = Tokenizer::from_hugging_face(&dir).unwrap();
        assert_eq!(t.encode("ab ab<|end|>", true), [3, 4, 8]);
        assert_eq!((t.eos, t.add_bos), (Some(8), false));
        // Another class would cut words in another way.
        write("tokenizer_config.json", &json!({"tokenizer_class": "GPT2Tokenizer"}).to_string());
        assert!(Tokenizer::from_hugging_face(&dir).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_repeated_output_matrix_is_left_out() {
        let table = Tensor::ones(&[12, 16], &Device::cpu());
        let (names, zeros) = (
            ["model.embed_tokens.weight", "lm_head.weight"],
            table.mul_f64(0.0),
        );
        for (tie, head, kept) in [
            (true, &table, false),
            (true, &zeros, true),
            (false, &table, true),
        ] {
            let mut config = small_config("llama");
            config["tie_word_embeddings"] = json!(tie);
            let extra = [(names[0], table.clone()), (names[1], head.clone())];
            let dir = small_model("tied", &config, &extra);
            let source = Source::open(&dir, &Setup::default()).unwrap();
            assert_eq!(source.weights.contains("output.weight"), kept);
            assert!(logits(&source).iter().any(|&x| x != 0.0) != std::ptr::eq(head, &zeros));
            std::fs::remove_dir_all(dir).unwrap();
        }
    }

    #[test]
    fn other_quantizations_are_errors() {
        let ones = |shape: &[usize], dtype| Tensor::ones(shape, &Device::cpu()).to_dtype(dtype);
        let mut config = small_config("llama");
        config["quantization_config"] =
            json!({"quant_method": "compressed-tensors", "format": "int-quantized"});
        let q = "model.layers.0.self_attn.q_proj";
        for (extra, why) in [
            ((format!("{q}.weight"), ones(&[16, 16], DType::I8)), "I8"),
            (
                (format!("{q}.weight_scale"), ones(&[16, 1], DType::F32)),
                "weight_scale",
            ),
        ] {
            let dir = small_model("other", &config, &[(&extra.0, extra.1)]);
            let e = Source::open(&dir, &Setup::default())
                .err()
                .unwrap()
                .to_string();
            assert!(e.contains(why) && e.contains("int-quantized"), "{e}");
            std::fs::remove_dir_all(dir).unwrap();
        }
    }

    #[test]
    fn what_a_configuration_asks_for_is_not_ignored() {
        let mut config = small_config("llama");
        config["rope_scaling"] = json!({"type": "linear", "factor": 4.0});
        let c = Config::from_metadata(&model_metadata(&config).unwrap()).unwrap();
        assert_eq!((c.rope.base, c.rope.scale, c.eps), (500000.0, 0.25, 1e-5));
        assert_eq!((c.layers, c.embd, c.heads, c.kv_heads), (1, 16, 2, 1));
        assert_eq!((c.head_dim, c.context), (8, 64));
        // As transformers 5 writes it.
        config["rope_theta"] = Json::Null;
        config["rope_scaling"] = Json::Null;
        config["rope_parameters"] = json!({"rope_type": "default", "rope_theta": 20000.0});
        let c = Config::from_metadata(&model_metadata(&config).unwrap()).unwrap();
        assert_eq!((c.rope.base, c.rope.scale), (20000.0, 1.0));
        for (key, value) in [
            ("model_type", json!("mamba")),
            ("hidden_act", json!("gelu")),
            ("use_sliding_window", json!(true)),
            (
                "layer_types",
                json!(["full_attention", "sliding_attention"]),
            ),
            ("rope_scaling", json!({"rope_type": "yarn", "factor": 4.0})),
            (
                "rope_parameters",
                json!({"rope_type": "default", "partial_rotary_factor": 0.5}),
            ),
            ("num_hidden_layers", Json::Null),
        ] {
            let mut config = small_config("llama");
            config[key] = value;
            assert!(model_metadata(&config).is_err(), "{key}");
        }
    }

    #[test]
    fn tokenizer_of_the_file() {
        let (file, config) = (small_tokenizer(), small_config("llama"));
        let about = json!({"eos_token": {"content": "<|end|>"}, "chat_template": "{{ x }}"});
        let g = tokenizer_metadata(&file, &about, &config).unwrap();
        assert_eq!(g["tokenizer.chat_template"].as_str(), Some("{{ x }}"));
        let t = Tokenizer::from_metadata(&g).unwrap();
        assert_eq!(
            (t.bos, t.eos, t.add_bos, t.vocab_size()),
            (Some(9), Some(8), true, 12)
        );
        // Tokens that end the text, those that are text, and rows of the table without a token.
        assert_eq!(t.decode(&[4, 7, 8, 9], false), " ab<tool>");
        assert_eq!(t.token(11), "[PAD11]");
        assert_eq!(t.encode("ab1<tool>", false), [9, 3, 5, 7]);

        let mut plain = file.clone();
        plain["post_processor"] = json!({"type": "ByteLevel"});
        let t =
            Tokenizer::from_metadata(&tokenizer_metadata(&plain, &Json::Null, &config).unwrap());
        let t = t.unwrap();
        assert_eq!((t.bos, t.eos, t.add_bos), (Some(9), Some(8), false));

        let mut other = file.clone();
        other["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = json!("\\w+");
        assert!(tokenizer_metadata(&other, &about, &config).is_err());
        let mut other = file;
        other["model"]["type"] = json!("Unigram");
        assert!(tokenizer_metadata(&other, &about, &config).is_err());
    }
}
