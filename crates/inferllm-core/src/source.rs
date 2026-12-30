//! Where a model comes from: a GGUF file, or a directory of Hugging Face with `config.json`,
//! `tokenizer.json` and its weights, quantized with GPTQ, AWQ, bitsandbytes... or not.
//!
//! Inside, both look like GGUF: the weights take its names and the JSON files become its metadata,
//! so the rest of the crate knows only one format.

mod config;
mod vocabulary;

use crate::delta::DeltaState;
use crate::mamba::MambaState;
use crate::model::{Attached, HEAD, Layer, Shares, TABLE};
use crate::{Config, Model, Template, Tokenizer};
use forja::io::gguf::{self, Value};
use forja::io::{Adapter, Remap, Storage, Weight, Weights};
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

/// A LoRA adapter to open with a model: a GGUF file of llama.cpp, or a directory of PEFT.
#[derive(Clone, Debug, PartialEq)]
pub struct Lora {
    pub path: PathBuf,
    /// What multiplies its change, besides the scale that it has: 1 is as it was trained.
    pub strength: f32,
}

pub struct Source {
    /// By the names of GGUF, so `--quant output=q8_0` works with both formats.
    pub weights: Weights,
    pub metadata: Metadata,
    /// The directory, if it is one of Hugging Face.
    pub dir: Option<PathBuf>,
    /// Whether the file has the table of embeddings again as the output matrix.
    tied: bool,
    /// Whether the text is a part of a model that also reads images.
    part: bool,
    /// Those that are beside the weights.
    adapters: Vec<Attached>,
}

/// Names in a layer: Hugging Face's, after `model.layers.N.`, and GGUF's, after `blk.N.`.
const IN_LAYER: [(&str, &str); 28] = [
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
    // MoE (Mixtral, Qwen2-MoE, Qwen3-MoE).
    ("block_sparse_moe.gate", "ffn_gate_inp"),
    ("mlp.gate", "ffn_gate_inp"),
    ("mlp.shared_expert.gate_proj", "ffn_gate_shexp"),
    ("mlp.shared_expert.up_proj", "ffn_up_shexp"),
    ("mlp.shared_expert.down_proj", "ffn_down_shexp"),
    ("mlp.shared_expert_gate", "ffn_gate_inp_shexp"),
    // Hy-MT2.
    ("self_attn.query_layernorm", "attn_q_norm"),
    ("self_attn.key_layernorm", "attn_k_norm"),
    // Qwen3.5.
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

/// Names in a Mamba layer: Hugging Face's, after `backbone.layers.N.`, and GGUF's, after `blk.N.`.
const MAMBA_LAYER: [(&str, &str); 6] = [
    ("norm", "attn_norm"),
    ("mixer.in_proj", "ssm_in"),
    ("mixer.conv1d", "ssm_conv1d"),
    ("mixer.x_proj", "ssm_x"),
    ("mixer.dt_proj", "ssm_dt"),
    ("mixer.out_proj", "ssm_out"),
];

/// The names in a layer of `arch`. `post_attention_layernorm` is what comes after attention in all
/// of them, but only Gemma 2 and 3 normalize there the output of attention: in the others it is the
/// input of the feed-forward layer.
fn in_layer(arch: &str) -> Vec<(&'static str, &'static str)> {
    if arch == "mamba" {
        return MAMBA_LAYER.to_vec();
    }
    let norms: &[(&str, &str)] = match arch {
        "gemma2" | "gemma3" => &[
            ("post_attention_layernorm", "post_attention_norm"),
            ("pre_feedforward_layernorm", "ffn_norm"),
            ("post_feedforward_layernorm", "post_ffw_norm"),
        ],
        "qwen35" => &[("post_attention_layernorm", "post_attention_norm")],
        _ => &[("post_attention_layernorm", "ffn_norm")],
    };
    IN_LAYER.iter().chain(norms).copied().collect()
}

/// The same for tensors that are not the weight or the bias of a module.
const ALONE: [(&str, &str); 2] = [("linear_attn.A_log", "ssm_a"), ("linear_attn.dt_bias", "ssm_dt.bias")];
const MAMBA_ALONE: [(&str, &str); 2] = [("mixer.A_log", "ssm_a"), ("mixer.D", "ssm_d")];
const OUTSIDE: [(&str, &str); 5] = [
    ("model.embed_tokens", "token_embd"),
    ("model.norm", "output_norm"),
    ("backbone.embeddings", "token_embd"),
    ("backbone.norm_f", "output_norm"),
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
/// `model.layers.0.self_attn.q_proj.weight`. `arch` is GGUF's name of the architecture. `None` if it
/// is not one of these models.
pub fn hugging_face_name(arch: &str, gguf: &str) -> Option<String> {
    if arch == "mamba" {
        for (theirs, ours) in MAMBA_ALONE {
            let layer = gguf.strip_suffix(ours).and_then(|g| g.strip_prefix("blk."));
            if let Some(layer) = layer.and_then(|l| l.strip_suffix('.')) {
                return layer.parse::<usize>().ok().map(|i| format!("backbone.layers.{i}.{theirs}"));
            }
        }
    }
    for (theirs, ours) in ALONE {
        let layer = gguf.strip_suffix(ours).and_then(|g| g.strip_prefix("blk."));
        if let Some(layer) = layer.and_then(|l| l.strip_suffix('.')) {
            return layer.parse::<usize>().ok().map(|i| format!("model.layers.{i}.{theirs}"));
        }
    }
    let (module, end) = gguf.rsplit_once('.')?;
    let Some(rest) = module.strip_prefix("blk.") else {
        let prefix = if arch == "mamba" { "backbone." } else { "model." };
        let found = OUTSIDE
            .iter()
            .find(|(theirs, ours)| *ours == module && (theirs.starts_with(prefix) || *theirs == "lm_head"))
            .or_else(|| OUTSIDE.iter().find(|(_, ours)| *ours == module));
        return found.map(|(theirs, _)| format!("{theirs}.{end}"));
    };
    let (layer, module) = rest.split_once('.')?;
    layer.parse::<usize>().ok()?;
    // Stacked or per-expert MoE weights.
    if matches!(
        module,
        "ffn_gate_up_exps" | "ffn_gate_exps" | "ffn_up_exps" | "ffn_down_exps"
    ) {
        return Some(format!("model.layers.{layer}.mlp.experts.{module}.{end}"));
    }
    if let Some((kind, expert)) = module.split_once('.')
        && expert.parse::<usize>().is_ok()
        && matches!(kind, "ffn_gate" | "ffn_up" | "ffn_down")
    {
        let proj = match kind {
            "ffn_gate" => "gate_proj",
            "ffn_up" => "up_proj",
            _ => "down_proj",
        };
        return Some(format!("model.layers.{layer}.mlp.experts.{expert}.{proj}.{end}"));
    }
    let (theirs, _) = in_layer(arch).into_iter().find(|(_, ours)| *ours == module)?;
    let root = if arch == "mamba" { "backbone" } else { "model" };
    Some(format!("{root}.layers.{layer}.{theirs}.{end}"))
}

/// From the names of Hugging Face to those of GGUF, and what GGUF stores in another way. If `tied`,
/// the output matrix is left out.
fn names(tied: bool, arch: &str, moe: bool) -> Result<Remap> {
    names_after(Remap::new(), tied, arch, moe)
}

/// Adds to `remap` the changes from the names of Hugging Face, `model.layers.0.mlp.up_proj.weight`,
/// to those that [`Model::with_config`] reads. For a language model inside a larger network: rename
/// its part to these names first.
pub fn gguf_names(remap: Remap, tied: bool) -> Result<Remap> {
    names_after(remap, tied, "", false)
}

fn names_after(mut remap: Remap, tied: bool, arch: &str, moe: bool) -> Result<Remap> {
    let escape = |s: &str| s.replace('.', "\\.");
    for (from, to) in GPTQMODEL {
        if moe && from == r"\.mlp\.(gate|up|down)\." {
            remap = remap.rename(r"\.mlp\.(up|down)\.", ".mlp.${1}_proj.")?;
        } else {
            remap = remap.rename(from, to)?;
        }
    }
    let qwen35 = arch == "qwen35";
    let mamba = arch == "mamba";
    if matches!(arch, "qwen35" | "gemma3" | "mistral3") {
        remap = remap
            // Only the text: without what reads images or guesses several tokens at once.
            .exclude("^(model\\.)?(visual|vision_tower|multi_modal_projector)\\.|^mtp\\.")?
            .rename("^model\\.language_model\\.|^language_model\\.model\\.", "model.")?
            .rename("^language_model\\.lm_head\\.", "lm_head.")?;
    }
    if qwen35 {
        for (theirs, ours) in ALONE {
            let from = format!("^model\\.layers\\.(\\d+)\\.{}$", escape(theirs));
            remap = remap.rename(&from, &format!("blk.$1.{ours}"))?;
        }
    }
    if mamba {
        for (theirs, ours) in MAMBA_ALONE {
            let from = format!("^backbone\\.layers\\.(\\d+)\\.{}$", escape(theirs));
            remap = remap.rename(&from, &format!("blk.$1.{ours}"))?;
        }
    }
    let root = if mamba { "backbone" } else { "model" };
    if !mamba {
        // MoE experts: stacked (transformers 5.x) and per-expert (Mixtral, Qwen2/3-MoE).
        remap = remap
            .rename(
                "^model\\.layers\\.(\\d+)\\.(mlp|block_sparse_moe)\\.experts\\.gate_up_proj$",
                "blk.$1.ffn_gate_up_exps.weight",
            )?
            .rename(
                "^model\\.layers\\.(\\d+)\\.(mlp|block_sparse_moe)\\.experts\\.down_proj$",
                "blk.$1.ffn_down_exps.weight",
            )?
            .rename(
                "^model\\.layers\\.(\\d+)\\.block_sparse_moe\\.experts\\.(\\d+)\\.w1\\.",
                "blk.$1.ffn_gate.$2.",
            )?
            .rename(
                "^model\\.layers\\.(\\d+)\\.block_sparse_moe\\.experts\\.(\\d+)\\.w3\\.",
                "blk.$1.ffn_up.$2.",
            )?
            .rename(
                "^model\\.layers\\.(\\d+)\\.block_sparse_moe\\.experts\\.(\\d+)\\.w2\\.",
                "blk.$1.ffn_down.$2.",
            )?
            .rename(
                "^model\\.layers\\.(\\d+)\\.mlp\\.experts\\.(\\d+)\\.gate_proj\\.",
                "blk.$1.ffn_gate.$2.",
            )?
            .rename(
                "^model\\.layers\\.(\\d+)\\.mlp\\.experts\\.(\\d+)\\.up_proj\\.",
                "blk.$1.ffn_up.$2.",
            )?
            .rename(
                "^model\\.layers\\.(\\d+)\\.mlp\\.experts\\.(\\d+)\\.down_proj\\.",
                "blk.$1.ffn_down.$2.",
            )?;
    }
    for (theirs, ours) in in_layer(arch) {
        let from = format!("^{root}\\.layers\\.(\\d+)\\.{}\\.", escape(theirs));
        remap = remap.rename(&from, &format!("blk.$1.{ours}."))?;
    }
    for (theirs, ours) in OUTSIDE {
        remap = remap.rename(&format!("^{}\\.", escape(theirs)), &format!("{ours}."))?;
    }
    if tied {
        remap = remap.exclude("^output\\.weight$")?;
    }
    // In F32, or the sums would lose what the file has.
    let whole = |t: Tensor| t.to_dtype(DType::F32);
    if arch.starts_with("gemma") {
        // They are stored as what is added to 1.
        remap = remap.map("norm\\.weight$", move |t| &whole(t) + 1.0)?;
    }
    if qwen35 {
        remap = remap
            .map("(^output|_q|_k|attn|attention)_norm\\.weight$", move |t| &whole(t) + 1.0)?
            .map("\\.ssm_a$", move |t| whole(t).exp().neg())?
            .map("\\.ssm_conv1d\\.weight$", |t| {
                let shape = [t.shape()[0], t.len() / t.shape()[0].max(1)];
                t.reshape(&shape)
            })?;
    }
    if mamba {
        remap = remap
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
fn check(weights: &Weights, config: &Json, arch: &str) -> Result<()> {
    let method = match &config["quantization_config"] {
        Json::Null => String::new(),
        q => format!(
            " (quantized with {} {})",
            q["quant_method"].as_str().unwrap_or("an unknown method"),
            q["format"].as_str().unwrap_or_default()
        ),
    };
    for name in weights.names() {
        let known = (name.ends_with(".weight")
            || name.ends_with(".bias")
            || name.ends_with(".ssm_a")
            || name.ends_with(".ssm_d"))
            && hugging_face_name(arch, name).is_some();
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
fn repeats_the_table(path: &Path, arch: &str) -> Result<bool> {
    let w = Weights::open(path)?.remap(names(false, arch, false)?)?;
    if !w.contains(HEAD) || w.info(TABLE) != w.info(HEAD) {
        return Ok(false);
    }
    Ok(w.tensor(TABLE)?.to_bytes() == w.tensor(HEAD)?.to_bytes())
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
        Source::open_with(path, setup, &[], false)
    }

    /// [`Source::open`] with adapters, whose names must be those of the files of the model: PEFT for a directory
    /// of Hugging Face, llama.cpp for a GGUF model.
    ///
    /// They stay beside the weights, which are used as they are stored. With `merge` they are added to them before
    /// quantizing, as is needed to write the model, and it is an error over GPTQ and AWQ.
    pub fn open_with(path: impl AsRef<Path>, setup: &Setup, loras: &[Lora], merge: bool) -> Result<Source> {
        let path = path.as_ref();
        let mut weights = setup.open(path)?;
        // What the adapters change of the table of embeddings and of the output matrix.
        let (mut table, mut head) = (false, false);
        let mut adapters = Vec::new();
        for lora in loras {
            let of = |e: Error| {
                let why = if let Error::Format(why) = e { why } else { e.to_string() };
                bad(format!("{}: {why}", lora.path.display()))
            };
            let adapter = Adapter::open(&lora.path).map_err(of)?;
            let hugging_face = weights.gguf().is_none();
            for name in adapter.pairs.keys().chain(adapter.whole.keys()) {
                if hugging_face == (name.starts_with("blk.") || [TABLE, HEAD].contains(&name.as_str())) {
                    return Err(of(bad(
                        "a GGUF model needs an adapter in GGUF, and a directory of Hugging Face one of PEFT: \
                         convert_lora_to_gguf.py of llama.cpp converts them",
                    )));
                }
                table |= [TABLE, "embed_tokens.weight", "backbone.embeddings.weight"].iter().any(|t| name.ends_with(t));
                head |= name == HEAD || name.ends_with("lm_head.weight");
            }
            weights = match merge {
                true => weights.lora(&adapter, lora.strength),
                false => weights.lora_apart(&adapter, lora.strength),
            }
            .map_err(of)?;
            adapters.push((lora.strength, adapter));
        }
        // With the names of the model once it is read. What `remap` does not take is not of a matrix as it is.
        let attached = |remap: &Remap| -> Vec<Attached> {
            let one = |(strength, adapter): &(f32, Adapter)| match adapter.rename(remap) {
                Ok(a) => Attached {
                    strength: *strength,
                    free: !merge && a.whole.is_empty(),
                    scales: a.pairs.iter().map(|(name, pair)| (name.clone(), pair.scale())).collect(),
                },
                Err(_) => Attached { strength: *strength, ..Attached::default() },
            };
            adapters.iter().map(one).collect()
        };
        // PEFT changes only the table, and llama.cpp does not take it.
        let shared = |weights: &Weights| match table && !weights.contains(HEAD) {
            true => Err(bad("an adapter of the table of embeddings, which is also the output matrix, is not supported")),
            false => Ok(()),
        };
        if let Some(g) = weights.gguf() {
            shared(&weights)?;
            let metadata = g.metadata.clone();
            return Ok(Source {
                weights,
                metadata,
                dir: None,
                tied: false,
                part: false,
                adapters: attached(&Remap::new()),
            });
        }
        let dir = if path.is_dir() {
            path
        } else {
            path.parent().unwrap_or(Path::new(""))
        };
        let whole = read_json(&dir.join("config.json"))?;
        let part = whole["text_config"].is_object();
        let config = config::complete(&config::text_config(whole));
        let mut metadata = config::model_metadata(&config)?;
        let arch = metadata["general.architecture"].as_str().unwrap_or_default().to_string();
        let moe = metadata.contains_key(&format!("{arch}.expert_count"));
        // If an adapter changes one of the two, they are no longer the same.
        let tied = config["tie_word_embeddings"] == true && !table && !head && repeats_the_table(path, &arch)?;
        let weights = weights.remap(names(tied, &arch, moe)?)?;
        check(&weights, &config, &arch)?;
        shared(&weights)?;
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
        metadata.extend(vocabulary::tokenizer(dir, &about, &config)?);
        Ok(Source {
            weights,
            metadata,
            dir: Some(dir.to_path_buf()),
            tied,
            part,
            adapters: attached(&names(tied, &arch, moe)?),
        })
    }

    pub fn tokenizer(&self) -> Result<Tokenizer> {
        Tokenizer::from_metadata(&self.metadata)
    }

    /// The chat template.
    pub fn template(&self) -> Result<Template> {
        Template::from_metadata(&self.metadata, &self.tokenizer()?)
    }

    /// Another chat template for this model, in Jinja.
    pub fn template_of(&self, text: &str) -> Result<Template> {
        Template::new(text, self.tokenizer()?.named_tokens(&self.metadata))
    }

    /// Decides which device holds each layer, when `--device` gives several, for sequences of up to
    /// `context` tokens with a cache stored as `cache`. [`Source::load`] then reads them there.
    pub fn place(self, setup: &Setup, context: usize, cache: Option<DType>) -> Result<Source> {
        setup.check_parts(&[])?;
        if !setup.devices.is_split() {
            return Ok(self);
        }
        let config = self.config()?;
        if config.looped.is_some() {
            return Err(bad(format!("{} cannot be shared out among devices: choose one", config.arch)));
        }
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
            let mut mamba = MambaState::default();
            Ok(Box::new(move |x| {
                let at = cache.len();
                let places = config.places(&[at], x.device());
                config.step(
                    &layer,
                    x,
                    &places,
                    &mut Shares::one(1, &mut cache, Some(&mut delta), Some(&mut mamba)),
                )
            }))
        })?;
        for m in placement.measured() {
            let (name, block, copy) = (m.device.name(), m.block, m.copy);
            eprintln!("{name}: {block:.1?} a layer and token, {copy:.1?} to copy the state both ways");
        }
        eprintln!("{placement}");
        Ok(Source { weights, ..self })
    }

    /// Changes how many times the middle of the model runs for each token, if it is one that does.
    pub fn set_loops(&mut self, loops: usize) -> Result<()> {
        let arch = self.config()?.looped.map(|_| "dory2");
        let arch = arch.ok_or_else(|| bad("the model has no layers that repeat: it takes no number of loops"))?;
        self.metadata.insert(format!("{arch}.num_loops"), Value::U32(loops as u32));
        self.config().map(|_| ())
    }

    /// The sizes of the model.
    pub fn config(&self) -> Result<Config> {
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
        let mut model = Model::with_config(&self.weights, self.config()?)?;
        model.attach(&self.adapters);
        Ok(model)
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
        let mut remap = names(self.tied, &config.arch, config.moe.is_some())?;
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

    /// The directory, if [`Source::save_as`] can write another one like it.
    pub fn calibrates(&self) -> Result<&Path> {
        match &self.dir {
            Some(_) if self.part => Err(bad("GPTQ and AWQ of a model that also reads images are not supported")),
            Some(dir) => Ok(dir),
            None => Err(bad("only a directory of Hugging Face can be written as another one")),
        }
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
        let dir = self.calibrates()?;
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
        Config::from_metadata(&config::model_metadata(config)?)
    }
}

impl Tokenizer {
    /// From a directory of Hugging Face, with `tokenizer.json` or with `vocab.json` and
    /// `merges.txt`.
    pub fn from_hugging_face(dir: &Path) -> Result<Tokenizer> {
        let path = dir.join("tokenizer_config.json");
        let about = if path.is_file() { read_json(&path)? } else { Json::Null };
        Tokenizer::from_metadata(&vocabulary::tokenizer(dir, &about, &Json::Null)?)
    }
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
    use super::vocabulary::tests::small_tokenizer;
    use super::*;

    fn small_config(kind: &str) -> Json {
        json!({"model_type": kind, "hidden_size": 16, "num_attention_heads": 2,
            "num_key_value_heads": 1, "num_hidden_layers": 1, "intermediate_size": 32,
            "max_position_embeddings": 64, "rms_norm_eps": 1e-5, "vocab_size": 12,
            "rope_theta": 500000.0, "hidden_act": "silu", "bos_token_id": 9, "eos_token_id": [8, 9]})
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
            .map(|(n, s)| (hugging_face_name("llama", n).unwrap(), tensor(s)))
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
            hugging_face_name("llama", gguf).unwrap(),
            "model.layers.11.self_attn.q_proj.weight"
        );
        assert_eq!(
            hugging_face_name("llama", "output.weight").unwrap(),
            "lm_head.weight"
        );
        for none in [
            "blk.0.other.weight",
            "blk.x.attn_q.weight",
            "rope_freqs.weight",
            "weight",
        ] {
            assert_eq!(hugging_face_name("llama", none), None, "{none}");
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
            .remap(names(false, "llama", false).unwrap())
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
}
