//! Where a model comes from: a GGUF file, or a directory of Hugging Face with `config.json`,
//! `tokenizer.json` and its weights, quantized with GPTQ, AWQ, bitsandbytes... or not.
//!
//! Inside, both look like GGUF: the weights take its names and the JSON files become its metadata,
//! so the rest of the crate knows only one format.

pub(crate) mod config;

pub use inferllm_base::Metadata;

use crate::arch::{self, Arch, Plan, whole};
use crate::delta::DeltaState;
use crate::engram;
use crate::mamba::MambaState;
use crate::model::{Attached, HEAD, INPUTS, Layer, Reader, Shares, TABLE};
use crate::{Config, Model};
use forja::io::gguf::{self, Value};
use forja::io::{Adapter, Remap, Storage, Weight, Weights};
use forja::nn::KvCache;
use forja::placement::Blocks;
use forja::{DType, Device, Error, Result, Setup, Tensor};
use inferllm_base::{Tokenizer, bad, read_json, vocabulary};
use inferllm_template::Template;
use serde_json::{Value as Json, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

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

/// How the files of a model call its weights: see [`Source::naming`]. None for GGUF.
pub struct Naming(Option<Remap>);

impl Naming {
    /// Reads an adapter for `Batch::load_adapter` of inferllm-generate, in the format of the model.
    pub fn open(&self, path: &Path) -> Result<Adapter> {
        let adapter = Adapter::open(path)?;
        of_the_format(&adapter, self.0.is_some())?;
        match &self.0 {
            Some(remap) => adapter.rename(remap),
            None => Ok(adapter),
        }
    }
}

/// An error if an adapter does not have the names of the files of the model.
fn of_the_format(adapter: &Adapter, hugging_face: bool) -> Result<()> {
    let gguf = |name: &String| ["blk.", "enc.blk.", "dec.blk."].iter().any(|start| name.starts_with(start)) || [TABLE, HEAD, "token_types.weight"].contains(&name.as_str());
    match adapter.pairs.keys().chain(adapter.whole.keys()).any(|name| hugging_face == gguf(name)) {
        true => Err(bad(
            "a GGUF model needs an adapter in GGUF, and a directory of Hugging Face one of PEFT: \
             convert_lora_to_gguf.py of llama.cpp converts them",
        )),
        false => Ok(()),
    }
}

pub struct Source {
    /// By the names of GGUF, so `--quant output=q8_0` works with both formats.
    pub weights: Weights,
    pub metadata: Metadata,
    /// The directory, if it is one of Hugging Face.
    pub dir: Option<PathBuf>,
    /// Its `config.json`.
    config: Json,
    /// Whether the file has the table of embeddings again as the output matrix.
    tied: bool,
    /// Whether the text is a part of a model that also reads images.
    part: bool,
    /// Those that are beside the weights.
    adapters: Vec<Attached>,
    /// The bytes that the caches will take in all.
    state: usize,
    /// In how many layers, the first ones, the experts are on the CPU. `None` for as few as possible.
    experts: Option<usize>,
    /// Whether a GPU computes the layers of the CPU for long inputs.
    lend: bool,
    /// Whether a GPU keeps copies of experts of the CPU.
    copies: bool,
    /// The matrices that Sentence Transformers keeps in files of their own, by their names in GGUF.
    dense: Vec<(String, Tensor)>,
}

/// Whether a weight, without the number of its layer, is of one of the experts: all together, or one by one as in the first
/// Mixtral, `ffn_up.3.weight`.
fn is_expert(name: &str) -> bool {
    let numbered = |rest: &str| rest.starts_with(|c: char| c.is_ascii_digit());
    name.contains("_exps.") || ["ffn_gate.", "ffn_up.", "ffn_down."].iter().any(|p| name.strip_prefix(p).is_some_and(numbered))
}

/// The memory that computing takes besides the weights and the caches.
pub(crate) const WORK: usize = 256 << 20;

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
    let arch = arch::named(arch)?;
    let root = arch.root;
    for (theirs, ours) in arch.alone {
        let layer = gguf.strip_suffix(ours).and_then(|g| g.strip_prefix("blk."));
        if let Some(layer) = layer.and_then(|l| l.strip_suffix('.')) {
            return layer.parse::<usize>().ok().map(|i| format!("{root}.layers.{i}.{theirs}"));
        }
    }
    let (module, end) = gguf.rsplit_once('.')?;
    for (theirs, ours, modules) in arch.sides {
        if let Some((layer, module)) = module.strip_prefix(ours).and_then(|m| m.strip_prefix('.')?.split_once('.')) {
            let (name, _) = modules.iter().find(|(_, ours)| *ours == module)?;
            return layer.parse::<usize>().ok().map(|i| format!("{theirs}.{i}.{name}.{end}"));
        }
    }
    let Some(rest) = module.strip_prefix("blk.") else {
        let found = arch.outside.iter().find(|(_, ours)| *ours == module);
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
    let (theirs, _) = arch.layer.iter().copied().flatten().find(|(_, ours)| *ours == module)?;
    Some(format!("{root}.layers.{layer}.{theirs}.{end}"))
}

/// Those of the queries.
fn heads_of(metadata: &Metadata, arch: &Arch) -> usize {
    metadata.get(&format!("{}.attention.head_count", arch.name)).and_then(Value::as_u64).unwrap_or(0) as usize
}

/// Where [`Source::open_with`] tells [`names`] that the table of embeddings has the name of the part of T5 that reads.
const TABLE_OF_READER: &str = "table_of_reader";

/// From the names of Hugging Face to those of GGUF, and what GGUF stores in another way. If `tied`,
/// the output matrix is left out. `heads` are those of the queries, and `config` is `config.json`.
fn names(tied: bool, arch: &Arch, moe: bool, heads: usize, config: &Json) -> Result<Remap> {
    let mut remap = Remap::new();
    // Layers that guess several tokens at once come after the others. What is left out goes by its new name, if it has one.
    let (layers, more) = (config["num_hidden_layers"].as_u64().unwrap_or(0), config["num_nextn_predict_layers"].as_u64());
    for i in layers..layers + more.unwrap_or(0).min(8) {
        remap = remap.exclude(&format!("^(model\\.layers|blk)\\.{i}\\."))?;
    }
    if config[TABLE_OF_READER] == true {
        remap = remap.rename("^encoder\\.embed_tokens\\.", "shared.")?;
    }
    let remap = names_after(remap, tied, arch, moe, config)?;
    if !arch.by_head {
        return Ok(remap);
    }
    remap.map("\\.attn_qkv\\.(weight|bias)$", move |t| {
        let shape = t.shape().to_vec();
        let columns: usize = shape[1..].iter().product();
        t.reshape(&[heads, 3, shape[0] / heads / 3, columns]).permute(&[1, 0, 2, 3]).reshape(&shape)
    })
}

/// Adds to `remap` the changes from the names of Hugging Face, `model.layers.0.mlp.up_proj.weight`,
/// to those that [`Model::with_config`] reads. For a language model inside a larger network: rename
/// its part to these names first.
pub fn gguf_names(remap: Remap, tied: bool) -> Result<Remap> {
    names_after(remap, tied, arch::usual(), false, &Json::Null)
}

fn names_after(mut remap: Remap, tied: bool, arch: &Arch, moe: bool, config: &Json) -> Result<Remap> {
    let escape = |s: &str| s.replace('.', "\\.");
    for (from, to) in GPTQMODEL {
        if moe && from == r"\.mlp\.(gate|up|down)\." {
            remap = remap.rename(r"\.mlp\.(up|down)\.", ".mlp.${1}_proj.")?;
        } else {
            remap = remap.rename(from, to)?;
        }
    }
    let root = arch.root;
    remap = (arch.first)(remap)?;
    if root == "model" {
        // Files of a model without its output, such as those that give vectors, have no prefix.
        remap = remap.rename("^(layers|embed_tokens|norm)\\.", "model.$1.")?;
    }
    if !arch.outer.is_empty() {
        remap = remap
            // Only the text: without what reads images or guesses several tokens at once.
            .exclude("^(model\\.)?(visual|vision_tower|multi_modal_projector)\\.|^mtp\\.")?
            .rename("^model\\.language_model\\.|^language_model\\.model\\.", "model.")?
            .rename("^language_model\\.lm_head\\.", "lm_head.")?;
    }
    for (theirs, ours) in arch.alone {
        let from = format!("^{root}\\.layers\\.(\\d+)\\.{}$", escape(theirs));
        remap = remap.rename(&from, &format!("blk.$1.{ours}"))?;
    }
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
    for (theirs, ours) in arch.layer.iter().copied().flatten() {
        let from = format!("^{root}\\.layers\\.(\\d+)\\.{}\\.", escape(theirs));
        remap = remap.rename(&from, &format!("blk.$1.{ours}."))?;
    }
    for (theirs, ours, modules) in arch.sides {
        for (module, name) in *modules {
            let from = format!("^{}\\.(\\d+)\\.{}\\.", escape(theirs), escape(module));
            remap = remap.rename(&from, &format!("{ours}.$1.{name}."))?;
        }
    }
    for (theirs, ours) in arch.outside {
        remap = remap.rename(&format!("^{}\\.", escape(theirs)), &format!("{ours}."))?;
    }
    if tied {
        remap = remap.exclude("^output\\.weight$")?;
    }
    let offset = arch.norm_offset;
    if offset != 0.0 {
        remap = remap.map("norm\\.weight$", move |t| &whole(t) + offset)?;
    }
    (arch.remap)(remap, config)?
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
            || name.ends_with(".scale")
            || name.ends_with(".ssm_a")
            || name.ends_with(".ssm_d")
            || name.ends_with(".ffn_norm")
            || name.ends_with(".exp_probs_b"))
            && (hugging_face_name(arch, name).is_some() || name == INPUTS || engram::is_piece(name));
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
fn repeats_the_table(path: &Path, arch: &Arch, config: &Json) -> Result<bool> {
    let w = Weights::open(path)?.remap(names(false, arch, false, 0, config)?)?;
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

/// The two halves of `axis`, as they are stored. In blocks, it cannot be the last axis.
fn halves(t: &Tensor, axis: usize) -> [Tensor; 2] {
    let mut shape = t.shape().to_vec();
    let bytes = t.to_bytes();
    let half = bytes.len() / shape[..axis].iter().product::<usize>() / 2;
    shape[axis] /= 2;
    [0, 1].map(|i| {
        let part: Vec<u8> = bytes.chunks(half).skip(i).step_by(2).flatten().copied().collect();
        Tensor::from_bytes(&part, &shape, t.dtype(), &Device::cpu())
    })
}

/// Whether llama.cpp only works with a tensor in F32, as it does with all the vectors: the same that its converter keeps so.
fn only_f32(name: &str) -> bool {
    let Some(module) = name.strip_suffix(".weight") else { return true };
    let whole = ["_norm", ".ffn_gate_inp", ".ffn_gate_inp_shexp", ".ssm_conv1d", ".shortconv.conv"];
    whole.iter().any(|end| module.ends_with(end)) || matches!(module, "position_embd" | "token_types")
}

/// Puts in one the matrices of the experts that are one by one, `blk.0.ffn_up.3.weight`: llama.cpp only reads
/// `blk.0.ffn_up_exps.weight`. Their bytes are the same.
fn stack_experts(tensors: &mut BTreeMap<String, Tensor>) -> Result<()> {
    let first = |n: &String| n.strip_suffix(".0.weight").filter(|n| n.starts_with("blk.")).map(str::to_string);
    for module in tensors.keys().filter_map(first).collect::<Vec<_>>() {
        let (mut bytes, mut count, mut kind) = (Vec::new(), 0, None);
        while let Some(t) = tensors.remove(&format!("{module}.{count}.weight")) {
            let this = (t.dtype(), t.shape().to_vec());
            if *kind.get_or_insert_with(|| this.clone()) != this {
                return Err(bad(format!("{module}: experts of different types or shapes, which GGUF has in one matrix")));
            }
            bytes.extend(t.to_bytes());
            count += 1;
        }
        let (dtype, shape) = kind.expect("the first one is there");
        let shape = [&[count], &shape[..]].concat();
        tensors.insert(format!("{module}_exps.weight"), Tensor::from_bytes(&bytes, &shape, dtype, &Device::cpu()));
    }
    Ok(())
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
            of_the_format(&adapter, weights.gguf().is_none()).map_err(of)?;
            for name in adapter.pairs.keys().chain(adapter.whole.keys()) {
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
        // PEFT changes only the table, and llama.cpp does not take it. Models that do not write have no such matrix.
        let writes = |metadata: &Metadata| {
            let causal = |arch: &str| metadata.get(&format!("{arch}.attention.causal")).and_then(Value::as_bool);
            metadata.get("general.architecture").and_then(Value::as_str).and_then(causal) != Some(false)
        };
        let shared = |weights: &Weights, metadata: &Metadata| match table && !weights.contains(HEAD) && writes(metadata) {
            true => Err(bad("an adapter of the table of embeddings, which is also the output matrix, is not supported")),
            false => Ok(()),
        };
        if let Some(g) = weights.gguf() {
            shared(&weights, &g.metadata)?;
            let mut metadata = g.metadata.clone();
            // llama.cpp's converter says that StableLM goes in parallel whenever `config.json` does not say it, and looks at
            // the second norm, which only those in series have.
            if weights.contains("blk.0.ffn_norm.weight") {
                metadata.entry("stablelm.use_parallel_residual".into()).and_modify(|v| *v = Value::Bool(false));
            }
            return Ok(Source {
                weights,
                metadata,
                dir: None,
                config: Json::Null,
                tied: false,
                part: false,
                adapters: attached(&Remap::new()),
                state: 0,
                experts: None,
                lend: true,
                copies: false,
                dense: Vec::new(),
            });
        }
        let dir = if path.is_dir() {
            path
        } else {
            path.parent().unwrap_or(Path::new(""))
        };
        let whole = read_json(&dir.join("config.json"))?;
        let part = whole["text_config"].is_object();
        let mut config = config::complete(&config::text_config(whole));
        if let Some(name) = config["architectures"][0].as_str().filter(|name| name.ends_with("Model") && weights.contains("classifier.weight")) {
            // The first rerankers of Jina do not say that they have it.
            config["architectures"][0] = format!("{name}ForSequenceClassification").into();
        }
        // Files of T5 without the part that writes may have the table by its other name.
        config[TABLE_OF_READER] = (weights.contains("encoder.embed_tokens.weight") && !weights.contains("shared.weight")).into();
        let mut metadata = config::model_metadata(&config)?;
        let arch = metadata["general.architecture"].as_str().and_then(arch::named).expect("it was translated");
        let moe = metadata.contains_key(&format!("{}.expert_count", arch.name));
        let heads = heads_of(&metadata, arch);
        // If an adapter changes one of the two, they are no longer the same.
        let tied = config["tie_word_embeddings"] == true && !table && !head && repeats_the_table(path, arch, &config)?;
        for (theirs, ours) in arch::CONSTANTS {
            let (key, end) = (format!("{}.{ours}", arch.name), format!(".ple_embedding.{theirs}"));
            let found = weights.names().find(|name| name.ends_with(&end)).map(str::to_string);
            let (Some(name), true) = (found, metadata.contains_key(&key)) else { continue };
            let t = weights.tensor_on(&name, &Device::cpu())?;
            if t.dtype() != DType::I64 {
                return Err(bad(format!("{name} is {:?}, and not I64", t.dtype())));
            }
            let all = t.to_bytes().as_chunks().0.iter().map(|b| Value::U64(u64::from_le_bytes(*b))).collect();
            metadata.insert(key, Value::Array(all));
        }
        let weights = weights.remap(names(tied, arch, moe, heads, &config)?)?;
        check(&weights, &config, arch.name)?;
        shared(&weights, &metadata)?;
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
        let (pooling, dense) = config::modules(dir, arch)?;
        metadata.extend(pooling);
        Ok(Source {
            weights,
            metadata,
            dir: Some(dir.to_path_buf()),
            tied,
            part,
            adapters: attached(&names(tied, arch, moe, heads, &config)?),
            config,
            state: 0,
            experts: None,
            lend: true,
            copies: false,
            dense,
        })
    }

    /// What the model calls its weights in its files, to read adapters for it when it is already loaded.
    pub fn naming(&self) -> Result<Naming> {
        let remap = match &self.dir {
            None => None,
            Some(_) => {
                let arch = self.metadata["general.architecture"].as_str().and_then(arch::named).expect("it was translated");
                let moe = self.metadata.contains_key(&format!("{}.expert_count", arch.name));
                Some(names(self.tied, arch, moe, heads_of(&self.metadata, arch), &self.config)?)
            }
        };
        Ok(Naming(remap))
    }

    pub fn tokenizer(&self) -> Result<Tokenizer> {
        Tokenizer::from_metadata(&self.metadata)
    }

    /// The text that models such as Qwen3-Reranker read for a pair, for [`Tokenizer::pair`].
    pub fn pairs(&self) -> Option<&str> {
        self.metadata.get("tokenizer.chat_template.rerank").and_then(Value::as_str)
    }

    /// The chat template.
    pub fn template(&self) -> Result<Template> {
        Template::from_metadata(&self.metadata, &self.tokenizer()?)
    }

    /// Another chat template for this model: in Jinja, or one of [`inferllm_template::names`].
    pub fn template_of(&self, text: &str) -> Result<Template> {
        Template::of(text, self.tokenizer()?.named_tokens(&self.metadata))
    }

    /// Decides which device holds each layer, when `--device` gives several, for sequences of up to
    /// `context` tokens with a cache stored as `cache`. [`Source::load`] then reads them there.
    pub fn place(mut self, setup: &Setup, context: usize, cache: Option<DType>) -> Result<Source> {
        setup.check_parts(&[])?;
        let config = self.config()?;
        config.check_cache(cache.unwrap_or(DType::F32))?;
        let (kind, positions) = (cache.unwrap_or(DType::F32), context.max(64));
        let global = config.cached().map(|head| kind.bytes(config.kv_heads * head * positions));
        // shortcut: all the layers count as the largest ones, with a cache of their own, when forja takes a state for each one.
        let local = config.local_heads.map_or([0; 2], |(kv_heads, head)| [kind.bytes(kv_heads * head * positions); 2]);
        let each = [0, 1].map(|i| global[i].max(local[i]));
        self.state = each.iter().sum::<usize>() * config.caching();
        // As in llama.cpp, asking for the experts of a model without them changes nothing.
        if !setup.devices.is_split() && (self.experts.is_none() || config.moe.is_none()) {
            return Ok(self);
        }
        if config.looped.is_some() || !config.within.is_empty() {
            return Err(bad(format!("{} cannot be shared out among devices: choose one", config.arch)));
        }
        let mut blocks = Blocks::new("blk.")
            .output(["output.".to_string(), format!("{}.", config.last_norm)])
            .state(each);
        // The CPU reads the rows of these tables.
        let mut host = vec![INPUTS.to_string()];
        host.extend(self.weights.names().filter(|name| engram::is_piece(name)).map(str::to_string));
        match self.weights.contains(HEAD) {
            true => host.push(TABLE.into()),
            false => blocks = blocks.tied(TABLE),
        }
        blocks = blocks.host(host);
        if config.moe.is_some() {
            blocks = blocks.apart(is_expert, self.experts);
        }
        let state = [1, config.wide()];
        let (weights, placement) = setup.place(self.weights, &blocks, &state, |w| {
            // The last layer of a group of Qwen3.5 has attention, whose cache grows: the others are
            // counted as if they were like the first.
            let (layer, config) = (Layer::load(&Reader::new(w), 0, &config, 0)?, config.clone());
            let mut cache = cache.map_or_else(KvCache::new, KvCache::with_dtype);
            let mut delta = DeltaState::default();
            let mut mamba = MambaState::default();
            Ok(Box::new(move |x| {
                let at = cache.len();
                let places = config.places(&[at], x.device());
                let mut shares = Shares::one(1, &mut cache, Some(&mut delta), Some(&mut mamba));
                shares.inputs = (config.layer_inputs > 0).then(|| Tensor::zeros(&[1, config.layer_inputs], x.device()));
                if let Some(e) = config.engram.as_ref().filter(|_| layer.engram.is_some()) {
                    shares.inputs = Some(Tensor::zeros(&[1, e.width()], x.device()));
                }
                config.step(&layer, x, &places, &mut shares)
            }))
        })?;
        for m in placement.measured() {
            let (name, block, copy) = (m.device.name(), m.block, m.copy);
            eprintln!("{name}: {block:.1?} a layer and token, {copy:.1?} to copy the state both ways");
        }
        eprintln!("{placement}");
        Ok(Source { weights, ..self })
    }

    /// Keeps the experts of the first `layers` layers on the CPU and the rest of them where [`Source::place`] puts it. Without
    /// this it takes out as few as needed for all the rest to fit in the devices before the CPU, as in `cuda:0+cpu`.
    pub fn experts_on_cpu(&mut self, layers: usize) {
        self.experts = Some(layers);
    }

    /// Keeps the CPU computing its layers with long inputs too. Otherwise, with layers on a GPU and on the CPU, as in
    /// `cuda:0+cpu`, the GPU also computes those of the CPU when it reads 32 tokens or more: their weights go there
    /// one after another, from the memory or the file, if there is room for three. Experts go one by one, if they get
    /// as many tokens.
    pub fn keep_layers(&mut self) {
        self.lend = false;
    }

    /// Has the GPU that computes the rest of their layers keep copies of the experts of the CPU that are used the most, in
    /// the memory that the caches leave. Not with [`Source::keep_layers`].
    ///
    /// Which ones depends on what the model read before, and the two devices may not round the same: so may the text.
    pub fn copy_experts(&mut self) {
        self.copies = true;
    }

    /// Changes how many times the middle of the model runs for each token, if it is one that does.
    pub fn set_loops(&mut self, loops: usize) -> Result<()> {
        let config = self.config()?;
        if config.looped.is_none() {
            return Err(bad("the model has no layers that repeat: it takes no number of loops"));
        }
        self.metadata.insert(format!("{}.num_loops", config.arch), Value::U32(loops as u32));
        self.config().map(|_| ())
    }

    /// The sizes of the model.
    pub fn config(&self) -> Result<Config> {
        let mut config = Config::from_metadata(&self.metadata)?;
        if arch::named(&config.arch).is_some_and(|a| a.plan.is_some()) {
            Plan::check_shapes(&self.weights, &config)?;
        }
        if self.dir.is_some() {
            // The rows of queries and keys are read as they are: reordering them, as the converter
            // to GGUF does, would open the weights that are in blocks.
            config.rope.interleaved &= arch::named(&config.arch).expect("it was read").same_rows;
        }
        Ok(config)
    }

    /// Reads the weights.
    pub fn load(&self) -> Result<Model> {
        let mut model = Model::whole(&self.weights, self.config()?)?;
        model.attach(&self.adapters);
        model.add_dense(&self.dense);
        if let Some(memory) = Device::cpu().free_memory() {
            let room = (memory.free as usize).saturating_sub(self.state + WORK);
            let gib = |bytes: usize| bytes as f64 / (1u64 << 30) as f64;
            if let Some((_, all)) = model.keep_experts(room) {
                eprintln!(
                    "the memory does not hold the model with a full cache: of its {:.1} GiB of experts, those used the most stay there while they fit, and the others are read from the file",
                    gib(all)
                );
            }
            if let Some((layers, bytes)) = model.page(room) {
                eprintln!(
                    "the memory does not hold the model: {layers} of its layers, {:.1} GiB, are read from the file in every step",
                    gib(bytes)
                );
            }
        }
        if self.lend {
            let layers = model.config.layers;
            let room = |gpu: &Device, there: usize| {
                let free = gpu.free_memory()?.free as usize;
                Some(free.saturating_sub(self.state / layers * there + WORK))
            };
            match model.lend(room) {
                Some(false) => {
                    eprintln!("the GPU has no room to read long texts for the layers of the CPU, which will do it itself");
                }
                Some(true) if self.copies => {
                    if let Some((most, all)) = model.copy_experts(room) {
                        let gib = |bytes: usize| bytes as f64 / (1u64 << 30) as f64;
                        eprintln!(
                            "the GPU has room for {:.1} of the {:.1} GiB of experts of the CPU: it gets copies of those used the most",
                            gib(most),
                            gib(all)
                        );
                    }
                }
                _ => {}
            }
        }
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
        let arch = arch::named(&config.arch).expect("it was read");
        let mut remap = names(self.tied, arch, config.moe.is_some(), config.heads, &self.config)?;
        if config.rope.interleaved && !arch.same_rows {
            let (heads, kv_heads) = (config.heads, config.kv_heads);
            remap = remap
                .map("\\.attn_q\\.", move |t| interleave(t, heads))?
                .map("\\.attn_k\\.", move |t| interleave(t, kv_heads))?;
        }
        let weights = self.weights.to(&Device::cpu()).remap(remap)?;
        let mut tensors: BTreeMap<String, Tensor> = self.dense.into_iter().collect();
        for name in weights.names() {
            if engram::is_piece(name) {
                continue;
            }
            let Weight::Tensor(t) = weights.weight(name)? else {
                let storage = weights.info(name).and_then(|i| i.loads);
                let storage = storage.map_or("its type".into(), |s| s.to_string());
                return Err(bad(format!(
                    "{name}: GGUF has no {storage}, choose another with --quant"
                )));
            };
            // llama.cpp has in two the matrix of Granite whose first half is the gate.
            if let ("granitehybrid", Some(layer)) = (arch.name, name.strip_suffix(".ffn_up.weight")) {
                let (w, half) = (weights.weight(name)?, t.shape()[0] / 2);
                for (part, at) in [("gate", 0), ("up", half)] {
                    let Weight::Tensor(t) = w.rows(at, half)? else { unreachable!("it was one") };
                    tensors.insert(format!("{layer}.ffn_{part}.weight"), t);
                }
                continue;
            }
            let t = if t.rank() == 1 || only_f32(name) {
                t.to_dtype(DType::F32)
            } else {
                t
            };
            if let (Some(layer), Some(s)) = (name.strip_suffix(".indexer.qk_proj.weight"), config.sparse) {
                let w = Weight::Tensor(t);
                for (part, at, rows) in [("q", 0, s.heads * s.key), ("k", s.heads * s.key, s.key)] {
                    tensors.insert(format!("{layer}.indexer.{part}_proj.weight"), w.rows(at, rows)?.tensor());
                }
                continue;
            }
            if let Some(layer) = name.strip_suffix(".attn_kv_b.weight") {
                let halves = crate::latent::halves(&t, &config)?;
                tensors.extend(halves.map(|(part, t)| (format!("{layer}.{part}.weight"), t)));
                continue;
            }
            // What llama.cpp has in two: the gate and what it multiplies.
            let axis = match name.rsplit_once('.').map_or("", |(module, _)| module) {
                module if module.ends_with(".ffn_gate_up_exps") => Some((1, "ffn_gate_up_exps", "exps")),
                // The newer graph of Granite has them in one.
                module if module.ends_with(".ffn_up_shexp") && arch.name != "granite_swa" && !weights.contains(&name.replace("_up_", "_gate_")) => {
                    Some((0, "ffn_up_shexp", "shexp"))
                }
                _ => None,
            };
            if let Some((axis, both, kind)) = axis {
                let names = ["gate", "up"].map(|half| name.replace(both, &format!("ffn_{half}_{kind}")));
                tensors.extend(names.into_iter().zip(halves(&t, axis)));
                continue;
            }
            tensors.insert(name.to_string(), t);
        }
        if let Some(table) = engram::join(&weights)? {
            tensors.insert(INPUTS.into(), table);
        }
        stack_experts(&mut tensors)?;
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
        let has = |name: &str| self.weights.contains(&format!("blk.0.{name}.weight"));
        let joined = has("attn_qkv") || (has("ffn_up") && !has("ffn_gate"));
        match &self.dir {
            Some(_) if joined => Err(bad("GPTQ and AWQ of a model with several matrices in one are not supported")),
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

    /// That of the tests of inferllm_base::vocabulary.
    fn small_tokenizer() -> Json {
        json!({
            "added_tokens": [{"id": 7, "content": "<tool>", "special": false},
                {"id": 8, "content": "<|end|>", "special": false},
                {"id": 9, "content": "<s>", "special": true}],
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"}}, {"type": "ByteLevel", "use_regex": false}]},
            "post_processor": {"type": "Sequence", "processors": [{"type": "ByteLevel"},
                {"type": "TemplateProcessing", "single": [
                    {"SpecialToken": {"id": "<s>", "type_id": 0}},
                    {"Sequence": {"id": "A", "type_id": 0}}]}]},
            "model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "Ġ": 2, "ab": 3, "Ġab": 4, "1": 5},
                "merges": [["a", "b"], "Ġ ab"]},
        })
    }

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
    fn what_llama_cpp_has_in_f32() {
        assert!(["blk.1.ssm_a", "blk.1.ssm_conv1d.weight", "blk.0.shortconv.conv.weight", "blk.0.ffn_gate_inp.weight", "blk.0.attn_q.bias"].into_iter().all(only_f32));
        assert!(!["blk.1.ssm_in.weight", "blk.0.ffn_gate_exps.weight", "token_embd.weight"].into_iter().any(only_f32));
    }

    #[test]
    fn experts_go_in_one_matrix() {
        let one = |e: usize| {
            let t = Tensor::from_vec((0..128).map(|i| ((i * (e + 3)) as f32).sin()).collect(), &[2, 64], &Device::cpu());
            t.to_dtype(DType::Q8_0)
        };
        let name = |e: usize| format!("blk.3.ffn_up.{e}.weight");
        let mut all: BTreeMap<String, Tensor> = (0..12).map(|e| (name(e), one(e))).collect();
        all.insert("blk.3.ffn_up_shexp.weight".into(), one(20));
        stack_experts(&mut all).unwrap();
        assert!(all.keys().eq(["blk.3.ffn_up_exps.weight", "blk.3.ffn_up_shexp.weight"]));
        let whole = &all["blk.3.ffn_up_exps.weight"];
        assert_eq!((whole.shape(), whole.dtype()), (&[12, 2, 64][..], one(0).dtype()));
        // The tenth goes after the ninth, and not after the first.
        assert_eq!(whole.to_bytes(), (0..12).flat_map(|e| one(e).to_bytes()).collect::<Vec<_>>());
        let mut mixed = [(name(0), one(0)), (name(1), one(1).to_dtype(DType::F32))].into();
        assert!(stack_experts(&mut mixed).is_err());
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
            .remap(names(false, arch::usual(), false, 0, &Json::Null).unwrap())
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
