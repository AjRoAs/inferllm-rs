//! What each architecture has of its own: one file in `arch/` for each, and the list of all of them here. The rest of
//! the crate asks for these fields, and never which architecture it is.
//!
//! To add one, see `docs/ARQUITECTURAS.md`.

mod arcee;
mod bert;
mod cohere2;
mod cohere2moe;
mod command_r;
mod deepseek2;
mod dory2;
mod dots1;
mod ernie4_5;
mod ernie4_5_moe;
mod eurobert;
mod exaone4;
mod exaone_moe;
mod external;
mod falcon_h1;
mod flint;
mod dream;
mod llada;
mod llada_moe;
mod rnd1;
mod gemma;
mod gemma2;
mod gemma3;
mod gemma4;
mod gemma_embedding;
mod glm4;
mod glm4moe;
mod gpt_oss;
mod gptneox;
mod granite;
mod granitemoe;
mod granitehybrid;
mod granite_swa;
mod jamba;
mod jina_bert_v2;
mod jina_bert_v3;
mod hunyuan_dense;
mod hunyuan_moe;
mod hy_v3;
mod lfm2;
mod lfm2moe;
mod lfm3;
mod llama;
mod mamba;
mod mamba2;
mod mellum;
mod minimax_m2;
mod mistral3;
mod mistral4;
mod modern_bert;
mod nemotron;
mod neo_bert;
mod nomic_bert_moe;
mod nomic_bert;
mod olmo;
mod olmo2;
mod olmoe;
mod phi2;
mod phi3;
mod qwen2;
mod qwen2moe;
mod qwen3;
mod qwen35;
mod qwen35moe;
mod qwen3moe;
mod qwen3next;
mod qwen4exp;
mod rwkv7;
mod seed_oss;
mod smollm3;
mod stablelm;
mod starcoder2;
mod t5;
mod t5encoder;

pub use external::load_architecture;
pub(crate) use external::Plan;
pub(crate) use qwen4exp::CONSTANTS;
pub(crate) use t5::reads_only;

use crate::model::{Config, Masked, NormKind};
use crate::source::Metadata;
use crate::source::config::{self, Pairs, Settings, Windows};
use forja::io::Remap;
use forja::io::gguf::Value;
use forja::{DType, Error, Result, Tensor};
use serde_json::Value as Json;

static ALL: [&Arch; 73] = [
    &llama::ARCH,
    &mistral3::ARCH,
    &mistral4::ARCH,
    &qwen2::ARCH,
    &qwen3::ARCH,
    &qwen2moe::ARCH,
    &qwen3moe::ARCH,
    &mellum::ARCH,
    &flint::ARCH,
    &qwen3next::ARCH,
    &qwen35::ARCH,
    &qwen35moe::ARCH,
    &qwen4exp::ARCH,
    &gemma::ARCH,
    &gemma2::ARCH,
    &gemma3::ARCH,
    &gemma4::ARCH,
    &hunyuan_dense::ARCH,
    &hunyuan_moe::ARCH,
    &hy_v3::ARCH,
    &minimax_m2::ARCH,
    &mamba::ARCH,
    &mamba2::ARCH,
    &rwkv7::ARCH,
    &granitehybrid::ARCH,
    &falcon_h1::ARCH,
    &jamba::ARCH,
    &lfm2::ARCH,
    &lfm2moe::ARCH,
    &lfm3::ARCH,
    &dory2::ARCH,
    &granite::ARCH,
    &smollm3::ARCH,
    &ernie4_5::ARCH,
    &seed_oss::ARCH,
    &arcee::ARCH,
    &phi3::ARCH,
    &glm4::ARCH,
    &exaone4::ARCH,
    &exaone_moe::ARCH,
    &olmo::ARCH,
    &olmo2::ARCH,
    &command_r::ARCH,
    &cohere2::ARCH,
    &phi2::ARCH,
    &stablelm::ARCH,
    &gptneox::ARCH,
    &starcoder2::ARCH,
    &nemotron::ARCH,
    &deepseek2::ARCH,
    &glm4moe::ARCH,
    &dots1::ARCH,
    &olmoe::ARCH,
    &granitemoe::ARCH,
    &granite_swa::ARCH,
    &ernie4_5_moe::ARCH,
    &cohere2moe::ARCH,
    &gpt_oss::ARCH,
    &bert::ARCH,
    &nomic_bert::ARCH,
    &modern_bert::ARCH,
    &eurobert::ARCH,
    &gemma_embedding::ARCH,
    &jina_bert_v2::ARCH,
    &jina_bert_v3::ARCH,
    &t5::ARCH,
    &t5encoder::ARCH,
    &neo_bert::ARCH,
    &nomic_bert_moe::ARCH,
    &dream::ARCH,
    &llada::ARCH,
    &llada_moe::ARCH,
    &rnd1::ARCH,
];

/// Names of Hugging Face and what GGUF calls the same.
pub(crate) type Names = &'static [(&'static str, &'static str)];

pub(crate) struct Arch {
    /// In GGUF.
    pub name: &'static str,
    /// What `model_type` says of it in `config.json`.
    pub hugging_face: &'static [&'static str],
    /// The `model_type` of the models that also read images, and what their text is if they do not say it.
    pub outer: Names,

    /// The settings of a GGUF file.
    pub build: fn(&Keys) -> Result<Config>,
    /// Neighbouring values of a head rotate together, and not those of its two halves. It is ggml's normal mode:
    /// the converter reorders the rows of queries and keys for it.
    pub interleaved: bool,
    /// The files of Hugging Face have those rows in the same order, and the converter leaves them.
    pub same_rows: bool,

    /// Adds to `config.json` what the class of transformers takes for the keys that are not there.
    pub defaults: fn(&mut Json),
    /// `config.json` in the keys of GGUF. The next fields are for [`config::usual`].
    pub translate: fn(&Arch, &Json) -> Result<Metadata>,
    /// The keys that name the activation, and what they may say.
    pub activations: &'static [(&'static str, &'static [&'static str])],
    /// `attn_qkv` has in Hugging Face the rows of each head together, and in GGUF all those of the queries first.
    pub by_head: bool,
    /// The epsilon of the norms in `config.json`, and in GGUF, whose files may have the other one too.
    pub norm_eps: (&'static str, &'static str),
    /// Layers with a window may have other positions than the rest.
    pub local_rope: bool,
    /// Only a part of each head may rotate.
    pub partial_rope: bool,
    /// Queries may grow with the position.
    pub query_growth: bool,
    /// Another base for the positions, in place of the scaling that the file asks for.
    pub rope_base: fn(&Settings) -> Result<Option<f64>>,
    /// Which layers have a window, by the number of layers.
    pub windows: fn(&Json, usize) -> Result<Windows>,
    /// Keys that only it has.
    pub extra: fn(&Settings) -> Result<Pairs>,

    /// Where Hugging Face has the layers.
    pub root: &'static str,
    /// The modules of a layer, after `model.layers.N.` and `blk.N.`.
    pub layer: &'static [Names],
    /// The layers of a model with two kinds of them: where each name has them, and their modules.
    pub sides: &'static [(&'static str, &'static str, Names)],
    /// Tensors of a layer that are not the weight or the bias of a module.
    pub alone: Names,
    pub outside: Names,
    /// What GGUF adds to the weights of the norms.
    pub norm_offset: f32,
    /// Each token also sees those after it, so the model does not write, or does it by diffusion.
    pub both_ways: bool,
    /// The heads of the keys may depend on the layer: those without attention have 0. See `Recurrent::instead`.
    pub kv_heads_by_layer: bool,
    /// Changes of the names of Hugging Face that go before all the others.
    pub first: fn(Remap) -> Result<Remap>,
    /// What else GGUF stores in another way, with `config.json`.
    pub remap: fn(Remap, &Json) -> Result<Remap>,
    /// What a file of `--arch` changes of all this.
    pub plan: Option<&'static Plan>,
}

impl Arch {
    /// That of LLaMA without anything else, to start from.
    const USUAL: Arch = Arch {
        name: "",
        hugging_face: &[],
        outer: &[],
        build: Config::usual,
        interleaved: false,
        same_rows: false,
        by_head: false,
        kv_heads_by_layer: false,
        both_ways: false,
        first: Ok,
        defaults: |_| {},
        translate: config::usual,
        activations: &[("hidden_act", &["silu"]), ("hidden_activation", &["silu"])],
        norm_eps: ("rms_norm_eps", RMS_EPS),
        local_rope: false,
        partial_rope: false,
        query_growth: false,
        rope_base: |_| Ok(None),
        windows: |c, _| config::no_window(c, "full_attention"),
        extra: |_| Ok(Vec::new()),
        root: "model",
        layer: &[COMMON, &[("post_attention_layernorm", "ffn_norm")]],
        sides: &[],
        alone: &[],
        outside: &[
            ("model.embed_tokens", "token_embd"),
            ("model.norm", "output_norm"),
            ("lm_head", "output"),
            ("score", "cls.output"),
        ],
        norm_offset: 0.0,
        remap: |remap, _| Ok(remap),
        plan: None,
    };
}

/// The modules that have the same name wherever they are.
const COMMON: Names = &[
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
    // Experts.
    ("block_sparse_moe.gate", "ffn_gate_inp"),
    ("mlp.gate", "ffn_gate_inp"),
    ("mlp.shared_expert.gate_proj", "ffn_gate_shexp"),
    ("mlp.shared_expert.up_proj", "ffn_up_shexp"),
    ("mlp.shared_expert.down_proj", "ffn_down_shexp"),
    ("mlp.shared_expert_gate", "ffn_gate_inp_shexp"),
    // GLM, which `view-rs` reads as a LLaMA: a norm after attention and another after the feed-forward layer, whose
    // first two matrices are one.
    ("post_self_attn_layernorm", "post_attention_norm"),
    ("post_mlp_layernorm", "post_ffw_norm"),
    ("mlp.gate_up_proj", "ffn_gate_up"),
];

/// Where most of the models whose first layers have no experts call those that every token goes through.
const EXPERTS: Names = &[
    ("mlp.shared_experts.gate_proj", "ffn_gate_shexp"),
    ("mlp.shared_experts.up_proj", "ffn_up_shexp"),
    ("mlp.shared_experts.down_proj", "ffn_down_shexp"),
];
const BIAS: Names = &[("mlp.gate.e_score_correction_bias", "exp_probs_b.bias")];

/// The settings of the experts as DeepSeek has them in `config.json`, and others after it.
fn experts(s: &Settings, sigmoid: bool) -> Result<Pairs> {
    let c = s.config;
    let function = if sigmoid { "sigmoid" } else { "softmax" };
    if c["scoring_func"].as_str().is_some_and(|f| f != function) || c["moe_layer_freq"].as_u64().is_some_and(|n| n != 1) {
        return config::refuse("another router, or experts in some layers");
    }
    let num = |key: &str| config::int(c, key);
    let mut out = vec![
        ("feed_forward_length", Value::U32(s.need("intermediate_size")?)),
        ("expert_feed_forward_length", Value::U32(s.need("moe_intermediate_size")?)),
        ("leading_dense_block_count", Value::U32(num("first_k_dense_replace").unwrap_or(0))),
        ("expert_shared_count", Value::U32(num("n_shared_experts").unwrap_or(0))),
        ("expert_weights_scale", need_factor(s, "routed_scaling_factor")?),
        ("expert_gating_func", Value::U32(if sigmoid { 2 } else { 1 })),
    ];
    if let (true, Some(groups), Some(used)) = (sigmoid, num("n_group"), num("topk_group")) {
        out.extend([("expert_group_count", Value::U32(groups)), ("expert_group_used_count", Value::U32(used))]);
    }
    Ok(out)
}

/// Puts what each architecture takes for the keys of the experts that a file does not have.
fn router(c: &mut Config, k: &Keys, sigmoid: bool, normalize: bool) -> Result<()> {
    let Some(moe) = &mut c.moe else {
        return Err(Error::Format(format!("{} without experts is not supported", k.arch.name)));
    };
    if k.get("expert_weights_norm").is_none() {
        moe.normalize = normalize;
    }
    if k.num("expert_gating_func").is_none_or(|f| f == 0.0) {
        moe.sigmoid = sigmoid;
    }
    Ok(())
}

/// The number of experts by the name that [`config::usual`] reads.
fn routed(config: &mut Json) {
    config["num_experts"] = config["n_routed_experts"].clone();
}

/// What GGUF calls the epsilon of RMSNorm, and that of LayerNorm.
const RMS_EPS: &str = "attention.layer_norm_rms_epsilon";
const LAYER_EPS: &str = "attention.layer_norm_epsilon";

/// [`Config::usual`] with LayerNorm.
fn layer_norm(k: &Keys) -> Result<Config> {
    Ok(Config { norm: NormKind::Layer, ..Config::usual(k)? })
}

/// [`Config::usual`] of a model that writes by diffusion.
fn masked(k: &Keys) -> Result<Config> {
    let mask = k.all.get(MASK).and_then(Value::as_u64);
    let mask = mask.ok_or_else(|| Error::Format(format!("missing {MASK}, which {} needs to write", k.arch.name)))?;
    let shift = k.all.get(SHIFT).and_then(Value::as_bool) != Some(false);
    Ok(Config { diffusion: Some(Masked { mask: mask as u32, shift }), ..Config::usual(k)? })
}

const MASK: &str = "tokenizer.ggml.mask_token_id";
const SHIFT: &str = "diffusion.shift_logits";

/// What [`masked`] reads, with the token of the published models if `config.json` does not say it.
fn masks(s: &Settings, mask: u32, shift: bool) -> Result<Pairs> {
    let mask = config::int(s.config, "mask_token_id").unwrap_or(mask);
    Ok(vec![(MASK, Value::U32(mask)), (SHIFT, Value::Bool(shift))])
}

/// Puts a window in all the layers but the last of each group of `every`, or in those that the file says.
fn put_windows(c: &mut Config, k: &Keys, window: Option<usize>, every: usize) {
    let window = window.filter(|&w| w > 0);
    match k.get("attention.sliding_window_pattern") {
        Some(Value::Array(each)) => {
            for (w, on) in c.windows.iter_mut().zip(each) {
                *w = window.filter(|_| on.as_bool() == Some(true));
            }
        }
        other => {
            let n = other.and_then(Value::as_u64).map_or(every, |n| n as usize);
            for (i, w) in c.windows.iter_mut().enumerate() {
                *w = window.filter(|_| n == 0 || i % n < n - 1);
            }
        }
    }
}

/// A factor of the file, if it has it. Zero is llama.cpp's way to say that there is none.
fn factor(k: &Keys, key: &str) -> Option<f32> {
    k.num(key).filter(|&f| f != 0.0).map(|f| f as f32)
}

/// A factor of `config.json` that has to be there.
fn need_factor(s: &Settings, key: &str) -> Result<Value> {
    match s.config[key].as_f64().filter(|f| *f != 0.0 && f.is_finite()) {
        Some(f) => Ok(Value::F32(f as f32)),
        None => config::refuse(&format!("{key} {}", s.config[key])),
    }
}

/// Refuses a `config.json` that asks for something with `true`.
fn refuse_if(s: &Settings, key: &str) -> Result<()> {
    if s.config[key] == true { config::refuse(key) } else { Ok(()) }
}

/// The built-in ones, and those of files.
fn all() -> impl Iterator<Item = &'static Arch> {
    ALL.into_iter().chain(external::loaded())
}

/// The names in GGUF of the architectures that there are.
pub fn architectures() -> impl Iterator<Item = &'static str> {
    all().map(|a| a.name)
}

/// By its name in GGUF.
pub(crate) fn named(name: &str) -> Option<&'static Arch> {
    all().find(|a| a.name == name)
}

/// That of the models that also read images and say that they are `outer`.
pub(crate) fn around(outer: &str) -> Option<&'static Arch> {
    ALL.into_iter().find(|a| a.outer.iter().any(|(o, _)| *o == outer))
}

/// What [`Arch::outer`] says of one of them.
pub(crate) fn outer(outer: &str) -> Option<(&'static str, &'static str)> {
    around(outer)?.outer.iter().copied().find(|(o, _)| *o == outer)
}

/// By the `model_type` of `config.json`, and that of the whole model if it is a part of another.
pub(crate) fn of_hugging_face(kind: &str, within: Option<&str>) -> Option<&'static Arch> {
    let part = within.filter(|w| outer(w).is_some_and(|(_, inner)| inner == kind)).and_then(around);
    part.or_else(|| all().find(|a| a.hugging_face.contains(&kind)))
}

/// That of a model whose names are the common ones.
pub(crate) fn usual() -> &'static Arch {
    &llama::ARCH
}

/// The metadata of a file, by the keys of its architecture.
pub(crate) struct Keys<'a> {
    pub arch: &'static Arch,
    pub all: &'a Metadata,
}

impl Keys<'_> {
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.all.get(&format!("{}.{key}", self.arch.name))
    }
    /// A number, which some files write once for each layer.
    pub fn num(&self, key: &str) -> Option<f64> {
        match self.get(key)? {
            Value::Array(all) => all.first().filter(|first| all.iter().all(|v| v == *first))?.as_f64(),
            one => one.as_f64(),
        }
    }
    pub fn int(&self, key: &str) -> Result<usize> {
        let v = self.num(key).map(|v| v as usize);
        v.ok_or_else(|| Error::Format(format!("missing {}.{key}", self.arch.name)))
    }
}

/// In F32, or a change would lose what the file has.
pub(crate) fn whole(t: Tensor) -> Tensor {
    t.to_dtype(DType::F32)
}

/// What GGUF changes in the layers with a state: the decay as it is used, and a convolution without its axis of 1.
fn with_states(remap: Remap, _: &Json) -> Result<Remap> {
    remap.map("\\.ssm_a$", |t| whole(t).exp().neg())?.map("\\.ssm_conv1d\\.weight$", |t| {
        let shape = [t.shape()[0], t.len() / t.shape()[0].max(1)];
        t.reshape(&shape)
    })
}
