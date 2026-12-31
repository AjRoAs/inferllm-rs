//! What each architecture has of its own: one file in `arch/` for each, and the list of all of them here. The rest of
//! the crate asks for these fields, and never which architecture it is.
//!
//! To add one, see `docs/ARQUITECTURAS.md`.

mod dory2;
mod gemma;
mod gemma2;
mod gemma3;
mod hunyuan_dense;
mod llama;
mod mamba;
mod mistral3;
mod qwen2;
mod qwen2moe;
mod qwen3;
mod qwen35;
mod qwen3moe;

use crate::model::Config;
use crate::source::Metadata;
use crate::source::config::{self, Pairs, Settings, Windows};
use forja::io::Remap;
use forja::io::gguf::Value;
use forja::{DType, Error, Result, Tensor};
use serde_json::Value as Json;

static ALL: [&Arch; 13] = [
    &llama::ARCH,
    &mistral3::ARCH,
    &qwen2::ARCH,
    &qwen3::ARCH,
    &qwen2moe::ARCH,
    &qwen3moe::ARCH,
    &qwen35::ARCH,
    &gemma::ARCH,
    &gemma2::ARCH,
    &gemma3::ARCH,
    &hunyuan_dense::ARCH,
    &mamba::ARCH,
    &dory2::ARCH,
];

/// Names of Hugging Face and what GGUF calls the same.
pub(crate) type Names = &'static [(&'static str, &'static str)];

pub(crate) struct Arch {
    /// In GGUF.
    pub name: &'static str,
    /// What `model_type` says of it in `config.json`.
    pub hugging_face: &'static [&'static str],
    /// The `model_type` of the models that also read images, and what their text is if they do not say it.
    pub outer: Option<(&'static str, &'static str)>,

    /// The settings of a GGUF file.
    pub build: fn(&Keys) -> Result<Config>,
    /// Neighbouring values of a head rotate together, and not those of its two halves. It is ggml's normal mode:
    /// the converter reorders the rows of queries and keys for it.
    pub interleaved: bool,

    /// Adds to `config.json` what the class of transformers takes for the keys that are not there.
    pub defaults: fn(&mut Json),
    /// `config.json` in the keys of GGUF. The next fields are for [`config::usual`].
    pub translate: fn(&Arch, &Json) -> Result<Metadata>,
    /// The keys that name the activation, and what they may say.
    pub activations: &'static [(&'static str, &'static [&'static str])],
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
    /// Tensors of a layer that are not the weight or the bias of a module.
    pub alone: Names,
    pub outside: Names,
    /// What GGUF adds to the weights of the norms.
    pub norm_offset: f32,
    /// What else GGUF stores in another way.
    pub remap: fn(Remap) -> Result<Remap>,
}

impl Arch {
    /// That of LLaMA without anything else, to start from.
    const USUAL: Arch = Arch {
        name: "",
        hugging_face: &[],
        outer: None,
        build: Config::usual,
        interleaved: false,
        defaults: |_| {},
        translate: config::usual,
        activations: &[("hidden_act", &["silu"]), ("hidden_activation", &["silu"])],
        local_rope: false,
        partial_rope: false,
        query_growth: false,
        rope_base: |_| Ok(None),
        windows: |c, _| config::no_window(c, "full_attention"),
        extra: |_| Ok(Vec::new()),
        root: "model",
        layer: &[COMMON, &[("post_attention_layernorm", "ffn_norm")]],
        alone: &[],
        outside: &[("model.embed_tokens", "token_embd"), ("model.norm", "output_norm"), ("lm_head", "output")],
        norm_offset: 0.0,
        remap: Ok,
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

/// The names in GGUF of the architectures that there are.
pub fn architectures() -> impl Iterator<Item = &'static str> {
    ALL.iter().map(|a| a.name)
}

/// By its name in GGUF.
pub(crate) fn named(name: &str) -> Option<&'static Arch> {
    ALL.into_iter().find(|a| a.name == name)
}

/// That of the models that also read images and say that they are `outer`.
pub(crate) fn around(outer: &str) -> Option<&'static Arch> {
    ALL.into_iter().find(|a| a.outer.is_some_and(|(o, _)| o == outer))
}

/// By the `model_type` of `config.json`, and that of the whole model if it is a part of another.
pub(crate) fn of_hugging_face(kind: &str, within: Option<&str>) -> Option<&'static Arch> {
    let part = within.and_then(around).filter(|a| a.outer.is_some_and(|(_, inner)| inner == kind));
    part.or_else(|| ALL.into_iter().find(|a| a.hugging_face.contains(&kind)))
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
    pub fn num(&self, key: &str) -> Option<f64> {
        self.get(key).and_then(Value::as_f64)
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
fn with_states(remap: Remap) -> Result<Remap> {
    remap.map("\\.ssm_a$", |t| whole(t).exp().neg())?.map("\\.ssm_conv1d\\.weight$", |t| {
        let shape = [t.shape()[0], t.len() / t.shape()[0].max(1)];
        t.reshape(&shape)
    })
}
