//! Decoder-only transformers with the names and settings of GGUF. What each architecture has of its own is in
//! [`crate::arch`], and the graph of Dory 2.0 in [`crate::dory`].
//!
//! The graph is llama.cpp's: RMSNorm before attention and before a gated feed-forward layer, rotary
//! positions and grouped-query attention with a cache. What changes from one family to another is
//! in [`Config`] or in which tensors the file has: biases on the projections (Qwen2), RMSNorm on
//! each query and key head (Qwen3, Gemma 3), RMSNorm after each block (Gemma 2 and 3). Others have
//! LayerNorm, attention and feed-forward side by side, or a feed-forward layer without a gate. Three of
//! every four layers of Qwen3.5 have linear attention instead: see [`crate::delta`]. Those of Qwen4 have several states side by
//! side: see [`crate::hyper`].
//!
//! Each layer computes where its weights are, so they may be on several devices: see
//! [`crate::Source::place`].

mod distance;
mod inputs;
mod writer;
mod embed;

pub use distance::Distance;
pub(crate) use writer::Writer;
use inputs::{LayerInput, LayerInputs};
use writer::{Cross, WRITER, Written};
pub use embed::normalize;
pub use inferllm_base::Passage;

use crate::arch::{self, Keys};
use crate::delta::{DeltaNet, DeltaShape, DeltaState};
use crate::dory::{LoopShape, Looped};
use crate::engram::{Engram, EngramLayer, EngramShape};
use crate::hyper::{Hyper, HyperShape};
use crate::latent::{Latent, LatentShape};
use crate::mamba::{MambaState, Place, Recurrent, RecurrentLayer};
use crate::source::{Metadata, ROPE_FACTORS, WORK};
use crate::sparse::{self, Chosen, Sparse, SparseShape};
use embed::{After, First};
use forja::io::gguf::{Gguf, Value};
use forja::io::{Adapter, LowRank, Pager, Residents, Uses, Weight, Weights};
use forja::nn::{attention_with, AttentionOptions, KvCache, KvPool, PoolStep, Projected, Rope, Routing, SigmoidRouter, Yarn, layer_norm_scaled, route};
use forja::{DType, Device, Error, Result, Tensor};
use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::rc::Rc;
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, PoisonError};

/// How a model reads more positions than it was trained with.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RopeScaling {
    None,
    /// Every position divided by this factor.
    Linear(f32),
    /// `trained` positions, those of the file if `None`, times `factor`.
    Yarn {
        factor: f32,
        trained: Option<usize>,
    },
    /// Dynamic NTK for a sequence of `length` positions.
    Ntk {
        factor: f32,
        trained: Option<usize>,
        length: usize,
    },
    /// Dynamic NTK as transformers does it for models that ask for it: past the positions of the
    /// file, each call stretches as much as the sequence needs then, and the keys in the cache keep
    /// what they had.
    Dynamic(f32),
}

/// The key for the factor of [`RopeScaling::Dynamic`], which GGUF does not have. llama.cpp ignores it:
/// up to the positions of the file nothing changes.
pub(crate) const DYNAMIC_FACTOR: &str = "rope.scaling.dynamic_factor";

/// Mixture of Experts settings shared by the layers of a model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MoeConfig {
    pub experts: usize,
    pub top_k: usize,
    pub normalize: bool,
    /// The score of an expert is the sigmoid of its logit, and not its part of a softmax.
    pub sigmoid: bool,
    /// What the weights of the chosen ones are multiplied by.
    pub scale: f32,
    /// How many groups of consecutive experts there are, and how many of them a token can use.
    pub groups: (usize, usize),
    /// The first layers that have a usual feed-forward layer instead.
    pub dense: usize,
    /// Of the others, only the last one of each so many has experts.
    pub every: usize,
    /// Whether the result is the mean of the chosen ones and of those that every token goes through, and not their sum.
    pub mean: bool,
}

impl MoeConfig {
    /// As in Mixtral, or in Qwen2-MoE if the weights of the chosen ones are not made to add up to 1.
    pub fn new(experts: usize, top_k: usize, normalize: bool) -> MoeConfig {
        MoeConfig { experts, top_k, normalize, sigmoid: false, scale: 1.0, groups: (1, 1), dense: 0, every: 1, mean: false }
    }

    fn has(&self, layer: usize) -> bool {
        layer >= self.dense && (layer + 1).is_multiple_of(self.every)
    }
}

/// What a model normalizes its states with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NormKind {
    /// RMSNorm.
    Rms,
    /// LayerNorm, with a bias if the file has it.
    Layer,
    /// LayerNorm without a weight or a bias, which the file does not have.
    Plain,
}

/// How attention and the feed-forward layer follow each other.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Flow {
    /// The feed-forward layer reads what attention leaves.
    Serial,
    /// Both read the state before the layer, after the same norm.
    Parallel,
    /// Both read the state before the layer, each one after its norm.
    ParallelTwoNorms,
}

/// Of the feed-forward layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activation {
    Silu,
    /// The tanh approximation of GELU.
    Gelu,
    /// GELU without approximations.
    GeluErf,
    Relu,
    /// The square of ReLU.
    Relu2,
    /// That of gpt-oss, always with a gate: see [`Activation::gated`].
    Oss,
    /// Only between the two matrices of a [`Classifier`].
    Tanh,
}

/// Which states of a text its vector is made of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pooling {
    /// All of them, one vector for each token.
    None,
    Mean,
    First,
    Last,
}

impl std::str::FromStr for Pooling {
    type Err = Error;

    /// The names of llama.cpp.
    fn from_str(name: &str) -> Result<Pooling> {
        match name {
            "none" => Ok(Pooling::None),
            "mean" => Ok(Pooling::Mean),
            "cls" => Ok(Pooling::First),
            "last" => Ok(Pooling::Last),
            other => Err(Error::Format(format!("pooling {other:?}: there are none, mean, cls and last"))),
        }
    }
}

/// What a model that classifies does with its states.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Classifier {
    pub pooling: Pooling,
    /// Between its two matrices, if it has both.
    pub activation: Activation,
    /// Its two outputs are the logits of `yes` and `no`, and the score is the probability of the first (Qwen3-Reranker).
    pub yes_no: bool,
    /// A text can be of several classes: each one has its probability, and they do not add up to 1.
    pub multi_label: bool,
}

impl Activation {
    fn of(self, x: &Tensor) -> Tensor {
        match self {
            Activation::Silu => x.silu(),
            Activation::Gelu => x.gelu(),
            Activation::GeluErf => x.gelu_erf(),
            Activation::Relu => x.relu(),
            Activation::Relu2 => x.relu().square(),
            Activation::Tanh => x.tanh(),
            Activation::Oss => {
                let x = x.clamp(f32::NEG_INFINITY, 7.0);
                &x * &(&x * 1.702).sigmoid()
            }
        }
    }

    /// Of the gate, times `up`.
    fn gated(self, gate: &Tensor, up: &Tensor) -> Tensor {
        match self {
            Activation::Silu => gate.swiglu(up),
            Activation::Oss => &self.of(gate) * &(&up.clamp(-7.0, 7.0) + 1.0),
            _ => &self.of(gate) * up,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Config {
    pub arch: String,
    pub layers: usize,
    pub embd: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub eps: f32,
    pub rope: Rope,
    /// The positions of the layers with a window, where they differ (Gemma 3).
    pub local_rope: Option<Rope>,
    /// The heads of the keys and the size of a head in the layers with a window, where they differ (Gemma 4).
    pub local_heads: Option<(usize, usize)>,
    /// How far back each layer sees, if not to the start.
    pub windows: Vec<Option<usize>>,
    /// How many of the last layers have no keys and values: they read those of the last layer before them of the same kind,
    /// with a window or without it (Gemma 4).
    pub sharing: usize,
    /// The values of each head are normalized, without weights (Gemma 4).
    pub value_norm: bool,
    /// The size of what each layer gets of every token apart from its state, 0 if it gets nothing (Gemma 4).
    pub layer_inputs: usize,
    /// What attention scores are multiplied by; `1 / sqrt(head_dim)` if `None`.
    pub score_scale: Option<f32>,
    /// `cap * tanh(x / cap)` on the attention scores and on the logits (Gemma 2).
    pub score_cap: Option<f32>,
    pub logit_cap: Option<f32>,
    pub embd_scale: Option<f32>,
    /// What the logits are multiplied by (Command R), and what each block is before it is added (Granite).
    pub logit_scale: Option<f32>,
    pub residual_scale: Option<f32>,
    pub norm: NormKind,
    /// Whether attention and the feed-forward layer have a norm before them (not OLMo 2).
    pub norm_before: bool,
    /// Each block is added and then normalized, as in BERT.
    pub norm_after: bool,
    /// Whether the embeddings have a norm, and whether the last states do.
    pub norm_first: bool,
    pub norm_last: bool,
    /// The embeddings get a vector of their position, from a table.
    pub learned_positions: bool,
    /// What the scores of attention get for how far apart two tokens are.
    pub distance: Option<Distance>,
    /// What the names of the layers and of the last norm start with in the file: T5 has those that read apart.
    pub(crate) within: &'static str,
    /// What the files call the last norm.
    pub(crate) last_norm: &'static str,
    /// The layers that answer a text read whole.
    pub(crate) writer: Option<Writer>,
    /// Whether each token sees only those before it. Otherwise the model does not write, and [`Config::windows`] are half to
    /// each side.
    pub causal: bool,
    /// What the vector of a text is made of, if the file says it.
    pub pooling: Option<Pooling>,
    pub classifier: Classifier,
    /// The classes that it tells apart, if it does.
    pub labels: Vec<String>,
    /// The file calls the norm before the feed-forward layer `post_attention_norm`, by the place it has (Qwen3.5).
    pub named_by_place: bool,
    pub flow: Flow,
    pub activation: Activation,
    /// Whether the feed-forward layers have a gate.
    pub gated: bool,
    /// Queries, keys and values stay between this and its negative (OLMo).
    pub clamp: Option<f32>,
    /// The layers whose queries and keys do not rotate (SmolLM3).
    pub unrotated: Vec<bool>,
    /// Queries grow by `1 + beta * ln(1 + floor(position / length))` (Mistral 3 and 4).
    pub query_growth: Option<(f32, usize)>,
    /// Queries and keys are normalized after they are rotated, and not before (Hy-MT2).
    pub rotate_first: bool,
    /// The linear attention of Qwen3.5, and which layers have it.
    pub delta: Option<(DeltaShape, Vec<bool>)>,
    /// The layers with Mamba or RWKV, if there are.
    pub recurrent: Option<Recurrent>,
    /// The states that go side by side in place of one, and what reads them in place of the norms (Qwen4).
    pub hyper: Option<HyperShape>,
    /// Attention goes only to the tokens that an index chooses (Qwen4).
    pub sparse: Option<SparseShape>,
    /// The table of the last tokens that a layer reads (Qwen4).
    pub engram: Option<EngramShape>,
    /// Mixture of Experts feed-forward settings, if `expert_count > 0`.
    pub moe: Option<MoeConfig>,
    /// The multi-head latent attention of DeepSeek, whose heads share keys and values. `head_dim` is then the size of a
    /// query.
    pub latent: Option<LatentShape>,
    /// Each head can also attend to nothing, with a score of its own (gpt-oss, Granite Swash).
    pub sinks: bool,
    /// What each head gives is multiplied by a number from 0 to 1 that depends on the state (LFM3).
    pub head_gates: bool,
    /// The layers of Dory 2.0, some of which run several times.
    pub looped: Option<LoopShape>,
    pub context: usize,
    /// For models that see images: how many pairs of each head turn with each axis of a position
    /// (time, row and column). They add up to half of the head.
    pub axes: Option<[usize; 3]>,
    /// Layers that the file has after these and that are not used: they guess several tokens at once.
    pub(crate) guessing: usize,
    /// What it needs to write by diffusion, if it does.
    pub diffusion: Option<Masked>,
    /// The factor of [`RopeScaling::Dynamic`].
    pub(crate) dynamic: Option<f32>,
    /// The file's YaRN settings and the weight that corrects their magnitude, if any.
    pub(crate) yarn: Yarn,
    pub(crate) yarn_weight: f32,
}

/// What the model of a file needs to write so.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Masked {
    /// The token that stands for those to fill.
    pub mask: u32,
    /// The state of a position says which token goes in the next one, and not in its own.
    pub shift: bool,
}

pub(crate) const TABLE: &str = "token_embd.weight";
pub(crate) const HEAD: &str = "output.weight";
/// The table of [`Config::layer_inputs`].
pub(crate) const INPUTS: &str = "per_layer_token_embd.weight";

impl Config {
    /// Bytes that each token of a text takes in a cache stored as `cache`, `None` if they do not fit in a
    /// number. The windows of some layers are not discounted.
    pub fn token_bytes(&self, cache: DType) -> Option<usize> {
        let others = |on: &[bool]| on.iter().filter(|&&on| !on).count();
        let all = match (&self.looped, &self.delta, &self.recurrent) {
            (Some(shape), ..) => shape.caches()[0],
            (None, Some((_, linear)), _) => others(linear),
            (None, None, Some(r)) if r.place != Place::Beside => others(&r.layers),
            (None, None, _) => self.caching(),
        };
        // Of whole blocks: what is not is refused by [`Config::check_cache`].
        let part = |kv_heads: usize, head: usize, layers: usize| {
            let head = cache.bytes(head.checked_next_multiple_of(cache.block().0)?);
            kv_heads.checked_mul(head)?.checked_mul(layers)
        };
        let windows = self.windows[..self.caching()].iter().flatten().count();
        let (kv_heads, head, local) = self.local_heads.map_or((0, 0, 0), |(kv_heads, head)| (kv_heads, head, windows));
        let [key, value] = self.cached();
        let global = part(self.kv_heads, key, all - local)?.checked_add(part(self.kv_heads, value, all - local)?)?;
        // The key of a group, and the value beside it.
        let index = self.sparse.map_or(0, |s| (4 * (s.key + 1)).div_ceil(s.ratio) * all);
        global.checked_add(index)?.checked_add(part(kv_heads, head, local)?.checked_mul(2)?)
    }

    /// The values of a state between two layers.
    pub(crate) fn wide(&self) -> usize {
        self.embd * self.hyper.map_or(1, |h| h.count)
    }

    /// How many layers have keys and values, or a state, of their own: the first ones.
    pub(crate) fn caching(&self) -> usize {
        self.layers - self.sharing
    }

    /// The layer whose keys and values are those of `layer`.
    pub(crate) fn source(&self, layer: usize) -> Option<usize> {
        if layer < self.caching() {
            return Some(layer);
        }
        self.windows[..self.caching()].iter().rposition(|w| w.is_some() == self.windows[layer].is_some())
    }

    /// The heads of the keys of a layer, and the size of a head.
    pub(crate) fn heads_of(&self, layer: usize) -> (usize, usize) {
        self.local_heads.filter(|_| self.windows[layer].is_some()).unwrap_or((self.kv_heads, self.head_dim))
    }

    /// The values that a cache has of each position in each of its `kv_heads`: those of a key and those of a value.
    pub(crate) fn cached(&self) -> [usize; 2] {
        self.latent.as_ref().map_or([self.head_dim; 2], |l| [l.rank + self.rope.dims, l.rank])
    }

    /// Whether keys and values can be stored as `cache`: rows of blocks have to be of whole words.
    pub(crate) fn check_cache(&self, cache: DType) -> Result<()> {
        for head in self.cached().into_iter().chain(self.local_heads.map(|(_, head)| head)) {
            if cache.is_quantized() && !(head.is_multiple_of(cache.block().0) && cache.bytes(head).is_multiple_of(4)) {
                return Err(Error::Format(format!("a cache in {cache:?} needs heads of a multiple of 64 values, and these have {head}")));
            }
        }
        Ok(())
    }

    pub fn from_gguf(g: &Gguf) -> Result<Config> {
        Config::from_metadata(&g.metadata)
    }

    /// From the metadata of a GGUF file, or what [`crate::Source`] makes like it.
    pub fn from_metadata(g: &Metadata) -> Result<Config> {
        let name = g.get("general.architecture").and_then(Value::as_str).unwrap_or("");
        let arch = arch::named(name)
            .ok_or_else(|| Error::Format(format!("architecture {name:?} is not supported")))?;
        let k = Keys { arch, all: g };
        let Some(plan) = arch.plan else { return (arch.build)(&k) };
        plan.check_layers(&k)?;
        plan.apply((arch.build)(&k)?, &k)
    }

    /// Without heads: for those that have no attention, and to start from.
    pub(crate) fn plain(arch: &str, layers: usize, embd: usize, context: usize) -> Config {
        Config {
            arch: arch.into(),
            layers,
            embd,
            heads: 0,
            kv_heads: 0,
            head_dim: 0,
            eps: 1e-5,
            rope: Rope::new(0, 10000.0),
            local_rope: None,
            local_heads: None,
            windows: vec![None; layers],
            sharing: 0,
            value_norm: false,
            layer_inputs: 0,
            score_scale: None,
            score_cap: None,
            logit_cap: None,
            embd_scale: None,
            logit_scale: None,
            residual_scale: None,
            norm: NormKind::Rms,
            norm_before: true,
            norm_after: false,
            norm_first: false,
            norm_last: true,
            learned_positions: false,
            distance: None,
            within: "",
            last_norm: "output_norm",
            writer: None,
            causal: true,
            pooling: None,
            classifier: Classifier { pooling: Pooling::First, activation: Activation::Tanh, yes_no: false, multi_label: false },
            labels: Vec::new(),
            named_by_place: false,
            flow: Flow::Serial,
            activation: Activation::Silu,
            gated: true,
            clamp: None,
            unrotated: vec![false; layers],
            query_growth: None,
            rotate_first: false,
            delta: None,
            recurrent: None,
            hyper: None,
            sparse: None,
            engram: None,
            moe: None,
            latent: None,
            sinks: false,
            head_gates: false,
            looped: None,
            context,
            axes: None,
            guessing: 0,
            diffusion: None,
            dynamic: None,
            yarn: Yarn::new(context, 1.0),
            yarn_weight: 0.0,
        }
    }

    /// What the keys that most architectures share say.
    pub(crate) fn usual(k: &Keys) -> Result<Config> {
        let num = |key: &str| k.num(key);
        let int = |key: &str| k.int(key);
        let moe = match num("expert_count").map(|n| n as usize) {
            Some(experts) if experts > 0 => {
                let top_k = num("expert_used_count").map_or(2, |n| n as usize);
                if top_k == 0 || top_k > experts {
                    return Err(Error::Format(format!(
                        "expert_used_count {top_k} out of range for {experts} experts"
                    )));
                }
                let normalize = k.get("expert_weights_norm").and_then(Value::as_bool).unwrap_or(true);
                let sigmoid = match num("expert_gating_func").map(|n| n as usize) {
                    None | Some(0 | 1) => false,
                    Some(2) => true,
                    Some(other) => return Err(Error::Format(format!("expert_gating_func {other} is not supported"))),
                };
                let of = |key: &str| num(key).map_or(1, |n| (n as usize).max(1));
                let groups = (of("expert_group_count"), of("expert_group_used_count"));
                let each = experts / groups.0;
                if groups.1 < groups.0 && !(sigmoid && experts % groups.0 == 0 && each > 1 && top_k <= groups.1 * each) {
                    return Err(Error::Format(format!("{top_k} of {experts} experts from {groups:?} groups is not supported")));
                }
                Some(MoeConfig {
                    sigmoid,
                    // Zero is llama.cpp's way to say that there is none.
                    scale: num("expert_weights_scale").filter(|&s| s != 0.0).unwrap_or(1.0) as f32,
                    groups,
                    dense: num("leading_dense_block_count").map_or(0, |n| n as usize),
                    ..MoeConfig::new(experts, top_k, normalize)
                })
            }
            _ => None,
        };
        // Better no text than a wrong one.
        if num("rope.scaling.attn_factor").is_some_and(|f| f != 1.0) {
            return Err(Error::Format("rope.scaling.attn_factor is not supported".into()));
        }
        for key in ["attention.head_count", "attention.head_count_kv", "attention.key_length"] {
            if k.get(key).is_some() && num(key).is_none() && !(k.arch.kv_heads_by_layer && key == "attention.head_count_kv") {
                return Err(Error::Format(format!("{}.{key} is not the same in all the layers", k.arch.name)));
            }
        }
        let guessing = num("nextn_predict_layers").map_or(0, |n| n as usize);
        let (embd, heads, layers) = (
            int("embedding_length")?,
            int("attention.head_count")?,
            int("block_count")?.saturating_sub(guessing),
        );
        let head_dim = num("attention.key_length").map_or(embd / heads, |v| v as usize);
        let context = int("context_length").unwrap_or(4096);
        let mut rope = Rope::new(
            num("rope.dimension_count").map_or(head_dim, |v| v as usize),
            num("rope.freq_base").unwrap_or(10000.0) as f32,
        );
        rope.interleaved = k.arch.interleaved;
        if let Some(factors) = k.all.get(ROPE_FACTORS).and_then(Value::as_array) {
            let factors = factors.iter().filter_map(Value::as_f64);
            rope.factors = Some(factors.map(|v| v as f32).collect());
        }
        let yarn = Yarn {
            trained: num("rope.scaling.original_context_length").map_or(context, |v| v as usize),
            beta_fast: num("rope.scaling.yarn_beta_fast").unwrap_or(32.0) as f32,
            beta_slow: num("rope.scaling.yarn_beta_slow").unwrap_or(1.0) as f32,
            extrapolation: num("rope.scaling.yarn_ext_factor").unwrap_or(1.0) as f32,
            magnitude: num("rope.scaling.yarn_attn_factor").unwrap_or(1.0) as f32,
            truncate: k.get("rope.scaling.yarn_truncate").and_then(Value::as_bool) != Some(false),
        };

        let pooling = |key: &str| match num(key).map(|n| n as usize) {
            // 4 is that there is a classifier.
            None | Some(4) => Ok(None),
            Some(n @ 0..4) => Ok(Some([Pooling::None, Pooling::Mean, Pooling::First, Pooling::Last][n])),
            Some(other) => Err(Error::Format(format!("{key} {other} is not supported"))),
        };
        let causal = !k.arch.both_ways && k.get("attention.causal").and_then(Value::as_bool) != Some(false);
        let labels = k.get("classifier.output_labels").and_then(Value::as_array).into_iter().flatten();
        let labels: Vec<String> = labels.map(|l| l.as_str().unwrap_or_default().to_string()).collect();
        let classifier = Classifier {
            pooling: pooling("classifier.pooling_type")?.unwrap_or(if causal { Pooling::Last } else { Pooling::First }),
            activation: match k.get("classifier.activation").and_then(Value::as_str) {
                None | Some("tanh") => Activation::Tanh,
                Some("gelu") => Activation::GeluErf,
                Some("silu") => Activation::Silu,
                Some(other) => return Err(Error::Format(format!("classifier.activation {other} is not supported"))),
            },
            yes_no: labels == ["yes", "no"],
            multi_label: k.get("classifier.multi_label").and_then(Value::as_bool) == Some(true),
        };
        let growth = num("attention.temperature_scale").filter(|&b| b != 0.0);
        let mut config = Config {
            heads,
            kv_heads: num("attention.head_count_kv").map_or(heads, |v| v as usize),
            head_dim,
            eps: num(k.arch.norm_eps.1).unwrap_or(1e-5) as f32,
            rope,
            query_growth: growth.map(|b| (b as f32, yarn.trained)),
            moe,
            guessing,
            causal,
            pooling: pooling("pooling_type")?,
            classifier,
            labels,
            yarn,
            yarn_weight: num("rope.scaling.yarn_log_multiplier").unwrap_or(0.0) as f32,
            ..Config::plain(k.arch.name, layers, embd, context)
        };
        let factor = num("rope.scaling.factor").or_else(|| num("rope.scale_linear"));
        let factor = factor.filter(|&f| f != 0.0).unwrap_or(1.0) as f32;
        let scaling = match k.get("rope.scaling.type").and_then(Value::as_str) {
            Some("none") => RopeScaling::None,
            None | Some("linear") => RopeScaling::Linear(factor),
            Some("yarn") => RopeScaling::Yarn {
                factor,
                trained: None,
            },
            Some(other) => {
                return Err(Error::Format(format!(
                    "rope scaling {other:?} is not supported"
                )));
            }
        };
        config.scale_rope(match num(DYNAMIC_FACTOR) {
            Some(factor) => RopeScaling::Dynamic(factor as f32),
            None => scaling,
        });
        Ok(config)
    }

    /// The tokens of the longest text that it reads whole.
    pub(crate) fn longest(&self) -> usize {
        // The other half is for what it writes.
        if self.writer.is_some() { self.context / 2 } else { self.context }
    }

    /// Changes how positions are scaled, in place of what the file says. Do it before the first
    /// token of a session: the keys in a cache keep the positions they were made with. Layers with
    /// positions of their own keep them.
    pub fn scale_rope(&mut self, scaling: RopeScaling) {
        self.rope.scale = 1.0;
        self.rope.yarn = None;
        self.dynamic = None;
        match scaling {
            RopeScaling::None => {}
            RopeScaling::Dynamic(factor) => self.dynamic = Some(factor),
            RopeScaling::Linear(factor) => self.rope.scale = 1.0 / factor,
            RopeScaling::Yarn { factor, trained } => {
                let mut yarn = self.yarn;
                yarn.trained = trained.unwrap_or(yarn.trained);
                if yarn.extrapolation != 0.0 {
                    // Without a weight, the denominator is 1.
                    yarn.magnitude =
                        Yarn::magnitude(factor, 1.0) / Yarn::magnitude(factor, self.yarn_weight);
                }
                self.rope.scale = 1.0 / factor;
                self.rope.yarn = Some(yarn);
            }
            RopeScaling::Ntk {
                factor,
                trained,
                length,
            } => {
                let trained = trained.unwrap_or(self.yarn.trained);
                self.rope = self.rope.clone().with_dynamic_ntk(factor, trained, length);
            }
        }
    }
}

/// Tokens that go through the layers together.
pub const BATCH: usize = 512;

/// What [`observe`] calls.
type Observer<'a> = Box<dyn FnMut(&str, &Tensor) + 'a>;

thread_local! {
    static OBSERVER: RefCell<Option<Observer<'static>>> = const { RefCell::new(None) };
}

/// Calls `see` with the name of the weight and the input of every product with a weight that `run`
/// makes on this thread, before the product.
pub fn observe<T>(see: impl FnMut(&str, &Tensor), run: impl FnOnce() -> T) -> T {
    /// Takes the observer away even if `run` panics.
    struct Guard(Option<Observer<'static>>);
    impl Drop for Guard {
        fn drop(&mut self) {
            OBSERVER.set(self.0.take());
        }
    }
    let see: Observer = Box::new(see);
    // SAFETY: only the lifetime changes, and the guard drops the box before this function returns.
    let see = unsafe { std::mem::transmute::<Observer<'_>, Observer<'static>>(see) };
    let _guard = Guard(OBSERVER.replace(Some(see)));
    run()
}

/// Whether somebody wants what the matrices multiply, which a kernel that does more than a product hides.
pub(crate) fn observed() -> bool {
    OBSERVER.with_borrow(|o| o.is_some())
}

fn seen(name: &str, x: &Tensor) {
    OBSERVER.with_borrow_mut(|o| {
        if let Some(see) = o {
            see(name, x);
        }
    });
}

/// The weights of a model, and which ones it has asked for.
pub(crate) struct Reader<'a> {
    weights: &'a Weights,
    read: Rc<RefCell<BTreeSet<String>>>,
    within: &'static str,
}

impl<'a> Reader<'a> {
    pub fn new(weights: &'a Weights) -> Reader<'a> {
        Reader { weights, read: Rc::default(), within: "" }
    }
    /// The same weights, with the names after what [`Config::within`] says.
    fn within(&self, within: &'static str) -> Reader<'a> {
        Reader { weights: self.weights, read: self.read.clone(), within }
    }
    /// What the file calls it.
    fn named<'n>(&self, name: &'n str) -> Cow<'n, str> {
        match self.within {
            "" => name.into(),
            within => format!("{within}{}", name.replace(".attn_output.", ".attn_o.")).into(),
        }
    }
    pub fn contains(&self, name: &str) -> bool {
        self.weights.contains(&self.named(name))
    }
    /// Notes that it is known, and gives its name in the file.
    fn asked<'n>(&self, name: &'n str) -> Cow<'n, str> {
        let name = self.named(name);
        self.read.borrow_mut().insert(name.clone().into_owned());
        name
    }
    pub fn weight(&self, name: &str) -> Result<Weight> {
        self.weights.weight(&self.asked(name))
    }
    pub fn weight_on(&self, name: &str, device: &Device) -> Result<Weight> {
        self.weights.weight_on(&self.asked(name), device)
    }
    pub fn tensor(&self, name: &str) -> Result<Tensor> {
        self.weights.tensor(&self.asked(name))
    }
    pub fn tensor_on(&self, name: &str, device: &Device) -> Result<Tensor> {
        self.weights.tensor_on(&self.asked(name), device)
    }
    pub fn find(&self, name: &str) -> Result<Option<Tensor>> {
        self.weights.find(&self.asked(name))
    }
    /// Notes that a tensor is known, though these settings have no use for it.
    pub fn skip(&self, name: &str) {
        self.asked(name);
    }
    /// Fails if there is a tensor that nobody asked for: the model would be another one without it.
    fn finish(&self, c: &Config) -> Result<()> {
        let read = self.read.borrow();
        let guesses = |name: &str| {
            let layer = name.strip_prefix("blk.").and_then(|n| n.split('.').next()?.parse::<usize>().ok());
            layer.is_some_and(|i| (c.layers..c.layers + c.guessing).contains(&i))
        };
        let left: Vec<&str> = self.weights.names().filter(|&n| !read.contains(n) && !guesses(n)).collect();
        match left[..] {
            [] => Ok(()),
            [first, ..] => {
                let why = format!("{} does not use {} tensors of the file, such as {first}", c.arch, left.len());
                Err(Error::Format(why))
            }
        }
    }
}

#[derive(Clone)]
pub(crate) struct Linear {
    pub name: String,
    pub weight: Weight,
    pub bias: Option<Tensor>,
}

impl Linear {
    /// The matrix `name` of layer `i`, and its bias if there is one.
    pub fn load(w: &Reader, i: usize, name: &str) -> Result<Linear> {
        let weight = format!("blk.{i}.{name}.weight");
        Ok(Linear {
            weight: w.weight(&weight)?,
            name: w.named(&weight).into_owned(),
            bias: w.find(&format!("blk.{i}.{name}.bias"))?,
        })
    }

    /// A matrix outside of the layers, if the file has it.
    pub(crate) fn outside(w: &Reader, name: &str) -> Result<Option<Linear>> {
        let weight = format!("{name}.weight");
        if !w.contains(&weight) {
            return Ok(None);
        }
        Ok(Some(Linear { weight: w.weight(&weight)?, name: weight, bias: w.find(&format!("{name}.bias"))? }))
    }

    /// The matrix `name` of layer `i`, and its bias, as several: what each one is called and how many rows it has.
    pub(crate) fn split<const N: usize>(w: &Reader, i: usize, name: &str, parts: [(&str, usize); N]) -> Result<[Linear; N]> {
        Linear::load(w, i, name)?.parts(parts.map(|(name, rows)| (format!("blk.{i}.{name}"), rows)))
    }

    /// This one as several: the name of each, and its rows.
    pub(crate) fn parts<const N: usize>(self, parts: [(String, usize); N]) -> Result<[Linear; N]> {
        let whole = self;
        let (rows, want) = (whole.weight.shape()[0], parts.iter().map(|p| p.1).sum::<usize>());
        if rows != want {
            return Err(Error::Format(format!("{} has {rows} rows, and not {want}", whole.name)));
        }
        let (mut at, mut all) = (0, Vec::new());
        for (name, rows) in parts {
            all.push(Linear {
                name: format!("{name}.weight"),
                weight: whole.weight.rows(at, rows)?,
                bias: whole.bias.as_ref().map(|b| b.narrow(0, at, rows)),
            });
            at += rows;
        }
        Ok(all.try_into().unwrap_or_else(|_| unreachable!("one for each")))
    }

    fn to_device(&self, device: &Device) -> Linear {
        let bias = self.bias.as_ref().map(|b| b.to_device(device));
        Linear { name: self.name.clone(), weight: self.weight.to_device(device), bias }
    }

    pub fn forward(&self, x: &Tensor) -> Tensor {
        seen(&self.name, x);
        self.biased(self.weight.product(x))
    }

    fn biased(&self, y: Tensor) -> Tensor {
        match &self.bias {
            Some(b) => &y + b,
            None => y,
        }
    }

    /// The products of several with the same `x`, without their biases.
    pub(crate) fn products<const N: usize>(all: [&Linear; N], x: &Tensor) -> [Tensor; N] {
        all.iter().for_each(|l| seen(&l.name, x));
        let done = Weight::products(&all.map(|l| &l.weight), x);
        done.try_into().expect("a product for each")
    }
}

/// The weight of a norm, and its bias. In F32: files in half precision keep these in it too, and only F32 is normalized
/// in one pass.
#[derive(Clone)]
pub(crate) struct Norm {
    pub scale: Tensor,
    shift: Option<Tensor>,
}

impl Norm {
    /// `device` is for those without weights.
    fn load(w: &Reader, name: &str, c: &Config, device: &Device) -> Result<Norm> {
        if c.norm == NormKind::Plain {
            return Ok(Norm { scale: Tensor::ones(&[c.embd], device), shift: None });
        }
        // Falcon-H1 leaves out the end of the name in llama.cpp.
        let scale = match w.contains(name) {
            true => w.tensor(name)?,
            false => w.tensor(&format!("{name}.weight"))?,
        };
        let scale = scale.to_dtype(DType::F32);
        let shift = if c.norm == NormKind::Layer { w.find(&format!("{name}.bias"))? } else { None };
        Ok(Norm { scale, shift: shift.map(|t| t.to_dtype(DType::F32)) })
    }

    /// `None` if the file does not have it.
    fn find(w: &Reader, name: &str, c: &Config) -> Result<Option<Norm>> {
        let there = w.contains(&format!("{name}.weight"));
        there.then(|| Norm::load(w, name, c, &Device::cpu())).transpose()
    }

    fn to_device(&self, device: &Device) -> Norm {
        Norm { scale: self.scale.to_device(device), shift: self.shift.as_ref().map(|t| t.to_device(device)) }
    }
}

#[derive(Clone)]
pub(crate) struct Attention {
    /// With `gated`, each head has its query and then what its output is multiplied by.
    pub q: Linear,
    /// Without it, the keys and values are those of another layer: see [`Config::sharing`].
    pub k: Option<Linear>,
    /// Without it, the values are the keys before their norm.
    pub v: Option<Linear>,
    /// Of each head, or of all of them together if it is as long (OLMo 2).
    pub q_norm: Option<Norm>,
    pub k_norm: Option<Norm>,
    /// Of each head, all ones: see [`Config::value_norm`].
    pub v_norm: Option<Norm>,
    pub out: Linear,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// See [`Config::sinks`].
    pub sinks: Option<Tensor>,
    /// See [`Config::head_gates`].
    pub gate: Option<Linear>,
    pub gated: bool,
    /// See [`Config::unrotated`].
    pub rotates: bool,
    /// See [`Config::sparse`].
    pub sparse: Option<Box<Sparse>>,
}

/// What lets a token see the ones before.
#[derive(Clone)]
pub(crate) enum Mixer {
    Attention(Attention),
    Delta(DeltaNet),
    Recurrent(RecurrentLayer),
    Latent(Latent),
}

impl Mixer {
    fn out(&self) -> &Linear {
        match self {
            Mixer::Attention(a) => &a.out,
            Mixer::Delta(d) => &d.out,
            Mixer::Recurrent(m) => m.out(),
            Mixer::Latent(l) => &l.out,
        }
    }
}

#[derive(Clone)]
pub(crate) struct MoeLayer {
    pub gate: Linear,
    pub experts: Vec<Expert>,
    /// One for all the experts.
    pub shift: Option<Tensor>,
    pub shared: Option<([Linear; 3], Option<Linear>)>,
    pub norms: Option<MoeNorms>,
    pub about: MoeConfig,
    /// What is added to the scores to choose the experts, which does not change their weights.
    pub bias: Option<Tensor>,
    /// Whether the device of the rest of the layer computes the experts that get many tokens: see [`Model::lend`].
    pub lend: bool,
    /// With experts that the memory does not hold: which ones it has, and the number of the first one of this layer there.
    pub kept: Option<(Arc<Residents>, usize)>,
    /// Bytes that the rest of the model reads from the file.
    pub rest: usize,
    /// With experts on the CPU and the rest of the layer on a GPU: those that it has copies of, and the number of the first
    /// one of this layer there.
    pub copies: Option<(Arc<Copies>, usize)>,
}

/// Of the layers whose experts have norms of their own, apart from those of what every token goes through, and are chosen by
/// the state without the norm of any of the two (Gemma 4).
#[derive(Clone)]
pub(crate) struct MoeNorms {
    shared: [Norm; 2],
    experts: [Norm; 2],
    /// Of what the experts are chosen by.
    router: Tensor,
    /// What each expert is multiplied by.
    each: Tensor,
    eps: f32,
}

impl MoeNorms {
    fn load(w: &Reader, i: usize, c: &Config) -> Result<MoeNorms> {
        let p = |s: &str| format!("blk.{i}.{s}");
        let norm = |s: &str| Norm::load(w, &p(s), c, &Device::cpu());
        let router = w.tensor(&p("ffn_gate_inp.scale"))?.to_dtype(DType::F32);
        Ok(MoeNorms {
            shared: [norm("ffn_norm")?, norm("post_ffw_norm_1")?],
            experts: [norm("pre_ffw_norm_2")?, norm("post_ffw_norm_2")?],
            router: &router * (1.0 / (c.embd as f32).sqrt()),
            each: w.tensor(&p("ffn_down_exps.scale"))?.to_dtype(DType::F32).reshape(&[c.moe.as_ref().map_or(0, |m| m.experts), 1]),
            eps: c.eps,
        })
    }

    fn to_device(&self, device: &Device) -> MoeNorms {
        MoeNorms {
            shared: self.shared.each_ref().map(|n| n.to_device(device)),
            experts: self.experts.each_ref().map(|n| n.to_device(device)),
            router: self.router.to_device(device),
            each: self.each.to_device(device),
            eps: self.eps,
        }
    }
}

/// The matrices of an expert: gate, up and down, or the last two without a gate.
type Expert = Vec<Linear>;

/// An expert that a GPU has a copy of.
type Copied = Option<Arc<Expert>>;

/// The experts of the CPU that are used the most, copied on the GPU that has the rest of their layers. Which ones only
/// depends on what the model has read since it was loaded and on the memory that is free.
pub(crate) struct Copies {
    device: Device,
    experts: Vec<Expert>,
    state: Mutex<Copying>,
}

struct Copying {
    uses: Uses,
    copied: Vec<Copied>,
    /// Bytes that they may take.
    most: usize,
    /// Bytes that are copied between two passes; with 0 they are always the same.
    step: usize,
}

/// The bytes of experts that go to a GPU before a pass: a few milliseconds.
const COPIED: usize = 64 << 20;

impl Copies {
    fn state(&self) -> MutexGuard<'_, Copying> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Before a pass, changes some experts for others that are used more. Never later: those that a pass uses are there
    /// until it ends. The memory is measured again, because the caches grow and come first, and so do other programs.
    fn change(&self) {
        let s = &mut *self.state();
        let free = self.device.free_memory().map(|m| (s.uses.held() + m.free as usize).saturating_sub(WORK));
        let gone = s.uses.resize(free.map_or(s.most, |free| free.min(s.most)));
        gone.into_iter().for_each(|i| s.copied[i] = None);
        if s.step == 0 {
            return;
        }
        // A copy pays when the expert gets so many tokens more than without it.
        let (gone, come) = s.uses.change(s.step, LENT as f64);
        gone.into_iter().for_each(|i| s.copied[i] = None);
        for i in come {
            s.copied[i] = Some(Arc::new(self.experts[i].iter().map(|l| l.to_device(&self.device)).collect()));
        }
    }

    /// Notes how many tokens each expert gets, from number `first` on, and gives the copies that there are of them.
    fn take(&self, first: usize, tokens: impl Iterator<Item = usize>) -> Vec<Copied> {
        let s = &mut *self.state();
        let one = |(i, tokens)| {
            if tokens == 0 {
                return None;
            }
            s.uses.add(i, tokens);
            s.copied[i].clone()
        };
        (first..).zip(tokens).map(one).collect()
    }

    /// Leaves half of what it has, for good. Says whether there was something.
    fn halve(&self) -> bool {
        let s = &mut *self.state();
        let held = s.uses.held();
        s.most = held / 2;
        let gone = s.uses.resize(s.most);
        gone.into_iter().for_each(|i| s.copied[i] = None);
        held > 0
    }
}

/// The bytes of experts that are asked to the disk before they are used: enough for it to have several reads to do.
const ASKED: usize = 64 << 20;

impl MoeLayer {
    fn load(w: &Reader, i: usize, c: MoeConfig, gated: bool, norms: Option<MoeNorms>) -> Result<MoeLayer> {
        let p = |s: &str| format!("blk.{i}.{s}");
        let gate = Linear::load(w, i, "ffn_gate_inp")?;
        let mk = |name: String, t: Tensor| Linear { name, weight: Weight::Tensor(t), bias: None };
        // As it is stored, and in the file if it is mapped: opened in F32, experts of 4 bits would take 7 times more.
        let part = |t: &Tensor, e: usize| t.narrow_stored(e, 1).squeeze(&[0]);
        let experts = if w.contains(&p("ffn_gate_up_exps.weight")) {
            let gu = w.tensor(&p("ffn_gate_up_exps.weight"))?;
            let dn = w.tensor(&p("ffn_down_exps.weight"))?;
            let inter = gu.shape()[1] / 2;
            (0..c.experts)
                .map(|e| {
                    let ge = part(&gu, e);
                    vec![
                        mk(p(&format!("ffn_gate.{e}.weight")), ge.narrow_stored(0, inter)),
                        mk(p(&format!("ffn_up.{e}.weight")), ge.narrow_stored(inter, inter)),
                        mk(p(&format!("ffn_down.{e}.weight")), part(&dn, e)),
                    ]
                })
                .collect()
        } else if w.contains(&p("ffn_up_exps.weight")) {
            let parts = ["ffn_gate", "ffn_up", "ffn_down"][usize::from(!gated)..].iter();
            let parts = parts.map(|name| Ok((name, w.tensor(&p(&format!("{name}_exps.weight")))?))).collect::<Result<Vec<_>>>()?;
            (0..c.experts).map(|e| parts.iter().map(|(name, t)| mk(p(&format!("{name}.{e}.weight")), part(t, e))).collect()).collect()
        } else {
            (0..c.experts)
                .map(|e| {
                    Ok(vec![
                        Linear::load(w, i, &format!("ffn_gate.{e}"))?,
                        Linear::load(w, i, &format!("ffn_up.{e}"))?,
                        Linear::load(w, i, &format!("ffn_down.{e}"))?,
                    ])
                })
                .collect::<Result<Vec<_>>>()?
        };
        let mut experts: Vec<Expert> = experts;
        // With a row for each expert, as gpt-oss has them.
        for (name, which) in [("ffn_gate_up_exps", &[0, 1][..]), ("ffn_gate_exps", &[0]), ("ffn_up_exps", &[1]), ("ffn_down_exps", &[2])] {
            let Some(all) = w.find(&p(&format!("{name}.bias")))? else { continue };
            if !gated {
                return Err(Error::Format(format!("{}: experts without a gate and with a bias each are not supported", p(name))));
            }
            let all = all.to_dtype(DType::F32);
            for (e, expert) in experts.iter_mut().enumerate() {
                let row = all.narrow(0, e, 1).squeeze(&[0]);
                let size = row.len() / which.len();
                for (i, &which) in which.iter().enumerate() {
                    expert[which].bias = Some(row.narrow(0, i * size, size));
                }
            }
        }
        let shared = if w.contains(&p("ffn_up_shexp.weight")) {
            let down = Linear::load(w, i, "ffn_down_shexp")?;
            let [gate, up] = match w.contains(&p("ffn_gate_shexp.weight")) {
                true => [Linear::load(w, i, "ffn_gate_shexp")?, Linear::load(w, i, "ffn_up_shexp")?],
                // The first half of one matrix is the gate.
                false => {
                    let half = down.weight.shape()[1];
                    Linear::split(w, i, "ffn_up_shexp", [("ffn_gate_shexp", half), ("ffn_up_shexp", half)])?
                }
            };
            let ex = [gate, up, down];
            let sgate = if w.contains(&p("ffn_gate_inp_shexp.weight")) {
                let mut gate = Linear::load(w, i, "ffn_gate_inp_shexp")?;
                // Old files have it without the axis of 1.
                if let Weight::Tensor(t) = &gate.weight
                    && t.rank() == 1
                {
                    gate.weight = Weight::Tensor(t.unsqueeze(0));
                }
                Some(gate)
            } else {
                None
            };
            Some((ex, sgate))
        } else if norms.is_some() {
            Some(([Linear::load(w, i, "ffn_gate")?, Linear::load(w, i, "ffn_up")?, Linear::load(w, i, "ffn_down")?], None))
        } else {
            None
        };
        let shift = w.find(&p("ffn_moe.bias"))?.map(|t| t.to_dtype(DType::F32));
        // Hy3 leaves out the end of the name.
        let bias = if w.contains(&p("exp_probs_b")) { w.find(&p("exp_probs_b"))? } else { w.find(&p("exp_probs_b.bias"))? };
        Ok(MoeLayer {
            gate,
            shift,
            experts,
            shared,
            norms,
            about: c,
            bias: bias.map(|t| t.to_dtype(DType::F32).reshape(&[c.experts])),
            lend: false,
            kept: None,
            rest: 0,
            copies: None,
        })
    }

    /// The experts of each token, from their logits.
    fn route(&self, logits: &Tensor) -> Routing {
        let c = &self.about;
        if c.sigmoid {
            let router = SigmoidRouter { groups: c.groups, normalize: c.normalize, scale: c.scale, ..SigmoidRouter::new(c.top_k) };
            return match &self.bias {
                Some(bias) => router.with_bias(bias).route(logits),
                None => router.route(logits),
            };
        }
        let mut routing = route(logits, c.top_k, c.normalize);
        if let Some(bias) = &self.bias {
            let scores = logits.softmax(-1);
            routing.indices = (&scores + bias).topk(c.top_k, -1, true).1;
            routing.weights = scores.take_along_axis(-1, &routing.indices);
            if c.normalize {
                routing.weights = &routing.weights / &routing.weights.sum_axis(-1);
            }
        }
        if c.scale != 1.0 {
            routing.weights = &routing.weights * c.scale;
        }
        routing
    }

    fn run_expert(ex: &[Linear], h: &Tensor, activation: Activation) -> Tensor {
        let (gate, up, down) = match ex {
            [gate, up, down] => (gate, up, down),
            [up, down] => return down.forward(&activation.of(&up.forward(h))),
            _ => unreachable!("an expert has two or three matrices"),
        };
        let both = [gate, up];
        if activation == Activation::Silu && both.iter().all(|l| l.bias.is_none()) {
            both.iter().for_each(|l| seen(&l.name, h));
            return down.forward(&Weight::swiglu(&gate.weight, &up.weight, h));
        }
        let [g, u] = Linear::products(both, h);
        down.forward(&activation.gated(&gate.biased(g), &up.biased(u)))
    }

    fn forward(&self, state: &Tensor, activation: Activation) -> Tensor {
        let &[tokens, embd] = state.shape() else {
            panic!("MoE expects [tokens, embd], got {:?}", state.shape());
        };
        let norms = self.norms.as_ref();
        let normed = |x: &Tensor, norm: Option<&Norm>| match (norm, norms) {
            (Some(norm), Some(all)) => x.rms_norm(&norm.scale, all.eps),
            _ => x.clone(),
        };
        let h = &normed(state, norms.map(|n| &n.experts[0]));
        // Once per pass: the caches take memory as the text grows, and other programs too.
        if let Some((kept, 0)) = &self.kept
            && let Some(memory) = Device::cpu().free_memory()
        {
            kept.resize((memory.free as usize).saturating_sub(self.rest + ASKED));
        }
        let logits = match norms {
            Some(n) => self.gate.forward(&state.rms_norm(&n.router, n.eps)),
            None => self.gate.forward(h),
        };
        let mut routing = self.route(&logits.to_dtype(DType::F32));
        let assigned = routing.indices.to_vec_i32();
        if let Some(n) = norms {
            let chosen: Vec<u32> = assigned.iter().map(|&e| e as u32).collect();
            routing.weights = &routing.weights * &n.each.select(&chosen).reshape(routing.weights.shape());
        }
        let k = self.about.top_k;
        // The experts can be on the CPU, with the rest of the layer on a GPU: what goes there and back is one row per token.
        let (from, there) = (h.device(), self.experts[0][0].weight.device());
        let mut buckets: Vec<(Vec<u32>, Vec<u32>)> = vec![(Vec::new(), Vec::new()); self.experts.len()];
        for (slot, &expert) in assigned.iter().enumerate() {
            buckets[expert as usize].0.push((slot / k) as u32);
            buckets[expert as usize].1.push(slot as u32);
        }
        let copied = match &self.copies {
            Some((copies, first)) => copies.take(*first, buckets.iter().map(|b| b.0.len())),
            None => vec![None; buckets.len()],
        };
        // What some of the experts add, computed on `device`.
        // As `forja::nn::Moe`: all are gathered and put back at once, because adding those of each expert copies the output.
        let run = |device: &Device, h: &Tensor, shares: &Tensor, mine: &dyn Fn(usize) -> bool| {
            let mine: Vec<usize> = (0..buckets.len()).filter(|&e| !buckets[e].0.is_empty() && mine(e)).collect();
            let gathered: Vec<u32> = mine.iter().flat_map(|&e| buckets[e].0.iter().copied()).collect();
            let count = gathered.len();
            let gathered = h.select(&gathered);
            let (mut ends, mut back) = (vec![0], vec![count as u32; tokens * k]);
            for &e in &mine {
                let at = ends[ends.len() - 1];
                buckets[e].1.iter().zip(at..).for_each(|(&slot, i)| back[slot as usize] = i as u32);
                ends.push(at + buckets[e].1.len());
            }
            let compute = |n: usize| {
                let expert = copied[mine[n]].as_ref().map_or(&self.experts[mine[n]], |e| &**e);
                let x = gathered.narrow(0, ends[n], ends[n + 1] - ends[n]);
                let y = match expert[0].weight.device() == device {
                    true => MoeLayer::run_expert(expert, &x, activation),
                    false => MoeLayer::run_expert(&expert.iter().map(|l| l.to_device(device)).collect::<Vec<_>>(), &x, activation),
                };
                y.to_dtype(DType::F32)
            };
            let costs: Vec<usize> = ends.windows(2).map(|e| e[1] - e[0]).collect();
            let mut parts: Vec<Tensor> = Vec::new();
            while parts.len() < mine.len() {
                let (from, mut to) = (parts.len(), mine.len());
                let read = |e: &&usize| copied[**e].is_none();
                if let Some((kept, first)) = &self.kept {
                    // As many as are asked to the disk at once.
                    let mut coming = 0;
                    let more = |&&e: &&usize| {
                        coming += if read(&&e) { kept.bytes(first + e) } else { 0 };
                        coming <= ASKED
                    };
                    to = from + mine[from..].iter().take_while(more).count().max(1);
                    mine[from..to].iter().filter(read).for_each(|e| kept.ask(first + e));
                }
                parts.extend(device.at_once(&costs[from..to], |i| compute(from + i)));
                if let Some((kept, first)) = &self.kept {
                    mine[from..to].iter().filter(read).for_each(|e| kept.used(first + e));
                }
            }
            if count < tokens * k {
                // For the slots of the experts that are not here.
                parts.push(Tensor::zeros(&[1, embd], device));
            }
            let parts = Tensor::cat(&parts.iter().collect::<Vec<_>>(), 0);
            let each = parts.index_select(0, &back).reshape(&[tokens, k, embd]);
            (&each * &shares.unsqueeze(-1)).sum_axis(1).reshape(&[tokens, embd])
        };
        let many = |e: usize| copied[e].is_some() || self.lend && buckets[e].0.len() >= LENT;
        let used = || (0..buckets.len()).filter(|&e| !buckets[e].0.is_empty());
        // What the host needs goes first: reading it later would wait for the experts at work on the GPU.
        let moved = used().any(|e| !many(e)).then(|| match there != from {
            true => (h.to_dtype(DType::F32).to_device(there), routing.weights.to_device(there)),
            false => (h.clone(), routing.weights.clone()),
        });
        let lent = used().any(many).then(|| run(from, h, &routing.weights, &many));
        if lent.is_some() && moved.is_some() {
            // At the same time: what the GPU has to do must be on its way.
            from.flush().unwrap_or_else(|e| panic!("{e}"));
        }
        let own = moved.map(|(h, shares)| run(there, &h, &shares, &|e| !many(e)).to_device(from));
        let mut out = match (lent, own) {
            (Some(a), Some(b)) => &a + &b,
            (a, b) => a.or(b).expect("every token has an expert"),
        };
        out = normed(&out, norms.map(|n| &n.experts[1]));
        if let Some((shared, sgate)) = &self.shared {
            let h = &if norms.is_some() { normed(state, norms.map(|n| &n.shared[0])) } else { h.clone() };
            let s = MoeLayer::run_expert(shared, h, activation).to_dtype(DType::F32);
            let mut s = normed(&s, norms.map(|n| &n.shared[1]));
            if let Some(sg) = sgate {
                s = &s * &sg.forward(h).to_dtype(DType::F32).sigmoid();
            }
            out = &out + &s;
            if self.about.mean {
                out = &out * 0.5;
            }
        }
        if let Some(shift) = &self.shift {
            out = &out + shift;
        }
        out
    }
}

#[derive(Clone)]
#[allow(clippy::large_enum_variant)]
pub(crate) enum Feed {
    Dense {
        gate: Option<Linear>,
        up: Linear,
        down: Linear,
    },
    Moe(Box<MoeLayer>),
    None,
}

#[derive(Clone)]
pub(crate) struct Layer {
    pub attn_norm: Option<Norm>,
    pub mixer: Mixer,
    /// What reads the same as `mixer` and is added to what it gives: see [`Place::Beside`].
    pub beside: Option<RecurrentLayer>,
    pub attn_post_norm: Option<Norm>,
    /// The Jina v2 models whose queries and keys have norms add what came before once more, with this norm.
    pub again: Option<Norm>,
    pub cross: Option<Cross>,
    pub ffn_norm: Option<Norm>,
    pub feed: Feed,
    pub ffn_post_norm: Option<Norm>,
    /// See [`Config::layer_inputs`].
    pub inputs: Option<LayerInput>,
    /// What reads the states before attention and before the feed-forward layer: see [`Config::hyper`].
    pub hyper: Option<Box<[Hyper; 2]>>,
    /// See [`Config::engram`].
    pub engram: Option<Box<EngramLayer>>,
    /// What its state is multiplied by at the end.
    pub scale: Option<f32>,
    /// How far back it sees: see [`Config::windows`].
    pub window: Option<usize>,
}

/// The rotary tables of some positions, made when the first layer asks for them: those of 512 take the host 0.2 ms, in
/// which the GPU already has the products of that layer to do.
pub(crate) type Tables = LazyLock<(Tensor, Tensor), Box<dyn FnOnce() -> (Tensor, Tensor) + Send>>;

fn tables_of(rope: &Rope, at: &[[usize; 3]], axes: Option<[usize; 3]>, device: &Device) -> (Tensor, Tensor) {
    let axis = |a: usize| at.iter().map(|p| p[a]).collect::<Vec<_>>();
    if at.iter().all(|p| p[0] == p[1] && p[0] == p[2]) {
        return rope.tables(&axis(0), device);
    }
    let axes = axes.expect("a model without axes takes the positions of a text");
    assert_eq!(2 * axes.iter().sum::<usize>(), rope.dims, "axes {axes:?} of a head");
    let each = [0, 1, 2].map(|a| rope.tables(&axis(a), device));
    let starts = [0, axes[0], axes[0] + axes[1]];
    let join = |part: &dyn Fn(usize) -> Tensor| {
        let [t, y, x] = [0, 1, 2].map(|a| part(a).narrow(1, starts[a], axes[a]));
        Tensor::cat(&[&t, &y, &x], 1)
    };
    (join(&|a| each[a].0.clone()), join(&|a| each[a].1.clone()))
}

/// What attention needs to know of the positions of some tokens.
pub(crate) struct Places {
    /// Rotary tables, and those of the layers with a window where they differ.
    global: Tables,
    local: Option<Tables>,
    /// See [`Config::query_growth`]; `None` where it is 1.
    growth: Option<Tensor>,
    /// See [`Config::distance`]: of the longest text.
    apart: Option<Apart>,
}

/// What the scores get for the distances between tokens.
pub(crate) enum Apart {
    /// Of a text read whole, in the parts of [`both_ways`]: the rows are those of a part, and for the one that starts at `i` the
    /// columns that count are those from `start - i` on.
    Whole { bias: Tensor, start: usize },
    /// Of the next tokens of each sequence, over all that it has.
    Next(Vec<Tensor>),
}

impl Layer {
    /// Reads layer `i`, which is of the kind of layer `like` of `c`.
    pub fn load(w: &Reader, i: usize, c: &Config, like: usize) -> Result<Layer> {
        let p = |s: &str| format!("blk.{i}.{s}");
        let linear = |s: &str| Linear::load(w, i, s);
        let of_recurrent = c.recurrent.as_ref().filter(|r| r.layers[like]);
        let (recurrent, beside) = match of_recurrent {
            Some(r) if r.place == Place::Beside => (None, Some(RecurrentLayer::load(w, i, &r.kind)?)),
            r => (r, None),
        };
        let mixer = match (&c.delta, recurrent) {
            _ if c.latent.is_some() => Mixer::Latent(Latent::load(w, i, c)?),
            (_, Some(r)) => Mixer::Recurrent(RecurrentLayer::load(w, i, &r.kind)?),
            (Some((shape, linear)), None) if linear[like] => {
                Mixer::Delta(DeltaNet::load(w, i, shape)?)
            }
            _ => {
                let (each_kv, head_dim) = c.heads_of(like);
                let (heads, kv_heads) = (c.heads * head_dim, each_kv * head_dim);
                let (q, k, v) = if like >= c.caching() {
                    // Files have them all the same.
                    ["attn_k", "attn_v", "attn_k_norm"].iter().for_each(|name| w.skip(&p(&format!("{name}.weight"))));
                    (linear("attn_q")?, None, None)
                } else if w.contains(&p("attn_qkv.weight")) {
                    let parts = [("attn_q", heads), ("attn_k", kv_heads), ("attn_v", kv_heads)];
                    let [q, k, v] = Linear::split(w, i, "attn_qkv", parts)?;
                    (q, Some(k), Some(v))
                } else {
                    let same = c.value_norm && !w.contains(&p("attn_v.weight"));
                    (linear("attn_q")?, Some(linear("attn_k")?), if same { None } else { Some(linear("attn_v")?) })
                };
                let norm = |s: &str, all: usize| -> Result<Option<Norm>> {
                    let found = Norm::find(w, &p(s), c)?;
                    let each = if c.norm == NormKind::Rms { head_dim } else { all };
                    match found {
                        Some(n) if ![[each], [all]].iter().any(|len| n.scale.shape() == len) => {
                            Err(Error::Format(format!("{} of {:?} is not supported", p(s), n.scale.shape())))
                        }
                        found => Ok(found),
                    }
                };
                let out = linear("attn_output")?;
                Mixer::Attention(Attention {
                    q,
                    q_norm: norm("attn_q_norm", heads)?,
                    k_norm: if k.is_some() { norm("attn_k_norm", kv_heads)? } else { None },
                    v_norm: (c.value_norm && k.is_some()).then(|| Norm { scale: Tensor::ones(&[head_dim], out.weight.device()), shift: None }),
                    k,
                    v,
                    out,
                    kv_heads: each_kv,
                    head_dim,
                    sinks: c.sinks.then(|| w.tensor(&p("attn_sinks.weight"))).transpose()?.map(|t| t.to_dtype(DType::F32)),
                    gate: c.head_gates.then(|| linear("attn_gate")).transpose()?,
                    gated: c.delta.is_some(),
                    rotates: !c.unrotated[like],
                    sparse: c.sparse.as_ref().map(|s| Sparse::load(w, i, c, s).map(Box::new)).transpose()?,
                })
            }
        };
        let device = mixer.out().weight.device().clone();
        let norm = |s: &str| Norm::load(w, &p(s), c, &device).map(Some);
        let find = |s: &str| Norm::find(w, &p(s), c);
        // ModernBERT leaves out the first, after that of the embeddings.
        let bare = !c.norm_before || (c.norm_first && i == 0 && !w.contains(&p("attn_norm.weight")));
        let attn_norm = if bare { None } else { norm("attn_norm")? };
        if recurrent.is_some_and(|r| r.place == Place::Alone) {
            return Ok(Layer {
                attn_norm,
                mixer,
                beside,
                attn_post_norm: None,
                again: None,
                cross: None,
                ffn_norm: None,
                feed: Feed::None,
                ffn_post_norm: None,
                inputs: None,
                hyper: None,
                engram: None,
                scale: None,
                window: None,
            });
        }
        let after = match (c.norm_after, c.named_by_place) {
            (true, _) => norm("attn_output_norm")?,
            (false, true) => None,
            (false, false) => find("post_attention_norm")?,
        };
        // Then the layer of the experts has the norm before it.
        let norms = w.contains(&p("ffn_gate_inp.scale")).then(|| MoeNorms::load(w, i, c)).transpose()?;
        let before = match (c.flow, c.norm_before, c.named_by_place) {
            (Flow::Parallel, ..) | (_, false, _) => None,
            _ if norms.is_some() => None,
            (_, true, true) => norm("post_attention_norm")?,
            (_, true, false) => norm("ffn_norm")?,
        };
        // Jamba has experts only in some layers. In the others a file without them has no `ffn_down` either.
        let feed = if let Some(moe) = c.moe.filter(|m| m.has(like) && w.contains(&p("ffn_gate_inp.weight"))) {
            Feed::Moe(Box::new(MoeLayer::load(w, i, moe, c.gated, norms.map(|n| n.to_device(&device)))?))
        } else {
            let down = linear("ffn_down")?;
            let (gate, up) = if !c.gated {
                (None, linear("ffn_up")?)
            } else if w.contains(&p("ffn_gate.weight")) {
                (Some(linear("ffn_gate")?), linear("ffn_up")?)
            } else {
                // The first half of one matrix is the gate.
                let both = if w.contains(&p("ffn_gate_up.weight")) { "ffn_gate_up" } else { "ffn_up" };
                let half = down.weight.shape()[1];
                let [gate, up] = Linear::split(w, i, both, [("ffn_gate", half), ("ffn_up", half)])?;
                (Some(gate), up)
            };
            Feed::Dense { gate, up, down }
        };
        Ok(Layer {
            attn_norm,
            mixer,
            beside,
            attn_post_norm: after,
            again: if c.norm_after { find("attn_norm_2")? } else { None },
            cross: if c.within == WRITER { Some(Cross::load(w, i, c)?) } else { None },
            ffn_norm: before,
            feed,
            ffn_post_norm: if c.norm_after { norm("layer_output_norm")? } else { find("post_ffw_norm")? },
            inputs: if c.layer_inputs > 0 { Some(LayerInput::load(w, i, c)?) } else { None },
            hyper: match &c.hyper {
                Some(h) => Some(Box::new([Hyper::load(w, &p("hc_attn"), c, h)?, Hyper::load(w, &p("hc_ffn"), c, h)?])),
                None => None,
            },
            engram: match &c.engram {
                Some(e) if e.layer == like => Some(Box::new(EngramLayer::load(w, i, c, e)?)),
                _ => None,
            },
            scale: w.find(&p("layer_output_scale.weight"))?.map(|t| t.to_dtype(DType::F32).to_vec()[0]),
            window: c.windows[like],
        })
    }
    /// Where its weights are.
    pub fn device(&self) -> &Device {
        self.mixer.out().weight.device()
    }
    /// Its experts, if they are on the CPU.
    fn apart(&self) -> &[Expert] {
        match &self.feed {
            Feed::Moe(m) if *m.experts[0][0].weight.device() == Device::cpu() => &m.experts,
            _ => &[],
        }
    }
    /// The most that lending it takes at once: its matrices, or one of its experts.
    fn lent_bytes(&self) -> usize {
        let bytes = |all: &[&Linear]| all.iter().map(|l| l.weight.bytes()).sum::<usize>();
        let experts = self.apart().iter().map(|e| bytes(&e.iter().collect::<Vec<_>>()));
        let all = if *self.device() == Device::cpu() { bytes(&self.linears()) } else { 0 };
        all.saturating_sub(experts.clone().sum()).max(experts.max().unwrap_or(0))
    }
    /// A copy on another device, except for the experts, which go there when they are used.
    fn lent(&self, device: &Device) -> Layer {
        let mut all = self.clone();
        let experts = match &mut all.feed {
            Feed::Moe(m) => std::mem::take(&mut m.experts),
            _ => Vec::new(),
        };
        all.linears_mut().into_iter().for_each(|l| *l = l.to_device(device));
        if let Feed::Moe(m) = &mut all.feed {
            m.experts = experts;
            m.bias = m.bias.take().map(|t| t.to_device(device));
            m.shift = m.shift.take().map(|t| t.to_device(device));
            m.norms = m.norms.take().map(|n| n.to_device(device));
        }
        let there = |t: &mut Tensor| *t = t.to_device(device);
        match &mut all.mixer {
            Mixer::Attention(a) => {
                [&mut a.q_norm, &mut a.k_norm, &mut a.v_norm].into_iter().flatten().for_each(|n| *n = n.to_device(device));
                a.sinks.iter_mut().for_each(there);
                a.sparse.iter_mut().flat_map(|s| s.tensors()).for_each(there);
            }
            Mixer::Delta(d) => d.tensors().for_each(there),
            Mixer::Recurrent(m) => m.tensors().into_iter().for_each(there),
            Mixer::Latent(l) => l.tensors().for_each(there),
        }
        all.beside.iter_mut().flat_map(|m| m.tensors()).for_each(there);
        all.hyper.iter_mut().flat_map(|h| h.iter_mut()).flat_map(Hyper::tensors).for_each(there);
        all.engram.iter_mut().flat_map(|e| e.tensors()).for_each(there);
        let norms = [&mut all.attn_norm, &mut all.attn_post_norm, &mut all.again, &mut all.ffn_norm, &mut all.ffn_post_norm];
        norms.into_iter().flatten().chain(all.inputs.iter_mut().map(|i| &mut i.norm)).for_each(|n| *n = n.to_device(device));
        all
    }
    pub fn linears(&self) -> Vec<&Linear> {
        let mut all = match &self.mixer {
            Mixer::Attention(a) => [Some(&a.q), a.k.as_ref(), a.v.as_ref(), a.gate.as_ref(), Some(&a.out)].into_iter().flatten().collect(),
            Mixer::Delta(d) => [Some(&d.qkv), d.gate.as_ref(), Some(&d.beta), d.alpha.as_ref(), Some(&d.out)].into_iter().flatten().collect(),
            Mixer::Recurrent(m) => m.linears(),
            Mixer::Latent(l) => l.linears(),
        };
        all.extend(self.beside.iter().flat_map(|m| m.linears()));
        all.extend(self.inputs.iter().flat_map(|i| [&i.gate, &i.out]));
        if let Mixer::Attention(Attention { sparse: Some(s), .. }) = &self.mixer {
            all.extend(s.linears());
        }
        all.extend(self.hyper.iter().flat_map(|h| h.iter()).flat_map(Hyper::linears));
        all.extend(self.engram.iter().flat_map(|e| e.linears()));
        match &self.feed {
            Feed::Dense { gate, up, down } => all.extend(gate.iter().chain([up, down])),
            Feed::Moe(m) => {
                all.push(&m.gate);
                for ex in &m.experts {
                    all.extend(ex.iter());
                }
                if let Some((sh, sg)) = &m.shared {
                    all.extend(sh.iter());
                    if let Some(sg) = sg {
                        all.push(sg);
                    }
                }
            }
            Feed::None => {}
        }
        all
    }
    pub fn linears_mut(&mut self) -> Vec<&mut Linear> {
        let mut all = match &mut self.mixer {
            Mixer::Attention(a) => {
                let own = [Some(&mut a.q), a.k.as_mut(), a.v.as_mut(), a.gate.as_mut(), Some(&mut a.out)];
                own.into_iter().flatten().chain(a.sparse.iter_mut().flat_map(|s| s.linears_mut())).collect::<Vec<_>>()
            }
            Mixer::Delta(d) => {
                [Some(&mut d.qkv), d.gate.as_mut(), Some(&mut d.beta), d.alpha.as_mut(), Some(&mut d.out)].into_iter().flatten().collect()
            }
            Mixer::Recurrent(m) => m.linears_mut(),
            Mixer::Latent(l) => l.linears_mut(),
        };
        all.extend(self.beside.iter_mut().flat_map(|m| m.linears_mut()));
        all.extend(self.inputs.iter_mut().flat_map(|i| [&mut i.gate, &mut i.out]));
        all.extend(self.hyper.iter_mut().flat_map(|h| h.iter_mut()).flat_map(Hyper::linears_mut));
        all.extend(self.engram.iter_mut().flat_map(|e| e.linears_mut()));
        match &mut self.feed {
            Feed::Dense { gate, up, down } => all.extend(gate.iter_mut().chain([up, down])),
            Feed::Moe(m) => {
                all.push(&mut m.gate);
                for ex in &mut m.experts {
                    all.extend(ex.iter_mut());
                }
                if let Some((sh, sg)) = &mut m.shared {
                    all.extend(sh.iter_mut());
                    if let Some(sg) = sg {
                        all.push(sg);
                    }
                }
            }
            Feed::None => {}
        }
        all
    }
    /// By its name in GGUF, such as `attn_q`.
    pub fn linear(&mut self, name: &str) -> &mut Linear {
        let is = |l: &&mut Linear| l.name.rsplit('.').nth(1) == Some(name);
        self.linears_mut().into_iter().find(is).expect("a layer has it")
    }
}

pub struct Model {
    pub config: Config,
    embd: Tensor,
    norm: Norm,
    output: Linear,
    first: First,
    /// See [`Config::layer_inputs`].
    inputs: Option<LayerInputs>,
    /// What joins the states after the last layer: see [`Config::hyper`].
    joins: Option<Hyper>,
    engram: Option<Engram>,
    after: After,
    /// None if they are in `looped`.
    pub(crate) layers: Vec<Layer>,
    looped: Option<Looped>,
    adapters: Vec<Attached>,
    /// With layers on the CPU that do not fit in memory.
    pager: Option<Arc<Pager>>,
    /// The GPU that computes the layers of the CPU for long inputs: see [`Model::lend`].
    lender: Option<Device>,
    /// One for each GPU with layers whose experts are on the CPU.
    copies: Vec<Arc<Copies>>,
    /// The layers that write, if they are not these.
    writer: Option<Box<Model>>,
}

/// The tokens from which a GPU computes a layer of the CPU, as in llama.cpp: the weights go there once for all of them.
const LENT: usize = 32;

/// The tensor that a matrix is read from.
fn matrix(l: &Linear) -> Option<&Tensor> {
    match &l.weight {
        Weight::Lora(w) => match w.base() {
            Weight::Tensor(t) => Some(t),
            _ => None,
        },
        Weight::Tensor(t) => Some(t),
        _ => None,
    }
}

/// A LoRA adapter that a model was loaded with.
#[derive(Clone, Debug, Default)]
pub(crate) struct Attached {
    pub strength: f32,
    /// The matrices that it changes, by their names in GGUF, and its own scale for each.
    pub scales: BTreeMap<String, f32>,
    /// Whether another strength is possible: all that it changes is still beside the matrices.
    /// Not after [`Model::without_adapter`], which leaves it at 0.
    pub free: bool,
}

/// `len` positions of a session from `from` on, that go to `to`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piece {
    pub from: usize,
    pub to: usize,
    pub len: usize,
}

/// The state of one sequence: a cache per layer and the position reached. A clone shares the memory
/// until one of the two reads more tokens.
#[derive(Clone)]
pub struct Session {
    /// Of the layers with attention: the others leave theirs empty.
    pub(crate) caches: Vec<KvCache>,
    /// The tables of the first positions, by the position, the length and the layer that asked for
    /// them: a sequence that starts again and again, as when a small network completes each step of
    /// a larger one, would send the same ones to the device every time.
    places: HashMap<[usize; 3], Arc<Places>>,
    /// Of the layers with linear attention.
    pub(crate) deltas: Vec<DeltaState>,
    /// Of the layers with Mamba.
    mambas: Vec<MambaState>,
    /// What `deltas` and `mambas` were at some positions, the first ones first.
    points: Vec<Point>,
    /// Tokens read so far (for architectures without `KvCache` layers, such as pure Mamba).
    pub(crate) pos: usize,
    /// Of a model that reads a text whole and then writes.
    written: Option<Box<Written>>,
    /// The keys and values of that text for each layer that writes.
    crossed: Vec<(Tensor, Tensor)>,
}

/// Where a [`Session`] with linear attention or Mamba can go back to. The tensors are those of the session: they never
/// change, each step makes others.
#[derive(Clone)]
struct Point {
    len: usize,
    deltas: Vec<DeltaState>,
    mambas: Vec<MambaState>,
}

/// Points that a session has at most: each one takes memory of the device.
const POINTS: usize = 8;
/// Tokens between those that do not depend on the text.
const APART: usize = 4096;

/// Positions whose tables a [`Session`] keeps.
const KEPT: usize = 32;

impl Session {
    /// Of a model without linear attention or Mamba.
    pub fn of(caches: Vec<KvCache>) -> Session {
        let pos = caches.iter().map(KvCache::len).max().unwrap_or(0);
        Session {
            caches,
            places: HashMap::new(),
            deltas: Vec::new(),
            mambas: Vec::new(),
            points: Vec::new(),
            pos,
            written: None,
            crossed: Vec::new(),
        }
    }
    pub fn len(&self) -> usize {
        self.caches
            .iter()
            .map(KvCache::len)
            .max()
            .unwrap_or(0)
            .max(self.pos)
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Makes room for `len` positions at once, when their number is known.
    pub fn reserve(&mut self, len: usize) {
        self.caches.iter_mut().for_each(|c| c.reserve(len));
        self.written.iter_mut().for_each(|w| w.session.reserve(len));
    }
    /// Puts `next`, from [`Model::pick`], after what it has.
    pub fn join(&mut self, next: &Session) {
        for (cache, next) in self.caches.iter_mut().zip(&next.caches) {
            *cache = KvCache::cat(&[&*cache, next]);
        }
        self.pos += next.pos;
    }
    /// The cache of each layer, for [`KvPool::insert`]. With linear attention they are not all the
    /// state, and a pool cannot hold it.
    pub fn caches(&self) -> &[KvCache] {
        &self.caches
    }
    /// Tokens read so far.
    pub fn pos(&self) -> usize {
        self.pos
    }
    /// Whether this session can rewind to any earlier position.
    pub fn can_rewind(&self) -> bool {
        self.deltas.is_empty() && self.mambas.is_empty() && self.written.is_none()
    }
    /// How many positions [`Session::truncate`] would leave.
    pub fn reachable(&self, len: usize) -> usize {
        if self.can_rewind() || len >= self.len() {
            return len.min(self.len());
        }
        self.points.iter().map(|p| p.len).rfind(|&at| at <= len).unwrap_or(0)
    }
    /// Until where to read of a text of `end` tokens before calling [`Session::keep`], which `mark` says as well.
    pub fn stop(&self, mark: Option<usize>, end: usize) -> usize {
        if self.can_rewind() || self.written.is_some() {
            return end;
        }
        let len = self.len();
        let next = (len / APART + 1) * APART;
        mark.filter(|&m| m > len).map_or(next, |m| m.min(next)).min(end)
    }
    /// Keeps the state of now to come back to it, if the model has linear attention or Mamba and this is `mark` or one
    /// of the positions that are always kept. The first mark and the last ones stay.
    pub fn keep(&mut self, mark: Option<usize>) {
        let len = self.len();
        let wanted = len > 0 && (mark == Some(len) || len.is_multiple_of(APART));
        if self.can_rewind() || self.written.is_some() || !wanted || self.points.last().is_some_and(|p| p.len >= len) {
            return;
        }
        if self.points.len() == POINTS {
            // The first mark is the one that other texts can have too: what is before it goes first.
            let fixed = |i: usize| self.points[i].len.is_multiple_of(APART);
            self.points.remove(usize::from(!fixed(0) || fixed(1)));
        }
        self.points.push(Point { len, deltas: self.deltas.clone(), mambas: self.mambas.clone() });
    }
    /// Forgets everything after the first `len` positions and returns how many are left. With linear attention or Mamba
    /// it goes back to the last position not after `len` that [`Session::keep`] kept, or to none.
    pub fn truncate(&mut self, len: usize) -> usize {
        let len = self.reachable(len);
        if len < self.len() {
            self.back_to(len);
        }
        len
    }
    /// [`Session::truncate`] after a [`Model::forward`] that did not get to its end, when some layers may have read
    /// the tokens and others not. `len` is not more than there were before it.
    pub fn undo(&mut self, len: usize) -> usize {
        let len = match self.can_rewind() {
            true => len,
            // A state half read is of no use.
            false => self.points.iter().map(|p| p.len).rfind(|&at| at <= len).unwrap_or(0),
        };
        self.back_to(len);
        len
    }
    /// To a position that has a point, if the model needs them.
    fn back_to(&mut self, len: usize) {
        self.points.retain(|p| p.len <= len);
        match self.points.last() {
            Some(point) if len > 0 => {
                self.deltas.clone_from(&point.deltas);
                self.mambas.clone_from(&point.mambas);
            }
            _ => {
                self.deltas.fill(DeltaState::default());
                self.mambas.fill(MambaState::default());
            }
        }
        self.caches.iter_mut().for_each(|c| c.truncate(len));
        // Only to the start: what was read of a text says nothing of part of it.
        self.written.iter_mut().for_each(|w| w.clear());
        self.pos = len;
    }
    /// A copy on other devices, by the number of the layer, without the room for more positions.
    pub fn to_devices<'d>(&self, device: impl Fn(usize) -> &'d Device) -> Session {
        let caches = self.caches.iter().enumerate().map(|(i, c)| c.to_device(device(i))).collect();
        let mut new = Session { caches, places: HashMap::new(), ..self.clone() };
        new.states().for_each(|(i, t)| *t = t.to_device(device(i)));
        let all = new.points.iter_mut().map(|p| &mut p.deltas).chain([&mut new.deltas]);
        all.flat_map(|deltas| deltas.iter_mut().enumerate()).for_each(|(i, d)| d.index.keys = d.index.keys.to_device(device(i)));
        // A model of this kind is on one device.
        for s in new.written.iter_mut().map(|w| &mut w.session) {
            s.caches.iter_mut().for_each(|c| *c = c.to_device(device(0)));
            s.crossed.iter_mut().for_each(|(k, v)| (*k, *v) = (k.to_device(device(0)), v.to_device(device(0))));
            s.places.clear();
        }
        new
    }
    /// Its state in layer `i`, on another device.
    fn guest(&self, i: usize, device: &Device) -> Guest {
        let delta = self.deltas.get(i).map(|d| d.to_device(device));
        let mamba = self.mambas.get(i).map(|m| m.to_device(device));
        (self.caches[i].to_device(device), delta.unwrap_or_default(), mamba.unwrap_or_default())
    }
    /// What such a copy takes.
    pub fn bytes(&self) -> usize {
        let states: usize = self.clone().states().map(|(_, t)| t.dtype().bytes(t.len())).sum();
        let crossed = self.crossed.iter().flat_map(|(k, v)| [k, v]).map(|t| t.dtype().bytes(t.len())).sum::<usize>();
        let deltas = self.points.iter().map(|p| &p.deltas).chain([&self.deltas]);
        let indexes = deltas.flatten().map(|d| d.index.keys.bytes()).sum::<usize>();
        states + indexes + crossed + self.caches.iter().map(KvCache::bytes).sum::<usize>() + self.written.as_ref().map_or(0, |w| w.session.bytes())
    }
    /// Its tensors by name, for a file, and the positions of its points if it needs them. `like` is as for
    /// [`Session::unpack`].
    pub fn pack(&self, like: &Session) -> (BTreeMap<String, Tensor>, Option<Vec<usize>>) {
        let mut all = BTreeMap::new();
        for (i, (k, v)) in self.caches.iter().enumerate().filter_map(|(i, c)| Some((i, c.get()?))) {
            all.extend([(format!("{i}.k"), stored(k)), (format!("{i}.v"), stored(v))]);
        }
        // Those of a point are the first ones of these.
        for (i, (keys, _)) in self.deltas.iter().enumerate().filter_map(|(i, d)| Some((i, d.index.keys.get()?))) {
            all.insert(format!("{i}.index"), keys);
        }
        let mut lens = like.clone();
        lens.points.clear();
        let lens: Vec<usize> = lens.states().map(|(_, t)| t.shape()[0]).collect();
        for (n, (_, t)) in self.clone().states().enumerate() {
            // After a few tokens, `DeltaState::kept` has more than the state behind it.
            let len = lens[n % lens.len()];
            let more = t.rank() == 1 && len < t.shape()[0];
            all.insert(format!("state.{n}"), if more { t.narrow(0, 0, len) } else { t.clone() });
        }
        (all, (!self.can_rewind()).then(|| self.points.iter().map(|p| p.len).collect()))
    }
    /// What [`Session::pack`] gave of `len` positions, whose tensors have to be as those of `like`, another session of
    /// the same model.
    pub fn unpack(like: &Session, len: usize, points: &[usize], mut all: BTreeMap<String, Tensor>) -> Result<Session> {
        let mut take = |name: String, dtype: DType, shape: &[usize]| {
            let found = all.remove(&name).filter(|t| t.dtype() == dtype && t.shape() == shape);
            found.ok_or_else(|| Error::Format(format!("{name} is not a {dtype:?} of {shape:?}")))
        };
        let mut new = Session { places: HashMap::new(), points: Vec::new(), pos: len, ..like.clone() };
        for (i, cache) in new.caches.iter_mut().enumerate() {
            let Some((k, v)) = cache.get() else { continue };
            let mut read = |name: &str, t: &Tensor| {
                let mut shape = t.shape().to_vec();
                let time = shape.len() - 2;
                shape[time] = len;
                let name = format!("{i}.{name}");
                if !t.dtype().is_quantized() {
                    return take(name, t.dtype(), &shape);
                }
                let bytes = [&shape[..time + 1], &[t.dtype().bytes(shape[time + 1])]].concat();
                Ok(Tensor::from_bytes(&take(name, DType::U8, &bytes)?.to_bytes(), &shape, t.dtype(), &Device::cpu()))
            };
            *cache = KvCache::of(read("k", &k)?, read("v", &v)?);
        }
        let point = |&len: &usize| Point { len, deltas: like.deltas.clone(), mambas: like.mambas.clone() };
        new.points = points.iter().take(POINTS).map(point).collect();
        for (n, (_, t)) in new.states().enumerate() {
            *t = take(format!("state.{n}"), t.dtype(), t.shape())?;
        }
        for (i, delta) in like.deltas.iter().enumerate() {
            let (Some(shape), groups) = (delta.index.shape, delta.index.groups(len)) else { continue };
            let keys = match groups {
                0 => KvCache::new(),
                _ => {
                    let keys = take(format!("{i}.index"), DType::F32, &[1, 1, groups, shape.key])?;
                    let values = keys.narrow(3, 0, 1);
                    KvCache::of(keys, values)
                }
            };
            for p in &mut new.points {
                let mut part = keys.clone();
                part.truncate(delta.index.groups(p.len));
                p.deltas[i].index.keys = part;
            }
            new.deltas[i].index.keys = keys;
        }
        match all.keys().next() {
            Some(name) => Err(Error::Format(format!("{name} is not of the model"))),
            None => Ok(new),
        }
    }
    /// The tensors of the layers with linear attention or Mamba, now and at each point, with the number of the layer.
    fn states(&mut self) -> impl Iterator<Item = (usize, &mut Tensor)> {
        let points = self.points.iter_mut().map(|p| (&mut p.deltas, &mut p.mambas));
        points.chain([(&mut self.deltas, &mut self.mambas)]).flat_map(|(deltas, mambas)| {
            let deltas = deltas.iter_mut().enumerate().flat_map(|(i, s)| s.tensors().map(move |t| (i, t)));
            deltas.chain(mambas.iter_mut().enumerate().flat_map(|(i, s)| s.tensors().map(move |t| (i, t))))
        })
    }
}

/// Tokens of one sequence that go through the layers together with those of others: see
/// [`Model::forward_batch`].
pub struct Part<'a> {
    pub tokens: &'a [u32],
    pub session: &'a mut Session,
    /// After how many of its tokens, the last ones, the logits are wanted.
    pub logits: usize,
}

/// Sequences whose caches are in a pool, and the next token of each.
pub struct Next<'a> {
    pub pool: &'a mut KvPool,
    pub ids: &'a [usize],
    pub tokens: &'a [u32],
}

/// Whose are the rows that go through a layer: first one of each sequence of a pool, and then some
/// of each sequence with a cache of its own.
pub(crate) struct Shares<'a> {
    /// The pool, its step and the number of the layer.
    pool: Option<(&'a mut KvPool, &'a mut PoolStep, usize)>,
    own: Vec<Own<'a>>,
    /// What the layer gets of each row: see [`Config::layer_inputs`].
    pub inputs: Option<Tensor>,
    /// Where the caches are, for the layers that only read them.
    device: Option<&'a Device>,
}

/// Rows that follow each other of one sequence, and how many positions it has up to the last one.
struct Run {
    sequence: usize,
    end: usize,
    rows: usize,
}

/// What a sequence has in a layer of the CPU, on the GPU that computes it: see [`Model::lend`].
type Guest = (KvCache, DeltaState, MambaState);

/// How many rows a sequence has, and its state in this layer.
struct Own<'a> {
    rows: usize,
    cache: &'a mut KvCache,
    delta: Option<&'a mut DeltaState>,
    mamba: Option<&'a mut MambaState>,
    /// The keys and values of the text that it answers.
    crossed: Option<&'a (Tensor, Tensor)>,
}

impl<'a> Shares<'a> {
    /// The tokens that the rows of each sequence attend to: see [`Sparse::choose`].
    fn choose(&mut self, c: &Config, layer: &Sparse, h: &Tensor, tables: &Tables) -> Vec<Option<Chosen>> {
        assert!(self.pool.is_none(), "a pool has no state for these layers");
        let (mut at, one) = (0, self.own.len() == 1);
        let each = self.own.iter_mut().map(|own| {
            let index = &mut own.delta.as_mut().expect("sparse attention has a state").index;
            at += own.rows;
            if one {
                return layer.choose(c, h, tables, own.cache.len(), index);
            }
            let part = |t: &Tensor| t.narrow(0, at - own.rows, own.rows);
            let (cos, sin) = &**tables;
            layer.choose(c, &part(h), &(part(cos), part(sin)), own.cache.len(), index)
        });
        each.collect()
    }

    /// What `layer` gives for the rows of each sequence, whose states change.
    fn recurrent(&mut self, layer: &RecurrentLayer, h: &Tensor) -> Tensor {
        assert!(self.pool.is_none(), "a pool has no state for these layers");
        let mut at = 0;
        let each = self.own.iter_mut().map(|own| {
            let state = own.mamba.as_mut().expect("it has a state");
            at += own.rows;
            layer.forward(&h.narrow(0, at - own.rows, own.rows), state)
        });
        joined(each.collect(), 0)
    }

    pub fn one(
        rows: usize,
        cache: &'a mut KvCache,
        delta: Option<&'a mut DeltaState>,
        mamba: Option<&'a mut MambaState>,
    ) -> Shares<'a> {
        Shares {
            pool: None,
            own: vec![Own {
                rows,
                cache,
                delta,
                mamba,
                crossed: None,
            }],
            inputs: None,
            device: None,
        }
    }

    /// [`Shares::attention`] for the layers that read the keys and values of another one.
    fn over(&mut self, q: &Tensor, options: &AttentionOptions) -> Tensor {
        // The queries go there: a few rows, and not all that the text has.
        let (from, there) = (q.device(), self.device.unwrap_or(q.device()));
        let q = q.to_device(there);
        let (mut at, mut all) = (0, Vec::new());
        if let Some((pool, step, layer)) = &mut self.pool {
            at = step.positions().count();
            all.push(pool.attention_over(*layer, step, &q.narrow(2, 0, at), options));
        }
        for own in &self.own {
            all.push(own.cache.attention_over(&q.narrow(2, at, own.rows), options));
            at += own.rows;
        }
        joined(all, 2).to_device(from)
    }

    /// The attention of queries, keys and values `[1, heads, rows, size]`, with the caches of each sequence, and with
    /// the scores of attending to nothing if there are. `chosen` is what [`Shares::choose`] gave.
    pub fn attention(&mut self, qkv: [&Tensor; 3], sinks: Option<&Tensor>, apart: Option<&Apart>, chosen: Option<&[Option<Chosen>]>, options: &AttentionOptions) -> Tensor {
        let t = qkv[0].shape()[2];
        // The rows from `at` on, without a copy if they are all.
        let part = |at: usize, rows: usize| qkv.map(|x| if rows == t { x.clone() } else { x.narrow(2, at, rows) });
        let (mut at, mut all) = (0, Vec::new());
        if let Some((pool, step, layer)) = &mut self.pool {
            at = step.positions().count();
            let [q, k, v] = part(0, at);
            all.push(match sinks {
                Some(sinks) => pool.attention_with_sinks(*layer, step, [&q, &k, &v], sinks, options),
                None => pool.attention(*layer, step, &q, &k, &v, options),
            });
        }
        for (i, own) in self.own.iter_mut().enumerate() {
            let [q, k, v] = part(at, own.rows);
            all.push(match sinks {
                _ if let Some(Some(chosen)) = chosen.map(|all| &all[i]) => {
                    sparse::attend(own.cache, [&q, &k, &v], chosen, options)
                }
                _ if let (true, Some(Apart::Next(each))) = (options.causal, apart) => {
                    let (k, v) = own.cache.append(&k, &v);
                    attention_with(&q, &k, &v, Some(&each[i]), options)
                }
                _ if !options.causal => both_ways([&q, &k, &v], apart, options),
                Some(sinks) => own.cache.attention_with_sinks(&q, &k, &v, sinks, options),
                None => own.cache.attention_with(&q, &k, &v, options),
            });
            at += own.rows;
        }
        joined(all, 2)
    }
}

/// The attention of a whole text whose tokens also see those after them, half of the window to each side if there is one.
fn both_ways([q, k, v]: [&Tensor; 3], apart: Option<&Apart>, options: &AttentionOptions) -> Tensor {
    let t = q.shape()[2];
    let plain = AttentionOptions { window: None, ..*options };
    let half = options.window.map(|w| w / 2).filter(|half| half + 1 < t);
    // In parts, or the scores would take memory with the square of the text.
    let part = |at: usize| {
        let end = t.min(at + BATCH);
        let q = q.narrow(2, at, end - at);
        let bias = apart.map(|a| match a {
            Apart::Whole { bias, .. } if bias.shape() == [1, q.shape()[1], t, t] => bias.clone(),
            Apart::Whole { bias, start } => bias.narrow(2, 0, end - at).narrow(3, start - at, t),
            Apart::Next(_) => unreachable!("of a model that writes"),
        });
        let Some(half) = half else { return attention_with(&q, k, v, bias.as_ref(), &plain) };
        assert!(bias.is_none(), "distances with a window");
        let (from, to) = (at.saturating_sub(half), t.min(end + half));
        let seen = (at..end).flat_map(|i| (from..to).map(move |j| i32::from(i.abs_diff(j) <= half)));
        let mask = Tensor::from_i32(seen.collect(), &[end - at, to - from], q.device()).to_dtype(DType::Bool);
        let [k, v] = [k, v].map(|x| x.narrow(2, from, to - from));
        attention_with(&q, &k, &v, Some(&mask), &plain)
    };
    joined((0..t).step_by(BATCH).map(part).collect(), 2)
}

/// What came out for each sequence, one after another along `axis`.
/// Keys or values as a file of safetensors has them: blocks as bytes.
fn stored(t: Tensor) -> Tensor {
    if !t.dtype().is_quantized() {
        return t;
    }
    let mut shape = t.shape().to_vec();
    let head = shape.last_mut().unwrap();
    *head = t.dtype().bytes(*head);
    Tensor::from_bytes(&t.to_bytes(), &shape, DType::U8, &Device::cpu())
}

fn joined(all: Vec<Tensor>, axis: isize) -> Tensor {
    match &all[..] {
        [one] => one.clone(),
        all => Tensor::cat(&all.iter().collect::<Vec<_>>(), axis),
    }
}

/// What a layer computes. It depends on the configuration alone, so a layer can run without the rest
/// of the model.
impl Config {
    fn norm(&self, x: &Tensor, norm: &Norm) -> Tensor {
        match self.norm {
            NormKind::Rms => x.rms_norm(&norm.scale, self.eps),
            NormKind::Layer | NormKind::Plain => layer_norm_scaled(x, self.eps, &norm.scale, norm.shift.as_ref()),
        }
    }

    /// Of sequences of one row or of a text from its start.
    pub(crate) fn places(&self, positions: &[usize], device: &Device) -> Places {
        self.places_at(&positions.iter().map(|&p| [p; 3]).collect::<Vec<_>>(), device)
    }

    #[cfg(test)]
    pub(crate) fn tables_at(&self, positions: &[[usize; 3]], device: &Device) -> (Tensor, Tensor) {
        self.places_at(positions, device).global.clone()
    }

    /// Of positions with an axis each for time, row and column. Text has the same in the three.
    fn places_at(&self, positions: &[[usize; 3]], device: &Device) -> Places {
        let length = positions.iter().map(|p| p[0] + 1).max().unwrap_or(0);
        self.places_in(positions, &[(positions.len(), length)], device)
    }

    /// `lengths` says how many of the positions are of each sequence, in order, and how long the
    /// sequence is with all that it is reading.
    fn places_in(&self, positions: &[[usize; 3]], lengths: &[(usize, usize)], device: &Device) -> Places {
        let c = self;
        let at: Arc<[[usize; 3]]> = positions.into();
        let tables = |rope: &Rope| -> Tables {
            let (rope, at, axes, device) = (rope.clone(), at.clone(), c.axes, device.clone());
            LazyLock::new(Box::new(move || tables_of(&rope, &at, axes, &device)))
        };
        let stretched = |factor: f32| -> Tables {
            let rope = |length| c.rope.clone().with_dynamic_ntk(factor, c.context, length);
            let each: Vec<_> = lengths.iter().map(|&(rows, length)| (rows, rope(length))).collect();
            let (at, axes, device) = (at.clone(), c.axes, device.clone());
            LazyLock::new(Box::new(move || {
                let mut from = 0;
                let each = each.iter().map(|(rows, rope)| {
                    from += rows;
                    tables_of(rope, &at[from - rows..from], axes, &device)
                });
                let (cos, sin) = each.unzip();
                (joined(cos, 0), joined(sin, 0))
            }))
        };
        let global = match c.dynamic {
            Some(factor) if lengths.iter().any(|&(_, length)| length > c.context) => stretched(factor),
            _ => tables(&c.rope),
        };
        let positions: Vec<usize> = positions.iter().map(|p| p[0]).collect();
        let growth = c.query_growth.and_then(|(beta, length)| {
            // Nothing to do in the first `length` positions, where most texts stay.
            let grow = |p: &usize| 1.0 + beta * ((p / length) as f32 + 1.0).ln();
            positions.iter().any(|&p| p >= length).then(|| {
                let each = positions.iter().map(grow).collect();
                Tensor::from_vec(each, &[positions.len(), 1], device)
            })
        });
        Places {
            global,
            local: c.local_rope.as_ref().map(tables),
            growth,
            apart: c.distance.as_ref().map(|distance| {
                if c.causal {
                    let mut at = 0;
                    let each = lengths.iter().map(|&(rows, _)| {
                        let from = positions[at];
                        at += rows;
                        distance.bias(c.heads, rows, -(from as i64), from + rows, true, device)
                    });
                    return Apart::Next(each.collect());
                }
                let longest = lengths.iter().map(|l| l.0).max().unwrap_or(1);
                let start = (longest - 1) / BATCH * BATCH;
                let bias = distance.bias(c.heads, longest.min(BATCH), -(start as i64), start + longest, false, device);
                Apart::Whole { bias, start }
            }),
        }
    }

    /// The state after `layer`. The rows of `x` belong to the sequences of `shares`, in order, and
    /// each one sees only what is in its cache and its own rows.
    pub(crate) fn step(&self, layer: &Layer, x: &Tensor, places: &Places, shares: &mut Shares) -> Tensor {
        let all = Vec::from_iter(0..x.shape()[0] as u32);
        self.step_for(layer, x, places, shares, &all).expect("some rows")
    }

    /// The rows `wanted` of what [`Config::step`] gives, `None` if there are none. The caches get all of them, but only
    /// these go through the rest of the layer: after the last one of a prompt nobody reads the others.
    fn step_for(
        &self,
        layer: &Layer,
        x: &Tensor,
        places: &Places,
        shares: &mut Shares,
        wanted: &[u32],
    ) -> Option<Tensor> {
        let all = wanted.len() == x.shape()[0];
        if layer.cross.is_some() && !all {
            // Each row has to be beside those of its sequence.
            let y = self.step(layer, x, places, shares);
            return (!wanted.is_empty()).then(|| y.select(wanted));
        }
        let pick = |x: &Tensor| if all { x.clone() } else { x.select(wanted) };
        let normed = |x: &Tensor, norm: &Option<Norm>| match norm {
            Some(n) => self.norm(x, n),
            None => x.clone(),
        };
        // `x` with what a block adds.
        let sum = |x: &Tensor, y: Tensor, norm: &Option<Norm>| match self.residual_scale {
            _ if self.norm_after => normed(&(x + &y), norm),
            Some(scale) => x + &(&normed(&y, norm) * scale),
            None => x + &normed(&y, norm),
        };
        let taken = layer.engram.as_ref().map(|e| {
            let (found, mut at) = (shares.inputs.clone().expect("what the table has of each token"), 0);
            let each = shares.own.iter_mut().map(|own| {
                let state = own.delta.as_mut().expect("the layer has a state");
                at += own.rows;
                let part = |t: &Tensor| t.narrow(0, at - own.rows, own.rows);
                e.forward(self, &part(x), &part(&found), state)
            });
            joined(each.collect(), 0)
        });
        let x = taken.as_ref().unwrap_or(x);
        let (h, inject) = match &layer.hyper {
            Some(hyper) => hyper[0].mix(x, self.eps),
            None => (normed(x, &layer.attn_norm), None),
        };
        let a = match (&layer.mixer, &self.delta) {
            (Mixer::Attention(a), _) => {
                let seen = self.heads(a, layer.window, &h, places, shares);
                (!wanted.is_empty()).then(|| {
                    let seen = pick(&seen);
                    let Some(gate) = &a.gate else { return a.out.forward(&seen) };
                    let each = seen.reshape(&[wanted.len(), self.heads, a.head_dim]);
                    let gate = gate.forward(&pick(&h)).sigmoid().unsqueeze(-1);
                    a.out.forward(&(&each * &gate).reshape(seen.shape()))
                })
            }
            (Mixer::Latent(l), _) => {
                let seen = l.heads(self, &h, &places.global, places.growth.as_ref(), shares);
                (!wanted.is_empty()).then(|| l.out.forward(&pick(&seen)))
            }
            (Mixer::Delta(d), Some((shape, _))) => {
                assert!(shares.pool.is_none(), "a pool has no state for linear attention");
                let mut at = 0;
                let each = shares.own.iter_mut().map(|own| {
                    let state = own.delta.as_mut().expect("linear attention has a state");
                    at += own.rows;
                    d.forward(&h.narrow(0, at - own.rows, own.rows), shape, self.eps, state)
                });
                let y = joined(each.collect(), 0);
                (!wanted.is_empty()).then(|| pick(&y))
            }
            (Mixer::Recurrent(m), _) => {
                let y = shares.recurrent(m, &h);
                if m.is_whole() {
                    return (!wanted.is_empty()).then(|| pick(&y));
                }
                (!wanted.is_empty()).then(|| pick(&y))
            }
            _ => unreachable!("mixer matches config"),
        };
        // Also if nobody reads its rows, for its state.
        let beside = layer.beside.as_ref().map(|m| shares.recurrent(m, &h));
        let a = match beside {
            Some(y) => &a? + &pick(&y),
            None => a?,
        };
        let before = pick(x);
        let x = match &inject {
            Some(inject) => Hyper::add(&before, &a, &pick(inject)),
            None => sum(&before, a, &layer.attn_post_norm),
        };
        let x = if layer.again.is_some() { sum(&before, x, &layer.again) } else { x };
        let x = match &layer.cross {
            Some(cross) => &x + &cross.forward(self, &x, shares),
            None => x,
        };
        if matches!(layer.feed, Feed::None) {
            return Some(x);
        }
        let mut inject = None;
        let h = match self.flow {
            _ if let Some(hyper) = &layer.hyper => {
                let (h, more) = hyper[1].mix(&x, self.eps);
                inject = more;
                h
            }
            Flow::Serial => normed(&x, &layer.ffn_norm),
            Flow::Parallel => pick(&h),
            Flow::ParallelTwoNorms => normed(&before, &layer.ffn_norm),
        };
        let y = self.feed(layer, &h);
        let mut x = match &inject {
            Some(inject) => Hyper::add(&x, &y, inject),
            None => sum(&x, y, &layer.ffn_post_norm),
        };
        if let Some(input) = &layer.inputs {
            let of = pick(shares.inputs.as_ref().expect("what the layer gets of each token"));
            let y = input.out.forward(&(&self.activation.of(&input.gate.forward(&x)) * &of));
            x = &x + &self.norm(&y, &input.norm);
        }
        Some(match layer.scale {
            Some(scale) => &x * scale,
            None => x,
        })
    }

    /// What the heads of attention give, `[rows, heads * head_dim]`, before the last product.
    fn heads(
        &self,
        layer: &Attention,
        window: Option<usize>,
        h: &Tensor,
        places: &Places,
        shares: &mut Shares,
    ) -> Tensor {
        let c = self;
        let (t, hd) = (h.shape()[0], layer.head_dim);
        let local = places.local.as_ref().zip(c.local_rope.as_ref()).filter(|_| window.is_some());
        let (tables, rope) = local.unwrap_or((&places.global, &c.rope));
        let options = AttentionOptions {
            scale: c.score_scale,
            softcap: c.score_cap,
            window,
            causal: self.causal,
            ..AttentionOptions::causal()
        };
        if let Some(a) = self.attention_in_one(layer, h, places, (tables, rope), &options, shares) {
            return a;
        }
        let (cos, sin) = &**tables;
        let split = |x: Tensor, heads: usize| x.reshape(&[1, t, heads, hd]).permute(&[0, 2, 1, 3]);
        let clamped = |x: Tensor| match c.clamp {
            Some(most) => x.clamp(-most, most),
            None => x,
        };
        // A norm of all the heads together goes before they are split, and that of each one after.
        let whole = |x: Tensor, norm: &Option<Norm>| match norm {
            Some(n) if n.scale.len() != hd => c.norm(&x, n),
            _ => x,
        };
        let mut q = clamped(layer.q.forward(h));
        let gate = layer.gated.then(|| {
            let both = q.reshape(&[t, c.heads, 2 * hd]);
            q = both.narrow(2, 0, hd);
            both.narrow(2, hd, hd).reshape(&[t, c.heads * hd]).sigmoid()
        });
        let ready = |x: Tensor, norm: &Option<Norm>| {
            let rotate = |x: &Tensor| if layer.rotates { rope.rotate(x, cos, sin) } else { x.clone() };
            match norm.as_ref().filter(|n| n.scale.len() == hd) {
                Some(n) if c.rotate_first => c.norm(&rotate(&x), n),
                Some(n) => rotate(&c.norm(&x, n)),
                None => rotate(&x),
            }
        };
        let chosen = layer.sparse.as_ref().map(|s| shares.choose(c, s, h, tables));
        let mut q = ready(split(whole(q, &layer.q_norm), c.heads), &layer.q_norm);
        if let Some(growth) = &places.growth {
            q = &q * growth;
        }
        let a = match &layer.k {
            None => shares.over(&q, &options),
            Some(k) => {
                let k = clamped(k.forward(h));
                let v = layer.v.as_ref().map_or_else(|| k.clone(), |v| clamped(v.forward(h)));
                let v = split(c.values(layer, v), layer.kv_heads);
                let k = ready(split(whole(k, &layer.k_norm), layer.kv_heads), &layer.k_norm);
                shares.attention([&q, &k, &v], layer.sinks.as_ref(), places.apart.as_ref(), chosen.as_deref(), &options)
            }
        };
        let mut a = a.permute(&[0, 2, 1, 3]).reshape(&[t, c.heads * hd]);
        if let Some(gate) = &gate {
            a = &a * gate;
        }
        a
    }

    /// The values after their norm, if they have it.
    fn values(&self, layer: &Attention, v: Tensor) -> Tensor {
        let Some(norm) = &layer.v_norm else { return v };
        let t = v.shape()[0];
        self.norm(&v.reshape(&[t, layer.kv_heads, layer.head_dim]), norm).reshape(&[t, layer.kv_heads * layer.head_dim])
    }

    /// The usual attention, before its last product, when all the rows are of a pool or of one
    /// sequence. `None`, with nothing done, for the rest.
    fn attention_in_one(
        &self,
        layer: &Attention,
        h: &Tensor,
        places: &Places,
        (tables, rope): (&Tables, &Rope),
        options: &AttentionOptions,
        shares: &mut Shares,
    ) -> Option<Tensor> {
        if !self.causal || places.apart.is_some() || layer.gated || layer.sparse.is_some() || layer.sinks.is_some() || places.growth.is_some() || self.clamp.is_some() || shares.pool.iter().len() + shares.own.len() != 1 {
            return None;
        }
        let key = layer.k.as_ref()?;
        let all = [&layer.q, key, layer.v.as_ref().unwrap_or(key)];
        let biases = match all.map(|l| l.bias.as_ref()) {
            [Some(_), ..] if layer.v_norm.is_some() => return None,
            [Some(q), Some(k), Some(v)] => Some([q, k, v]),
            [None, None, None] => None,
            _ => return None,
        };
        let norms = match (&layer.q_norm, &layer.k_norm) {
            (Some(q), Some(k)) if self.norm == NormKind::Rms && [q, k].iter().all(|n| n.scale.len() == layer.head_dim) => {
                Some(([&q.scale, &k.scale], self.eps))
            }
            (None, None) => None,
            _ => return None,
        };
        let [q, k, v] = match &layer.v {
            Some(_) => Linear::products(all, h),
            None => {
                let [q, k] = Linear::products([&layer.q, key], h);
                [q, k.clone(), k]
            }
        };
        let v = self.values(layer, v);
        // Only now: the products are on their way.
        let (cos, sin) = &**tables;
        let projected = Projected {
            q: &q,
            k: &k,
            v: &v,
            heads: self.heads,
            kv_heads: layer.kv_heads,
            biases,
            norms,
            rope: layer.rotates.then_some((rope, cos, sin)),
            rotate_first: self.rotate_first,
        };
        Some(match (&mut shares.pool, &mut shares.own[..]) {
            (Some((pool, step, layer)), _) => pool.attention_of(*layer, step, &projected, options),
            (None, [own]) => own.cache.attention_of(&projected, options),
            _ => unreachable!("there is one"),
        })
    }

    pub(crate) fn feed(&self, layer: &Layer, h: &Tensor) -> Tensor {
        match &layer.feed {
            Feed::Dense { gate: None, up, down } => down.forward(&self.activation.of(&up.forward(h))),
            Feed::Dense { gate: Some(gate), up, down } => {
                let both = [gate, up];
                let silu = self.activation == Activation::Silu;
                if silu && both.iter().all(|l| l.bias.is_none()) {
                    both.iter().for_each(|l| seen(&l.name, h));
                    return down.forward(&Weight::swiglu(&gate.weight, &up.weight, h));
                }
                let [g, u] = Linear::products(both, h);
                down.forward(&self.activation.gated(&gate.biased(g), &up.biased(u)))
            }
            Feed::Moe(moe) => moe.forward(h, self.activation),
            Feed::None => h.clone(),
        }
    }
}

impl Model {
    /// Reads a GGUF model to the devices and in the types that `w` says. [`crate::Source`] opens the
    /// other formats too.
    pub fn load(w: &Weights) -> Result<Model> {
        let g = w.gguf().ok_or_else(|| Error::Format("the model is not a GGUF file".into()))?;
        Model::whole(w, Config::from_gguf(g)?)
    }

    /// [`Model::with_config`] of weights that are all of the model: it fails if some are not read.
    pub(crate) fn whole(w: &Weights, config: Config) -> Result<Model> {
        let w = Reader::new(w);
        let model = Model::read(&w, config)?;
        w.finish(&model.config)?;
        Ok(model)
    }

    /// Reads weights with the names of GGUF.
    pub fn with_config(w: &Weights, config: Config) -> Result<Model> {
        Model::read(&Reader::new(w), config)
    }

    /// Reads the layers, with what `config` can only know from them.
    fn stack(w: &Reader, config: &mut Config, layers: usize) -> Result<Vec<Layer>> {
        let inside = &w.within(config.within);
        if let Some(Distance::Buckets { values, buckets, .. }) = &mut config.distance {
            // The first layer has those of all, and GGUF does not say which of the two feed-forward layers T5 has.
            let table = inside.tensor("blk.0.attn_rel_b.weight")?;
            if table.shape() != [*buckets, config.heads] {
                return Err(Error::Format(format!("blk.0.attn_rel_b of {:?} is not supported", table.shape())));
            }
            *values = table.to_dtype(DType::F32).to_vec();
            if inside.contains("blk.0.ffn_gate.weight") {
                (config.gated, config.activation) = (true, Activation::Gelu);
            }
        }
        (0..layers).map(|i| Layer::load(inside, i, config, i)).collect()
    }

    fn read(w: &Reader, mut config: Config) -> Result<Model> {
        if w.contains("rope_freqs.weight") {
            // LLaMA 3.1 and later: divisors of the rotary frequencies.
            config.rope.factors = Some(w.tensor("rope_freqs.weight")?.to_vec());
        }
        let looped = config.looped.as_ref().map(|shape| Looped::load(w, &config, shape)).transpose()?;
        let layers = if looped.is_some() { 0 } else { config.layers };
        let untouched = config.clone();
        let layers = Model::stack(w, &mut config, layers)?;
        // Without a product to do with it, the table stays in the memory of the host: a step reads a row of it
        // per text, and in a model of 8B it would take 630 MiB of the GPU.
        let embd = match w.contains(HEAD) {
            true => w.tensor_on(TABLE, &Device::cpu())?,
            false => w.tensor(TABLE)?,
        };
        if config.moe.is_some() && config.gated && !(matches!(config.activation, Activation::Silu | Activation::Gelu | Activation::Oss)) {
            return Err(Error::Format("experts with a gate and other activation than SiLU, GELU and that of gpt-oss, are not supported".into()));
        }
        let head = if w.contains(HEAD) { Some(w.weight(HEAD)?) } else { None };
        let device = head.as_ref().map_or(embd.device(), Weight::device);
        let norm = match config.norm_last {
            // NeoBERT has it there and the rest outside.
            true if w.contains("enc.output_norm.weight") => Norm::load(w, "enc.output_norm", &config, device)?,
            true => Norm::load(&w.within(config.within), config.last_norm, &config, device)?,
            // Only for its device, which that of `joins` has too.
            false => Norm { scale: Tensor::ones(&[1], device), shift: None },
        };
        let first = First::load(w, &config)?;
        let inputs = if config.layer_inputs > 0 { Some(LayerInputs::load(w, &config)?) } else { None };
        let joins = config.hyper.as_ref().map(|h| Hyper::load(w, "output_hc", &config, h)).transpose()?;
        let engram = config.engram.as_ref().map(|e| Engram::load(w, e)).transpose()?;
        let after = After::load(w)?;
        after.name(&mut config.labels)?;
        // Tied embeddings when there is no separate output matrix.
        let (name, weight) = match head {
            Some(head) => (HEAD, head),
            None if embd.device() == norm.scale.device() => (TABLE, embd.clone().into()),
            None => (TABLE, w.weight_on(TABLE, norm.scale.device())?),
        };
        let output = Linear { name: name.into(), weight, bias: w.find("output.bias")? };
        let writer = config.writer.as_ref().map(|writer| -> Result<_> {
            let mut config = untouched.of_writer(writer, name == TABLE);
            let layers = Model::stack(w, &mut config, writer.layers)?;
            Ok(Box::new(Model {
                embd: embd.clone(),
                norm: Norm::load(&w.within(config.within), config.last_norm, &config, norm.scale.device())?,
                output: output.clone(),
                first: First::default(),
                inputs: None,
                joins: None,
                engram: None,
                after: After::default(),
                layers,
                looped: None,
                config,
                adapters: Vec::new(),
                pager: None,
                lender: None,
                copies: Vec::new(),
                writer: None,
            }))
        });
        let writer = writer.transpose()?;
        Ok(Model {
            embd,
            norm,
            output,
            first,
            inputs,
            joins,
            engram,
            after,
            layers,
            looped,
            config,
            adapters: Vec::new(),
            pager: None,
            lender: None,
            copies: Vec::new(),
            writer,
        })
    }

    /// Keeps in `room` bytes, with the rest of what the CPU has, the experts that are used the most, and has the others read
    /// from their file when they are used. The room is measured again in every pass. Says the bytes of the experts that it
    /// keeps, and those of all.
    pub(crate) fn keep_experts(&mut self, room: usize) -> Option<(usize, usize)> {
        fn of<'a>(all: impl IntoIterator<Item = &'a Linear>) -> Vec<&'a Tensor> {
            all.into_iter().filter_map(matrix).collect()
        }
        let parts: Vec<Vec<&Tensor>> = self.layers.iter().flat_map(Layer::apart).map(of).collect();
        let bytes = |all: &[&Tensor]| all.iter().filter(|t| t.is_mapped()).map(|t| t.dtype().bytes(t.len())).sum::<usize>();
        let whole = self.layers.iter().flat_map(Layer::linears).chain([&self.output]);
        let rest = bytes(&of(whole)).saturating_sub(parts.iter().map(|p| bytes(p)).sum());
        let kept = Arc::new(Residents::new(&parts, room.saturating_sub(rest))?);
        let mut first = 0;
        for l in &mut self.layers {
            let count = l.apart().len();
            if let (Feed::Moe(m), true) = (&mut l.feed, count > 0) {
                m.kept = Some((kept.clone(), first));
                m.rest = rest;
            }
            first += count;
        }
        Some(kept.room())
    }

    /// Reads in every step, from their file, the layers of the CPU that do not fit in `room` bytes with the rest. Says how
    /// many they are, and their bytes. Not with experts, of which a step uses a few: see [`Model::keep_experts`].
    pub(crate) fn page(&mut self, room: usize) -> Option<(usize, usize)> {
        let experts = self.layers.iter().any(|l| matches!(l.feed, Feed::Moe(_)));
        if experts || self.looped.is_some() {
            return None;
        }
        let blocks: Vec<Vec<&Tensor>> = self.layers.iter().map(|l| l.linears().into_iter().filter_map(matrix).collect()).collect();
        // Every step reads the whole matrix of the output.
        let output = matrix(&self.output).filter(|t| t.is_mapped()).map_or(0, |t| t.dtype().bytes(t.len()));
        self.pager = Pager::new(&blocks, room.saturating_sub(output)).map(Arc::new);
        self.pager.as_ref().map(|p| (p.blocks(), p.bytes()))
    }

    /// Has the GPU of other layers compute those of the CPU for inputs of [`LENT`] tokens or more, one after another: the
    /// weights stay where they are and are copied for that while. `room` says the bytes that a GPU has for it, `None`
    /// if its driver does not tell. Says whether there was any layer to lend and the room was enough, or `None` if
    /// there was nothing to do.
    ///
    /// Experts on the CPU go one by one, and only those that get so many tokens: the CPU computes the others meanwhile.
    /// So it does with the next tokens of the texts of a pool, if there are any in the same step.
    pub(crate) fn lend(&mut self, room: impl Fn(&Device, usize) -> Option<usize>) -> Option<bool> {
        let largest = self.layers.iter().map(Layer::lent_bytes).max().filter(|&most| most > 0)?;
        let on = |gpu: &Device| self.layers.iter().filter(|l| l.device() == gpu).count();
        let devices = self.layers.iter().map(Layer::device).chain([self.norm.scale.device()]);
        let gpus: Vec<&Device> = devices.filter(|d| **d != Device::cpu()).collect();
        let gpu = (*gpus.first()?).clone();
        // The one that computes, the one on its way and the one that ends.
        let fits = gpus.iter().all(|gpu| room(gpu, on(gpu)).is_none_or(|room| room >= 3 * largest));
        if fits {
            self.lend_to(gpu);
        }
        Some(fits)
    }

    fn lend_to(&mut self, gpu: Device) {
        self.lender = Some(gpu);
        for l in &mut self.layers {
            let apart = !l.apart().is_empty();
            if let Feed::Moe(m) = &mut l.feed {
                m.lend = apart;
            }
        }
    }

    /// Keeps on each GPU copies of the experts on the CPU of its layers that are used the most, in what `room` leaves after
    /// what [`Model::lend`] needs. They change between passes, and the CPU computes the experts that are missing at the same
    /// time as the GPU the others. Says the bytes that they may take, and those of all the experts of the CPU.
    pub(crate) fn copy_experts(&mut self, room: impl Fn(&Device, usize) -> Option<usize>) -> Option<(usize, usize)> {
        let apart = || self.layers.iter().filter(|l| !l.apart().is_empty());
        // The strength of an adapter can change, and a copy would stay as it was.
        if apart().flat_map(Layer::apart).flatten().any(|l| matches!(l.weight, Weight::Lora(_))) {
            return None;
        }
        let largest = self.layers.iter().map(Layer::lent_bytes).max()?;
        let mut gpus: Vec<Device> = Vec::new();
        for gpu in apart().map(Layer::device).filter(|d| **d != Device::cpu()) {
            if !gpus.contains(gpu) {
                gpus.push(gpu.clone());
            }
        }
        let (mut most, mut all) = (0, 0);
        for gpu in gpus {
            let count = self.layers.iter().filter(|l| *l.device() == gpu).count();
            // Without knowing what is free, none.
            let room = room(&gpu, count).map_or(0, |room| room.saturating_sub(3 * largest));
            let bytes = self.copy_to(&gpu, room, COPIED);
            most += room.min(bytes);
            all += bytes;
        }
        (most > 0).then_some((most, all))
    }

    /// [`Model::copy_experts`] on one GPU, with `most` bytes and `step` of them at a time. Says the bytes of the experts.
    fn copy_to(&mut self, gpu: &Device, most: usize, step: usize) -> usize {
        let of = |l: &&mut Layer| l.device() == gpu && !l.apart().is_empty();
        let mut layers: Vec<&mut Layer> = self.layers.iter_mut().filter(of).collect();
        let experts: Vec<Expert> = layers.iter().flat_map(|l| l.apart()).cloned().collect();
        let sizes: Vec<usize> = experts.iter().map(|e| e.iter().map(|l| l.weight.bytes()).sum()).collect();
        let all = sizes.iter().sum();
        if sizes.iter().min().is_none_or(|&least| least > most) {
            return all;
        }
        let state = Copying { copied: vec![None; sizes.len()], uses: Uses::new(sizes, most), most, step };
        let copies = Arc::new(Copies { device: gpu.clone(), experts, state: Mutex::new(state) });
        let mut first = 0;
        for l in &mut layers {
            if let Feed::Moe(m) = &mut l.feed {
                m.copies = Some((copies.clone(), first));
                first += m.experts.len();
            }
        }
        self.copies.push(copies);
        all
    }

    /// Gives back half of the memory of the copies of experts, if there are any, and they do not take it again.
    pub fn fewer_copies(&self) -> bool {
        self.copies.iter().filter(|c| c.halve()).count() > 0
    }

    /// Notes which adapters the weights came with, in the order they were added.
    pub(crate) fn attach(&mut self, adapters: &[Attached]) {
        self.adapters = adapters.to_vec();
        let known = |l: &&Linear| matches!(&l.weight, Weight::Lora(w) if w.parts().len() == self.touching(&l.name).len());
        let linears = self.layers.iter().flat_map(Layer::linears).chain([&self.output]);
        let beside: HashSet<String> = linears.filter(known).map(|l| l.name.clone()).collect();
        for a in &mut self.adapters {
            a.free &= a.scales.keys().all(|name| beside.contains(name));
        }
    }

    /// The strength of each adapter, and whether [`Model::with_strengths`] can change it.
    pub fn adapters(&self) -> impl Iterator<Item = (f32, bool)> {
        self.adapters.iter().map(|a| (a.strength, a.free))
    }

    /// The adapters that change a matrix.
    fn touching(&self, name: &str) -> Vec<usize> {
        (0..self.adapters.len()).filter(|&i| self.adapters[i].scales.contains_key(name)).collect()
    }

    /// The same model with other strengths for its adapters, one for each. The weights are shared, so it takes
    /// almost no memory. It has no adapters to change: start always from the model that was loaded.
    ///
    /// An error for an adapter that cannot change because part of it was added to the weights: those that replace
    /// tensors, or change what is not a matrix, a matrix that was read as several, or a model whose layers repeat.
    pub fn with_strengths(&self, strengths: &[f32]) -> Result<Model> {
        if strengths.len() != self.adapters.len() || strengths.iter().any(|s| !s.is_finite()) {
            return Err(Error::Format(format!("the model needs {} strengths of adapters", self.adapters.len())));
        }
        if let Some(i) = (0..strengths.len()).find(|&i| !self.adapters[i].free && strengths[i] != self.adapters[i].strength) {
            return Err(Error::Format(format!("the strength of adapter {i} cannot change: it is a part of the weights, or unloaded")));
        }
        self.changed(Vec::new(), |l, _| {
            self.beside(l, |i, pair| match strengths[i] {
                0.0 => Ok(None),
                strength => Ok(Some(pair.times(strength))),
            })
        })
    }

    /// The same for texts that go together: which rows are of each one in a step, which of them have logits, and its
    /// strengths, in order. Each row gets what [`Model::with_strengths`] of its text gives.
    ///
    /// Only if [`Model::mixes`], and for strengths that it takes.
    pub fn with_strengths_of(&self, texts: &[(usize, usize, Vec<f32>)]) -> Result<Model> {
        let cpu = Device::cpu();
        // For each adapter, those of all the rows and those of the ones with logits. A number if they are the same.
        let rows = |i: usize, late: bool| -> std::result::Result<Tensor, f32> {
            let first = texts[0].2[i];
            if texts.iter().all(|t| t.2[i] == first) {
                return Err(first);
            }
            let each = texts.iter().flat_map(|t| std::iter::repeat_n(t.2[i], if late { t.1 } else { t.0 }));
            let each: Vec<f32> = each.collect();
            let len = each.len();
            Ok(Tensor::from_vec(each, &[len], &cpu))
        };
        let all: Vec<_> = (0..self.adapters.len()).map(|i| [rows(i, false), rows(i, true)]).collect();
        self.changed(Vec::new(), |l, late| {
            self.beside(l, |i, pair| match &all[i][usize::from(late)] {
                Err(0.0) => Ok(None),
                Err(strength) => Ok(Some(pair.times(*strength))),
                Ok(rows) => pair.by_rows(rows).map(Some),
            })
        })
    }

    /// Whether every product takes the rows of a step in their order: not those of experts, nor linear attention or Mamba,
    /// nor those that [`Model::lend`] shares between two devices.
    pub fn mixes(&self) -> bool {
        self.looped.is_none() && self.lender.is_none() && self.layers.iter().all(|l| matches!((&l.mixer, &l.feed), (Mixer::Attention(_), Feed::Dense { .. })))
    }

    /// The same model with one more adapter, the last one, at strength 0: see [`Model::with_strengths`]. Its names are
    /// those of GGUF.
    pub fn with_adapter(&self, adapter: &Adapter) -> Result<Model> {
        let bad = Error::Format;
        if let Some(name) = adapter.whole.keys().next() {
            return Err(bad(format!("the adapter replaces {name}, which is only possible when the model is loaded")));
        }
        if adapter.pairs.contains_key(TABLE) {
            return Err(bad("an adapter of the table of embeddings is only possible when the model is loaded".into()));
        }
        let mut missing: HashSet<&String> = adapter.pairs.keys().collect();
        let scales = adapter.pairs.iter().map(|(name, pair)| (name.clone(), pair.scale())).collect();
        let adapters = [&self.adapters[..], &[Attached { strength: 0.0, scales, free: true }]].concat();
        let model = self.changed(adapters, |l, _| {
            let Some(pair) = adapter.pairs.get(&l.name) else { return Ok(()) };
            let parts = if let Weight::Lora(w) = &l.weight { w.parts().len() } else { 0 };
            if parts != self.touching(&l.name).len() {
                return Err(bad(format!("{} has another adapter inside", l.name)));
            }
            missing.remove(&l.name);
            l.weight = l.weight.with_lora(&pair.times(0.0)).map_err(|e| bad(format!("{}: {e}", l.name)))?;
            Ok(())
        })?;
        match missing.iter().min() {
            Some(name) => Err(bad(format!("the model has no matrix {name}, which the adapter changes"))),
            None => Ok(model),
        }
    }

    /// The same model without what `adapter` has beside the weights. Its place stays, for the others to keep theirs.
    pub fn without_adapter(&self, adapter: usize) -> Result<Model> {
        let mut adapters = self.adapters.clone();
        adapters[adapter] = Attached::default();
        self.changed(adapters, |l, _| {
            self.beside(l, |i, pair| Ok((i != adapter).then(|| pair.times(self.adapters[i].strength))))
        })
    }

    /// Changes the adapters that are beside a matrix by what `part` gives for each, from its own scale. If some were added
    /// to it, it stays as it is.
    fn beside(&self, l: &mut Linear, part: impl Fn(usize, LowRank) -> Result<Option<LowRank>>) -> Result<()> {
        let touching = self.touching(&l.name);
        let Weight::Lora(w) = &l.weight else { return Ok(()) };
        if w.parts().len() != touching.len() {
            return Ok(());
        }
        let mut weight = w.base().clone();
        for (i, old) in touching.into_iter().zip(w.parts()) {
            if let Some(new) = part(i, LowRank::new(old.a(), old.b(), self.adapters[i].scales[&l.name])?)? {
                weight = weight.with_lora(&new)?;
            }
        }
        l.weight = weight;
        Ok(())
    }

    /// The same model with other matrices. `change` also gets whether only the rows with logits get to one.
    fn changed(&self, adapters: Vec<Attached>, mut change: impl FnMut(&mut Linear, bool) -> Result<()>) -> Result<Model> {
        if self.looped.is_some() {
            return Err(Error::Format("a model whose layers repeat does not change its adapters".into()));
        }
        if self.writer.is_some() {
            return Err(Error::Format("the adapters of a model that reads a text whole and then writes do not change".into()));
        }
        let (mut layers, mut output) = (self.layers.clone(), self.output.clone());
        let own = self.config.caching();
        for (i, layer) in layers.iter_mut().enumerate() {
            // As in `Config::step_for`: after the queries, the keys and the values. Those that read the cache of others get
            // no more rows.
            let first = |l: &Linear| ["attn_q.", "attn_k.", "attn_v."].iter().any(|name| l.name.contains(name));
            layer.linears_mut().into_iter().try_for_each(|l| {
                let late = i >= own || i + 1 == own && !first(l);
                change(l, late)
            })?;
        }
        change(&mut output, true)?;
        Ok(Model {
            config: self.config.clone(),
            embd: self.embd.clone(),
            norm: self.norm.clone(),
            output,
            first: self.first.clone(),
            inputs: self.inputs.clone(),
            joins: self.joins.clone(),
            engram: self.engram.clone(),
            after: self.after.clone(),
            layers,
            looped: None,
            adapters,
            pager: self.pager.clone(),
            lender: self.lender.clone(),
            copies: self.copies.clone(),
            writer: None,
        })
    }

    /// Number of tokens the model knows.
    pub fn vocabulary(&self) -> usize {
        self.embd.shape()[0]
    }

    /// Brings back a session that was on the host.
    pub fn take_in(&self, session: &Session) -> Session {
        session.to_devices(|i| self.layers.get(i).map_or(self.norm.scale.device(), Layer::device))
    }

    /// Whether the keys of a session can go to other positions: [`Model::pick`].
    pub fn can_pick(&self) -> bool {
        // With a dynamic scale the angles change with the length, and after a norm they are not a turn any more.
        let normed = |l: &Layer| matches!(&l.mixer, Mixer::Attention(a) if a.k_norm.is_some());
        self.looped.is_none()
            && self.writer.is_none()
            && self.config.dynamic.is_none()
            && self.layers.iter().all(|l| matches!(l.mixer, Mixer::Attention(_)) && l.beside.is_none())
            && !(self.config.rotate_first && self.layers.iter().any(normed))
    }

    /// A session with only the `pieces` of `session`, one after another. What they read before is still in them, so it is
    /// not the state of the text that is left. The model has to [`Model::can_pick`].
    pub fn pick(&self, session: &Session, pieces: &[Piece]) -> Session {
        let c = &self.config;
        let one = |(cache, layer): (&KvCache, &Layer)| {
            if cache.is_empty() {
                return cache.clone();
            }
            // Those that do not rotate are the same anywhere.
            let rotates = matches!(&layer.mixer, Mixer::Attention(a) if a.rotates);
            let rope = c.local_rope.as_ref().filter(|_| layer.window.is_some()).unwrap_or(&c.rope);
            // YaRN makes them longer too, and they already are.
            let long = rope.yarn.map_or(1.0, |y| y.magnitude);
            let part = |&Piece { from, to, len }: &Piece| {
                let part = cache.narrow(from, len);
                let Some((key, value)) = part.get().filter(|_| rotates && from != to) else { return part };
                let (cos, sin) = tables_of(rope, &[[from.abs_diff(to); 3]], c.axes, key.device());
                let back = if from > to { -1.0 } else { 1.0 };
                let turn = |t: &Tensor, by: f32| (t * by).expand(&[len, t.shape()[1]]);
                let exact = key.to_dtype(DType::F32);
                let turned = rope.rotate(&exact, &turn(&cos, 1.0 / long), &turn(&sin, back / long));
                KvCache::of(turned.to_dtype(key.dtype()), value)
            };
            let parts: Vec<KvCache> = pieces.iter().map(part).collect();
            KvCache::cat(&parts.iter().collect::<Vec<_>>())
        };
        Session::of(session.caches.iter().zip(&self.layers).map(one).collect())
    }

    /// An empty sequence. `cache` is the type keys and values are stored in.
    pub fn session(&self, cache: Option<DType>) -> Session {
        match &self.writer {
            Some(writer) => Session { written: Some(Box::new(Written::new(writer.session(cache)))), ..Session::of(Vec::new()) },
            None => self.session_here(cache),
        }
    }

    /// The state of these layers, without those that write if they are others.
    fn session_here(&self, cache: Option<DType>) -> Session {
        let c = cache.map_or_else(KvCache::new, KvCache::with_dtype);
        if let Some(shape) = &self.config.looped {
            let [attentions, products] = shape.caches();
            let deltas = vec![DeltaState::default(); products];
            return Session { deltas, ..Session::of(vec![c; attentions]) };
        }
        Session {
            caches: vec![c; self.config.caching()],
            places: HashMap::new(),
            deltas: self
                .config
                .delta
                .iter()
                .flat_map(|(_, on)| on.iter().map(|_| DeltaState::default()))
                .collect(),
            mambas: match &self.config.recurrent {
                Some(r) => vec![MambaState::default(); r.layers.len()],
                None => Vec::new(),
            },
            points: Vec::new(),
            pos: 0,
            written: None,
            crossed: Vec::new(),
        }
    }

    /// Runs `tokens` after the ones already in `s` and returns the logits of the last one.
    ///
    /// Long inputs go through the layers in parts of [`BATCH`] tokens, as in llama.cpp: the scores
    /// of attention take memory in proportion to the tokens of a part times all the ones before.
    pub fn forward(&self, tokens: &[u32], s: &mut Session) -> Tensor {
        if self.writer.is_some() {
            let logits = self.forward_batch(None, &mut [Part { tokens, session: s, logits: 1 }]);
            return logits.expect("no tokens to run").reshape(&[self.vocabulary()]);
        }
        let parts = tokens.chunks(BATCH).enumerate();
        let (count, end) = (tokens.len().div_ceil(BATCH), s.len() + tokens.len());
        let last = parts.map(|(i, part)| self.last(self.embed(part), part, None, s, end, i + 1 == count)).last();
        let last = last.flatten().expect("no tokens to run");
        self.head(&last).reshape(&[self.vocabulary()])
    }

    /// Runs the tokens of several sequences at once, each after the ones already in its cache, and
    /// returns the logits `[wanted, vocabulary]` after the token of each one of `next` and then after
    /// the last tokens of every part, as many as it wants, or `None` if none does.
    ///
    /// All the tokens go through the layers together: it is for the caller to keep them to about
    /// [`BATCH`].
    pub fn forward_batch(&self, next: Option<Next>, parts: &mut [Part]) -> Option<Tensor> {
        if let Some(writer) = &self.writer {
            assert!(next.is_none(), "a pool has no state for this model");
            return self.answer(writer, parts);
        }
        let mut end = next.as_ref().map_or(0, |n| n.ids.len());
        let mut last: Vec<u32> = (0..end as u32).collect();
        let mut tokens = next.as_ref().map_or(Vec::new(), |n| n.tokens.to_vec());
        assert_eq!(tokens.len(), end, "a token for each sequence");
        parts.iter().for_each(|p| tokens.extend_from_slice(p.tokens));
        for part in parts.iter() {
            end += part.tokens.len();
            last.extend((end - part.logits) as u32..end as u32);
        }
        let mut own: Vec<_> = parts.iter_mut().map(|p| (p.tokens.len(), &mut *p.session)).collect();
        let x = self.layers((self.embed(&tokens), &tokens), next.map(|n| (n.pool, n.ids)), &mut own, 0, None, &last);
        x.map(|x| self.head(&x))
    }

    /// Runs `tokens` on their own and returns the logits after `count` of them from `first` on,
    /// `[count, vocabulary]`.
    pub fn logits(&self, tokens: &[u32], first: usize, count: usize) -> Tensor {
        self.logits_with(tokens, first, count, None)
    }

    /// The same with keys and values stored as `cache`.
    pub(crate) fn logits_with(&self, tokens: &[u32], first: usize, count: usize, cache: Option<DType>) -> Tensor {
        if let Err(why) = self.continues() {
            panic!("{why}");
        }
        if self.looped.is_some() || cache.is_some() || self.config.sharing > 0 || self.inputs.is_some() || self.config.hyper.is_some() {
            let wanted = Vec::from_iter(first as u32..(first + count) as u32);
            let own = &mut [(tokens.len(), &mut self.session(cache))];
            let x = self.layers((self.embed(tokens), tokens), None, own, 0, None, &wanted);
            return self.head(&x.expect("wanted rows"));
        }
        let layers = self.layers.iter();
        let x = layers.fold(self.embed(tokens), |x, layer| self.through(layer, &x));
        self.head(&x.narrow(0, first, count))
    }

    /// [`Model::advance`] of states at any positions, one `[time, row, column]` for each. The model
    /// needs [`Config::axes`] if those of a position differ.
    pub fn advance_at(&self, x: &Tensor, positions: &[[usize; 3]], s: &mut Session) -> Tensor {
        assert_eq!(x.shape()[0], positions.len(), "a position for each state");
        let parts = positions.chunks(BATCH).enumerate();
        let end = positions.len().div_ceil(BATCH);
        let run = |(i, at): (usize, &[_])| self.last(x.narrow(0, i * BATCH, at.len()), &[], Some(at), s, 0, i + 1 == end);
        self.normalized(&parts.map(run).last().flatten().expect("no states to run"))
    }

    /// [`Model::forward`] of states `[positions, embd]` in place of tokens, for networks that add
    /// something else to the embeddings, such as those of speech. Returns the last state after the
    /// final normalization, `[1, embd]`: [`Model::output`] gives its logits.
    ///
    /// Panics if the layers also need the tokens: see [`Config::layer_inputs`].
    pub fn advance(&self, x: &Tensor, s: &mut Session) -> Tensor {
        let len = x.shape()[0];
        let part = |at: usize| x.narrow(0, at, BATCH.min(len - at));
        let end = s.len() + len;
        let last = (0..len).step_by(BATCH).map(|at| self.last(part(at), &[], None, s, end, at + BATCH >= len)).last();
        self.normalized(&last.flatten().expect("no states to run"))
    }

    fn normalized(&self, x: &Tensor) -> Tensor {
        if let Some(joins) = &self.joins {
            return joins.mix(&x.to_device(joins.device()), self.config.eps).0.to_device(self.norm.scale.device());
        }
        if !self.config.norm_last {
            return x.to_device(self.norm.scale.device());
        }
        self.config.norm(&x.to_device(self.norm.scale.device()), &self.norm)
    }

    /// The logits of some states after the last layer.
    fn head(&self, x: &Tensor) -> Tensor {
        if let Err(why) = self.writes().and_then(|()| self.in_order()) {
            panic!("{why}");
        }
        self.output(&self.normalized(x))
    }

    /// The logits `[positions, vocabulary]` of what [`Model::advance`] returns.
    pub fn output(&self, x: &Tensor) -> Tensor {
        let logits = self.output.forward(x);
        let logits = match self.config.logit_scale {
            Some(scale) => &logits * scale,
            None => logits,
        };
        match self.config.logit_cap {
            Some(cap) => &(&logits * (1.0 / cap)).tanh() * cap,
            None => logits,
        }
    }

    /// The state before the first layer, in F32 whatever the table is stored in.
    pub fn embed(&self, tokens: &[u32]) -> Tensor {
        // To the device as they are stored: in F32 those of 512 tokens of a model of 8B take 2 ms.
        let x = self.embd.select_stored(tokens);
        let x = if self.output.name == TABLE { x } else { x.to_device(self.layers.first().map_or(self.norm.scale.device(), Layer::device)) };
        let x = x.to_dtype(DType::F32);
        match self.config.embd_scale {
            Some(scale) => &x * scale,
            None => x,
        }
    }

    /// The state after `layer` of a text of its own.
    pub(crate) fn through(&self, layer: &Layer, x: &Tensor) -> Tensor {
        let x = x.to_device(layer.device());
        let rows = x.shape()[0];
        let places = self.config.places(&Vec::from_iter(0..rows), x.device());
        let (cache, delta, mamba) = (
            &mut KvCache::new(),
            &mut DeltaState::default(),
            &mut MambaState::default(),
        );
        self.config.step(
            layer,
            &x,
            &places,
            &mut Shares::one(rows, cache, Some(delta), Some(mamba)),
        )
    }

    /// Attention over a text of its own.
    pub(crate) fn attend(&self, layer: &Attention, window: Option<usize>, h: &Tensor) -> Tensor {
        let rows = h.shape()[0];
        let places = self.config.places(&Vec::from_iter(0..rows), h.device());
        let mut cache = KvCache::new();
        let seen = self
            .config
            .heads(layer, window, h, &places, &mut Shares::one(rows, &mut cache, None, None));
        layer.out.forward(&seen)
    }

    /// The last of the states `x` of a sequence after every layer, at the next positions or at others; `None` if it is
    /// not `wanted`. The sequence will have `end` positions once it has read all that it was given.
    fn last(&self, x: Tensor, tokens: &[u32], at: Option<&[[usize; 3]]>, s: &mut Session, end: usize, wanted: bool) -> Option<Tensor> {
        let t = x.shape()[0];
        let rows = [t as u32 - 1];
        self.layers((x, tokens), None, &mut [(t, s)], end, at, if wanted { &rows } else { &[] })
    }

    /// The rows `wanted` of the states `x` after every layer, or `None` without any. The first rows of `x` are the next
    /// position of each of these sequences of a pool, and then come as many as it says of each sequence of `own`.
    /// These are going to have at least `end` positions. `at` gives other positions. `tokens` are those of `x`, which only the
    /// models with [`Config::layer_inputs`] need.
    fn layers(
        &self,
        (mut x, tokens): (Tensor, &[u32]),
        next: Option<(&mut KvPool, &[usize])>,
        own: &mut [(usize, &mut Session)],
        end: usize,
        at: Option<&[[usize; 3]]>,
        wanted: &[u32],
    ) -> Option<Tensor> {
        if let Some(looped) = &self.looped {
            assert!(next.is_none(), "a pool has no state for linear attention");
            assert!(at.is_none(), "{} has no positions", self.config.arch);
            let x = looped.run(&self.config, x, own, wanted);
            own.iter_mut().for_each(|(rows, s)| s.pos += *rows);
            return x;
        }
        self.copies.iter().for_each(|c| c.change());
        let inputs = self.inputs.as_ref().map(|inputs| inputs.of(tokens, &x));
        // Of each sequence, whose last tokens are in its state.
        let found = self.engram.as_ref().zip(self.config.engram.as_ref()).map(|(table, shape)| {
            assert_eq!(tokens.len(), x.shape()[0], "a layer of this model needs the tokens, and not only their embeddings");
            assert!(next.is_none(), "a pool has no state for these layers");
            let mut at = 0;
            let each = own.iter_mut().map(|(rows, s)| {
                at += *rows;
                table.of(shape, &tokens[at - *rows..at], &mut s.deltas[shape.layer])
            });
            (shape.layer, joined(each.collect(), 0))
        });
        if let Some(h) = &self.config.hyper {
            x = Tensor::cat(&vec![&x; h.count], 1);
        }
        let mut positions = Vec::new();
        let mut pool = next.map(|(pool, ids)| {
            let step = pool.step(ids);
            positions.extend(step.positions());
            (pool, step)
        });
        let mut lengths: Vec<_> = positions.iter().map(|p| (1, p + 1)).collect();
        for (rows, s) in own.iter() {
            assert!(*rows > 0, "a sequence without tokens");
            positions.extend(s.len()..s.len() + rows);
            lengths.push((*rows, end.max(s.len() + rows)));
        }
        let positions = match at {
            Some(at) => at.to_vec(),
            None => positions.into_iter().map(|p| [p; 3]).collect(),
        };
        // The tables of a text are kept by where it starts, which after an image is not the number of
        // tokens before.
        let first = positions[0][0];
        let text = positions.iter().zip(first..).all(|(p, i)| *p == [i; 3]);
        let stretched = self.config.dynamic.is_some() && lengths.iter().any(|l| l.1 > self.config.context);
        let mut places = None;
        // The rows of a pool, whose texts write a token each, which is not worth a copy of the weights.
        let writing = pool.as_ref().map_or(0, |(_, step)| step.positions().count());
        let lender = self.lender.as_ref().filter(|_| x.shape()[0] - writing >= LENT);
        // Those rows, while the CPU computes them and the GPU those of `own`, and their places.
        let mut aside: Option<(Tensor, Places)> = None;
        let (theirs, ours): (Vec<u32>, Vec<u32>) = wanted.iter().partition(|&&row| row < writing as u32);
        let ours: Vec<u32> = ours.into_iter().map(|row| row - writing as u32).collect();
        // The new keys and values of the last layer that was lent, and its states. They come back once the next one is at
        // work, so that the GPU does not wait.
        let mut owed: Option<(usize, Vec<Guest>)> = None;
        let settle = |owed: Option<(usize, Vec<Guest>)>, own: &mut [(usize, &mut Session)]| {
            let Some((i, new)) = owed else { return };
            for ((_, s), (cache, delta, mamba)) in own.iter_mut().zip(new) {
                let host = Device::cpu();
                if let Some((k, v)) = cache.to_device(&host).get() {
                    s.caches[i].append(&k, &v);
                }
                s.deltas.get_mut(i).into_iter().for_each(|d| *d = delta.to_device(&host));
                s.mambas.get_mut(i).into_iter().for_each(|m| *m = mamba.to_device(&host));
            }
        };
        let (caching, mut state) = (self.config.caching(), None);
        for (i, layer) in self.layers[..caching].iter().enumerate() {
            let lender = lender.filter(|_| *layer.device() == Device::cpu());
            let lent = lender.map(|gpu| layer.lent(gpu));
            let (host, layer) = (layer, lent.as_ref().unwrap_or(layer));
            let device = layer.device();
            if let (Some(_), None, 1..) = (lender, &aside, writing) {
                let cpu = host.device();
                let at = self.config.places_in(&positions[..writing], &lengths[..writing], cpu);
                aside = Some((x.narrow(0, 0, writing).to_device(cpu), at));
                x = x.narrow(0, writing, x.shape()[0] - writing);
                places = None;
            } else if let (None, Some((some, _))) = (lender, aside.take_if(|_| lender.is_none())) {
                x = Tensor::cat(&[&some.to_device(device), &x.to_device(device)], 0);
                places = None;
            }
            if let Some(pager) = &self.pager {
                pager.enter(i);
            }
            if places.is_none() || x.device() != device {
                x = x.to_device(device);
                let from = if aside.is_some() { writing } else { 0 };
                let make = || Arc::new(self.config.places_in(&positions[from..], &lengths[from..], device));
                places = Some(match (&pool, &mut *own) {
                    // Those of a text that is stretched are of no use to others.
                    (None, [(t, s)]) if text && first + *t <= KEPT && !stretched => {
                        s.places.entry([first, *t, i]).or_insert_with(make).clone()
                    }
                    _ => make(),
                });
            }
            let mut pool = pool.as_mut().map(|(pool, step)| (&mut **pool, step, i));
            let mut guests: Vec<Guest> = match lender {
                Some(gpu) => own.iter().map(|(_, s)| s.guest(i, gpu)).collect(),
                None => Vec::new(),
            };
            let mut guest = guests.iter_mut();
            let own_shares = own.iter_mut().map(|(rows, s)| match guest.next() {
                Some((cache, delta, mamba)) => Own { rows: *rows, cache, delta: Some(delta), mamba: Some(mamba), crossed: None },
                None => Own {
                    rows: *rows,
                    cache: &mut s.caches[i],
                    delta: s.deltas.get_mut(i),
                    mamba: s.mambas.get_mut(i),
                    crossed: s.crossed.get(i),
                },
            });
            let from = if aside.is_some() { writing } else { 0 };
            let input = |from: usize, rows: usize, device: &Device| match &found {
                Some((layer, found)) if *layer == i => Some(found.narrow(0, from, rows).to_device(device)),
                _ => inputs.as_ref().map(|all| LayerInputs::one(all, i, from, rows).to_device(device)),
            };
            let mut shares = Shares {
                pool: pool.take_if(|_| aside.is_none()),
                own: own_shares.collect(),
                inputs: input(from, x.shape()[0], device),
                device: None,
            };
            let places = places.as_ref().expect("just made");
            let last = i + 1 == caching;
            let y = match last {
                true => self.config.step_for(layer, &x, places, &mut shares, if aside.is_some() { &ours } else { wanted }),
                false => Some(self.config.step(layer, &x, places, &mut shares)),
            };
            drop(shares);
            if let Some((rows, at)) = &mut aside {
                // At the same time: what the GPU has to do must be on its way.
                device.flush().unwrap_or_else(|e| panic!("{e}"));
                let mut shares = Shares { pool, own: Vec::new(), inputs: input(0, writing, host.device()), device: None };
                let all = Vec::from_iter(0..writing as u32);
                let after = self.config.step_for(host, rows, at, &mut shares, if last { &theirs } else { &all });
                match after {
                    Some(after) => *rows = after,
                    None => aside = None,
                }
            }
            let new = own.iter().zip(guests).map(|((rows, _), (c, delta, mamba))| match c.is_empty() {
                true => (c, delta, mamba),
                false => (c.narrow(c.len() - rows, *rows), delta, mamba),
            });
            let new = new.collect();
            settle(owed.replace((i, new)).filter(|(_, new)| !new.is_empty()), own);
            if last {
                settle(owed.filter(|(_, new)| !new.is_empty()), own);
                for (rows, s) in own.iter_mut() {
                    s.pos += *rows;
                }
                state = match (aside, y) {
                    (Some((some, _)), Some(y)) => Some(Tensor::cat(&[&some.to_device(y.device()), &y], 0)),
                    (some, y) => some.map(|(some, _)| some).or(y),
                };
                break;
            }
            x = y.expect("all the rows");
        }
        if caching == self.layers.len() {
            return state;
        }
        // The others read what these have left, and only the rows that somebody reads go through them.
        let mut x = state?;
        assert!(theirs.len() == writing, "all the rows of a pool or none");
        let mut runs: Vec<Run> = Vec::new();
        let mut starts = own.iter().scan(0, |at, (rows, _)| Some((std::mem::replace(at, *at + rows), *rows))).enumerate().peekable();
        for &row in &ours {
            let row = row as usize;
            while starts.next_if(|(_, (at, rows))| row >= at + rows).is_some() {}
            let &(sequence, (at, rows)) = starts.peek().expect("a row of a sequence");
            let end = own[sequence].1.len() - (rows - 1 - (row - at));
            match runs.last_mut().filter(|r| r.sequence == sequence && r.end + 1 == end) {
                Some(run) => (run.end, run.rows) = (end, run.rows + 1),
                None => runs.push(Run { sequence, end, rows: 1 }),
            }
        }
        let positions: Vec<[usize; 3]> = wanted.iter().map(|&row| positions[row as usize]).collect();
        let lengths: Vec<_> = lengths[..writing].iter().copied().chain(runs.iter().map(|r| (r.rows, end.max(r.end)))).collect();
        let inputs = inputs.map(|all| all.index_select(1, wanted));
        let mut places = None;
        for (i, layer) in self.layers.iter().enumerate().skip(caching) {
            if let Some(pager) = &self.pager {
                pager.enter(i);
            }
            let device = layer.device();
            if places.is_none() || x.device() != device {
                x = x.to_device(device);
                places = Some(self.config.places_in(&positions, &lengths, device));
            }
            let source = self.config.source(i).expect("checked when it was read");
            let mut caches: Vec<KvCache> = runs.iter().map(|run| {
                let cache = &own[run.sequence].1.caches[source];
                if run.end == cache.len() { cache.clone() } else { cache.narrow(0, run.end) }
            }).collect();
            let each = caches.iter_mut().zip(&runs).map(|(cache, run)| Own { rows: run.rows, cache, delta: None, mamba: None, crossed: None });
            let mut shares = Shares {
                own: each.collect(),
                pool: pool.as_mut().map(|(pool, step)| (&mut **pool, step, source)),
                inputs: inputs.as_ref().map(|all| LayerInputs::one(all, i, 0, wanted.len()).to_device(device)),
                device: Some(self.layers[source].device()),
            };
            x = self.config.step(layer, &x, places.as_ref().expect("just made"), &mut shares);
        }
        Some(x)
    }
}

#[cfg(test)]
mod tests {
    use super::Piece;
    use crate::Source;

    fn pieces(all: [(usize, usize, usize); 3]) -> Vec<Piece> {
        all.map(|(from, to, len)| Piece { from, to, len }).to_vec()
    }

    /// The experts of a file, which has those of a layer in one tensor, stay in its type and in the file.
    #[test]
    fn experts_keep_their_type() {
        use super::{MoeConfig, MoeLayer, Reader};
        use forja::{DType, Device, Rng, Tensor};
        let (cpu, mut rng) = (Device::cpu(), Rng::new(3));
        let (up, down) = ([5, 32, 64], [5, 64, 32]);
        let names = [("gate_exps", up), ("up_exps", up), ("down_exps", down)];
        let all = names.map(|(n, shape)| {
            let t = Tensor::randn(&shape, &mut rng, &cpu).to_dtype(DType::Q8_0);
            (format!("blk.0.ffn_{n}.weight"), t)
        });
        // Those that keep two matrices in one, too.
        let both = [("blk.1.ffn_gate_up_exps.weight", [5, 64, 64]), ("blk.1.ffn_down_exps.weight", down)];
        let both = both.map(|(n, shape)| (n.to_string(), Tensor::randn(&shape, &mut rng, &cpu).to_dtype(DType::Q8_0)));
        let gates = [0, 1].map(|i| (format!("blk.{i}.ffn_gate_inp.weight"), Tensor::randn(&[5, 64], &mut rng, &cpu)));
        let file = std::env::temp_dir().join(format!("inferllm-experts-{}.gguf", std::process::id()));
        let tensors = all.iter().chain(&both).chain(&gates).cloned().collect();
        forja::io::gguf::save(&file, &Default::default(), &tensors).unwrap();
        let weights = forja::io::Weights::open(&file).unwrap();
        let load = |i| MoeLayer::load(&Reader::new(&weights), i, MoeConfig::new(5, 2, true), true, None).unwrap();
        // A model without gates takes two of its three.
        let ungated = MoeLayer::load(&Reader::new(&weights), 0, MoeConfig::new(5, 2, true), false, None).unwrap();
        assert!(ungated.experts.iter().all(|e| e.len() == 2 && e[0].name.contains("ffn_up")));
        let halves = [0, 32].map(|at| (String::new(), both[0].1.to_dtype(DType::F32).narrow(1, at, 32)));
        for (i, want) in [&all, &[halves[0].clone(), halves[1].clone(), both[1].clone()]].into_iter().enumerate() {
            for (e, expert) in load(i).experts.iter().enumerate() {
                for (l, (_, want)) in expert.iter().zip(want) {
                    let forja::io::Weight::Tensor(t) = &l.weight else { panic!("a tensor") };
                    assert_eq!((t.dtype(), t.is_mapped()), (DType::Q8_0, weights.is_mapped()), "{}", l.name);
                    assert_eq!(t.to_vec(), want.index_axis(0, e as isize).to_vec(), "{}", l.name);
                }
            }
        }
        std::fs::remove_file(&file).unwrap();
    }

    /// Layers that are on the CPU and computed on the device of the tests give what they give on the CPU, and leave their
    /// keys, values and states there, whatever comes before and after and with several texts at once.
    #[test]
    fn lent_layers_compute_the_same() {
        use super::{Device, KvPool, LENT, Next, Part, Session};
        let id = std::env::var("FORJA_TEST_DEVICE").unwrap_or_else(|_| "cpu".into());
        let device = Device::open(&id).unwrap();
        // Of sums of up to 256 products in F32, a few of them one after another.
        let sums = if device == Device::cpu() { 0.0f32 } else { 2e-5 };
        let names = [
            "llama", "qwen2", "qwen3", "gemma2", "gemma3", "mistral3", "qwen2moe", "qwen3moe", "mixtral", "qwen35", "mamba", "mamba2",
            "rwkv7", "granitehybrid", "granitehybrid-experts", "falcon-h1", "jamba", "olmo", "olmo2", "phi3", "gptneox",
            "deepseek2", "deepseek3",
            "glm4moe", "dots1", "olmoe", "granitemoe", "granitemoe-shared", "ernie4_5-moe", "cohere2moe", "cohere2moe-sigmoid",
            "gpt-oss",
        ];
        // All the layers on the CPU, and the first or the last one on the device.
        for (name, there) in names.iter().flat_map(|name| [None, Some(0), Some(usize::MAX)].map(|there| (name, there))) {
            if there.is_some() && device == Device::cpu() {
                continue;
            }
            let dir = format!("{}/../../tests/data/small-{name}", env!("CARGO_MANIFEST_DIR"));
            let file = std::path::Path::new(&dir).join("model.gguf");
            let setup = forja::Setup::from_args(&mut vec!["--device=cpu".to_string()]).unwrap();
            let mut source = Source::open(if file.is_file() { file } else { dir.into() }, &setup).unwrap();
            // Those of its directory are turned, and only as they are in a file can they be read again and again.
            let gguf = (*name == "gpt-oss").then(|| std::env::temp_dir().join(format!("inferllm-lent-{}.gguf", std::process::id())));
            if let Some(gguf) = &gguf {
                source.save(gguf).unwrap();
                source = Source::open(gguf, &setup).unwrap();
            }
            let (mut model, mut lending) = (source.load().unwrap(), source.load().unwrap());
            assert!(model.lender.is_none());
            if let Some(i) = there.map(|i| i.min(model.layers.len() - 1)) {
                [&mut model, &mut lending].into_iter().for_each(|m| m.layers[i] = m.layers[i].lent(&device));
            }
            lending.lend_to(device.clone());
            // With almost no room for its experts, which are read from the file again and again.
            let few = lending.layers.iter().flat_map(|l| l.apart()).map(|e| e[0].weight.bytes()).max();
            let kept = few.is_some_and(|most| lending.keep_experts(6 * most).is_some());
            assert_eq!(kept, source.weights.is_mapped() && model.config.moe.is_some(), "{name}");
            // Experts on two sides are added in another order.
            let sums = if model.config.moe.is_some() { 2e-5 } else { sums };
            let text: Vec<u32> = (0..210).map(|t| ((t * t * 7 + t) % model.vocabulary()) as u32).collect();
            for cache in [None, Some(forja::DType::F16)] {
                let run = |model: &super::Model| {
                    let mut sessions = [model.session(cache), model.session(cache)];
                    let mut out = Vec::new();
                    for (one, two) in [(3, 2), (LENT, 1), (1, 1), (100, 20), (60, 3), (2, 0)] {
                        let at = sessions.each_ref().map(|s| s.len());
                        let [a, b] = &mut sessions;
                        let mut parts = vec![Part { tokens: &text[at[0]..at[0] + one], session: a, logits: 1 }];
                        if two > 0 {
                            parts.push(Part { tokens: &text[at[1] + 9..at[1] + 9 + two], session: b, logits: two.min(2) });
                        }
                        out.push(forja::no_grad(|| model.forward_batch(None, &mut parts)).unwrap().to_vec());
                    }
                    let (mut written, alone) = (Vec::new(), out.len());
                    if sessions[0].can_rewind() {
                        // Two texts that write in a pool, next to one that reads.
                        let mut pool = KvPool::new();
                        let ids = sessions.each_ref().map(|s| pool.insert(s.caches()));
                        for (rows, logits) in [(LENT + 8, 1), (LENT, 0), (5, 2), (LENT, 2)] {
                            let at = sessions[1].len();
                            let next = Next { pool: &mut pool, ids: &ids, tokens: &text[rows..rows + 2] };
                            let mut part = [Part { tokens: &text[at..at + rows], session: &mut sessions[1], logits }];
                            out.push(forja::no_grad(|| model.forward_batch(Some(next), &mut part)).unwrap().to_vec());
                            assert_eq!(out[out.len() - 1].len(), (2 + logits) * model.vocabulary());
                        }
                        written = ids.map(|id| pool.get(id, pool.len(id))).to_vec();
                    }
                    for (c, layer) in sessions.iter().map(|s| &s.caches).chain(&written).flat_map(|s| s.iter().zip(&model.layers)) {
                        let Some((k, v)) = c.get() else { continue };
                        assert!(k.device() == layer.device() && v.device() == layer.device());
                        out.extend([k.to_vec(), v.to_vec()]);
                    }
                    for (i, t) in sessions.iter_mut().flat_map(Session::states) {
                        assert!(t.device() == model.layers[i].device());
                        out.push(t.to_vec());
                    }
                    (out, if written.is_empty() { usize::MAX } else { alone })
                };
                let ((want, alone), (got, _)) = (run(&model), run(&lending));
                // Next to a half, the smallest difference rounds to the next F16.
                let most = |sums: f32| if cache.is_some() && sums > 0.0 { sums + 2f32.powi(-10) } else { sums };
                assert_eq!(want.len(), got.len());
                for (i, (want, got)) in want.iter().zip(&got).enumerate() {
                    let top = want.iter().fold(0.0f32, |m, x| m.max(x.abs()));
                    let e = want.iter().zip(got).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
                    // The rows of a pool are computed apart from the others, and products of fewer rows add in another order.
                    let most = most(if i >= alone { sums.max(2e-5) } else { sums });
                    assert!(e <= most * top, "{name} in {cache:?}, {i}: {e} of {top}");
                }
            }
            drop((model, lending));
            gguf.iter().for_each(|gguf| drop(std::fs::remove_file(gguf)));
        }
    }

    /// With the experts on the CPU and the rest on the device of the tests, and there copies of fewer experts than a layer
    /// has: whichever they are, and however they change, the logits are those of the CPU.
    #[test]
    fn copies_of_experts_compute_the_same() {
        use super::{Copies, Device, LENT, Part};
        let id = std::env::var("FORJA_TEST_DEVICE").unwrap_or_else(|_| "cpu".into());
        let device = Device::open(&id).unwrap();
        let more = [
            "deepseek2", "deepseek3", "glm4moe", "dots1", "olmoe", "granitemoe-shared", "ernie4_5-moe", "cohere2moe",
            "cohere2moe-sigmoid", "gpt-oss",
        ];
        for name in ["qwen2moe", "qwen3moe", "mixtral"].into_iter().chain(more) {
            let dir = format!("{}/../../tests/data/small-{name}", env!("CARGO_MANIFEST_DIR"));
            let setup = forja::Setup::from_args(&mut vec!["--device=cpu".to_string()]).unwrap();
            let source = Source::open(dir, &setup).unwrap();
            let model = source.load().unwrap();
            let split = |most: usize, step: usize| {
                let mut split = source.load().unwrap();
                split.layers.iter_mut().for_each(|l| *l = l.lent(&device));
                split.lend_to(device.clone());
                split.copy_to(&device, most, step);
                split
            };
            let text: Vec<u32> = (0..300).map(|t| ((t * t * 7 + t) % model.vocabulary()) as u32).collect();
            let run = |model: &super::Model, seen: &mut dyn FnMut(Vec<usize>)| {
                let (mut session, mut at, mut out) = (model.session(None), 0, Vec::new());
                for rows in [LENT + 8, 1, 1, 3, 70, 1, 2, 1, 1, 9, 1, 1, 1, 50, 1, 1] {
                    let part = Part { tokens: &text[at..at + rows], session: &mut session, logits: rows.min(4) };
                    out.extend(forja::no_grad(|| model.forward_batch(None, &mut [part])).unwrap().to_vec());
                    at += rows;
                    model.copies.iter().for_each(|c| seen(held(c)));
                }
                out
            };
            fn held(c: &Copies) -> Vec<usize> {
                let s = c.state();
                let held: Vec<usize> = (0..s.copied.len()).filter(|&i| s.copied[i].is_some()).collect();
                let bytes = |&i: &usize| c.experts[i].iter().map(|l| l.weight.bytes()).sum::<usize>();
                assert!(s.step == 0 || held.iter().map(bytes).sum::<usize>() == s.uses.held() && s.uses.held() <= s.most);
                held
            }
            let want = run(&model, &mut |_| panic!("the CPU has no copies"));
            let top = want.iter().fold(0.0f32, |m, x| m.max(x.abs()));
            // As in the test above: sums of up to 256 products in F32, a few of them one after another.
            let same = |got: &[f32], what: &str| {
                let e = want.iter().zip(got).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
                assert!(want.len() == got.len() && e <= 2e-5 * top, "{name}, {what}: {e} of {top}");
            };
            let first = model.layers.iter().find(|l| !l.apart().is_empty()).expect("it has experts").apart();
            let each = first[0].iter().map(|l| l.weight.bytes()).sum::<usize>();
            let count = first.len();

            let changing = split(2 * each + each / 2, each);
            let mut seen = Vec::new();
            same(&run(&changing, &mut |now| seen.push(now)), "changing");
            assert!(count > 2 && seen[0].is_empty() && seen[1].len() == 1 && seen[2..].iter().all(|s| s.len() == 2), "{seen:?}");
            // Without memory they go, and do not come back.
            assert!(changing.fewer_copies());
            same(&run(&changing, &mut |now| assert!(now.len() <= 1)), "fewer");
            while changing.fewer_copies() {}
            same(&run(&changing, &mut |now| assert!(now.is_empty())), "none");

            // Always the same ones: some of a layer, all of one, and all.
            for fixed in [vec![0, count + 1], (0..count).collect(), (0..2 * count).collect()] {
                let model = split(usize::MAX, 0);
                let copies = &model.copies[0];
                for &i in &fixed {
                    copies.state().copied[i] = Some(std::sync::Arc::new(copies.experts[i].iter().map(|l| l.to_device(&device)).collect()));
                }
                let got = run(&model, &mut |now| assert_eq!(now, fixed));
                same(&got, &format!("{fixed:?}"));
                assert!(got == run(&model, &mut |_| ()), "what it read before changes the logits");
            }
            assert!(split(each - 1, each).copies.is_empty(), "no room for one");
        }
    }

    /// Some files write the heads of each layer: Granite 4.0, for one.
    #[test]
    fn heads_of_each_layer() {
        let dir = format!("{}/../../tests/data/small-granite", env!("CARGO_MANIFEST_DIR"));
        let setup = forja::Setup::from_args(&mut vec!["--device=cpu".to_string()]).unwrap();
        let mut all = Source::open(dir, &setup).unwrap().metadata;
        let one = super::Config::from_metadata(&all).unwrap();
        assert!(one.kv_heads != one.heads);
        let heads = |n: usize| super::Value::U32(n as u32);
        all.insert("granite.attention.head_count_kv".into(), super::Value::Array(vec![heads(one.kv_heads); one.layers]));
        assert_eq!(super::Config::from_metadata(&all).unwrap().kv_heads, one.kv_heads);
        all.insert("granite.attention.head_count_kv".into(), super::Value::Array(vec![heads(1), heads(2)]));
        assert!(super::Config::from_metadata(&all).unwrap_err().to_string().contains("head_count_kv is not the same"));
    }

    /// The published GGUF of StableLM 2 say that it goes in parallel, and it does not.
    #[test]
    fn stablelm_in_series() {
        let setup = forja::Setup::from_args(&mut vec!["--device=cpu".to_string()]).unwrap();
        for (name, flow) in [("small-stablelm", super::Flow::Serial), ("small-stablelm-parallel", super::Flow::Parallel)] {
            let dir = format!("{}/../../tests/data/{name}", env!("CARGO_MANIFEST_DIR"));
            let mut source = Source::open(dir, &setup).unwrap();
            source.metadata.insert("stablelm.use_parallel_residual".into(), super::Value::Bool(true));
            let file = std::env::temp_dir().join(format!("{name}-{}.gguf", std::process::id()));
            source.save(&file).unwrap();
            let source = Source::open(&file, &setup).unwrap();
            assert_eq!(source.config().unwrap().flow, flow, "{name}");
            drop((source.load().unwrap(), source));
            std::fs::remove_file(&file).unwrap();
        }
    }

    /// Texts with other strengths of two adapters, that change every matrix, have in one pass the logits of their own.
    #[test]
    fn one_pass_for_several_strengths() {
        use super::{Device, Layer, Part, TABLE};
        use forja::{Rng, Tensor, io::{Adapter, LowRank}};
        let device = forja::Setup::from_args(&mut vec![format!("--device={}", std::env::var("FORJA_TEST_DEVICE").unwrap_or("cpu".into()))]).unwrap();
        type Rows = [(usize, usize, Vec<f32>)];
        let (mut rng, mut worst) = (Rng::new(5), 0.0f32);
        for name in ["llama", "qwen2", "qwen3", "gemma2", "gemma3", "mistral3", "olmo2", "command-r", "gptneox", "cohere2"] {
            let dir = format!("{}/../../tests/data/small-{name}", env!("CARGO_MANIFEST_DIR"));
            let file = std::path::Path::new(&dir).join("model.gguf");
            let model = Source::open(if file.is_file() { file } else { dir.into() }, &device).unwrap().load().unwrap();
            let mut adapter = || {
                let linears = model.layers.iter().flat_map(Layer::linears).chain([&model.output]).filter(|l| l.name != TABLE);
                let pairs = linears.map(|l| {
                    let [outputs, inputs] = l.weight.shape()[..] else { panic!("a matrix") };
                    let mut half = |shape: &[usize]| &Tensor::randn(shape, &mut rng, &Device::cpu()) * 0.1;
                    (l.name.clone(), LowRank::new(&half(&[3, inputs]), &half(&[outputs, 3]), 0.5).unwrap())
                });
                Adapter { pairs: pairs.collect(), ..Adapter::default() }
            };
            let whole = model.with_adapter(&adapter()).unwrap().with_adapter(&adapter()).unwrap();
            assert!(whole.mixes());
            let strengths = [vec![1.0, 0.0], vec![0.0, 0.0], vec![-0.5, 2.0]];
            let text: Vec<u32> = (0..60).map(|t| ((t * t * 7 + t) % model.vocabulary()) as u32).collect();
            // The tokens of each text and its logits, one step after another.
            let steps = [[(7, 1), (20, 3), (1, 1)], [(1, 1), (1, 1), (1, 1)], [(3, 0), (1, 1), (9, 9)], [(2, 0), (2, 0), (4, 2)]];
            let run = |model: &dyn Fn(&Rows) -> super::Model, of: &[usize]| {
                let mut sessions: Vec<_> = of.iter().map(|_| whole.session(None)).collect();
                let each = steps.iter().map(|step| {
                    let rows: Vec<_> = of.iter().map(|&i| (step[i].0, step[i].1, strengths[i].clone())).collect();
                    let parts = sessions.iter_mut().zip(&rows).map(|(session, r)| {
                        let at = session.len();
                        Part { tokens: &text[at..at + r.0], session, logits: r.1 }
                    });
                    let logits = forja::no_grad(|| model(&rows).forward_batch(None, &mut parts.collect::<Vec<_>>()));
                    logits.map_or(Vec::new(), |t| t.to_vec())
                });
                each.collect::<Vec<_>>()
            };
            let together = run(&|rows| whole.with_strengths_of(rows).unwrap(), &[0, 1, 2]);
            let alone = [0, 1, 2].map(|i| run(&|_| whole.with_strengths(&strengths[i]).unwrap(), &[i]));
            for (i, got) in together.iter().enumerate() {
                let want = [&alone[0][i][..], &alone[1][i], &alone[2][i]].concat();
                assert_eq!(got.len(), want.len());
                let top = want.iter().fold(0.0f32, |m, x| m.max(x.abs()));
                let e = want.iter().zip(got).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
                worst = worst.max(e / top);
                // As in `lent_layers_compute_the_same`: the kernels add in another order with other rows.
                assert!(e <= 2e-5 * top, "{name}, step {i}: {e} of {top}");
            }
            assert!(alone[0][0] != alone[1][0]);
            let less = whole.without_adapter(1).unwrap();
            assert!(less.with_strengths(&strengths[2]).is_err());
            assert_eq!(run(&|_| less.with_strengths(&strengths[0]).unwrap(), &[0]), alone[0], "{name}");
            let mut replaces = Adapter::default();
            replaces.whole.insert("output_norm.weight".into(), Tensor::zeros(&[1], &Device::cpu()));
            assert!(model.with_adapter(&replaces).is_err());
        }
        println!("off by {worst:e} of the largest");
    }

    /// The keys and values of the first layer depend only on each token and its position: those that move are the ones
    /// that the model gives there. Each layer goes first once, because some have other angles.
    #[test]
    fn keys_go_to_other_positions() {
        let mut moved = Vec::new();
        for entry in std::fs::read_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/data")).unwrap().flatten() {
            let name = entry.file_name().into_string().unwrap();
            if !name.starts_with("small-") {
                continue;
            }
            let file = entry.path().join("model.gguf");
            let path = if file.is_file() { file } else { entry.path() };
            let setup = forja::Setup::from_args(&mut vec!["--device=cpu".to_string()]).unwrap();
            let mut model = Source::open(path, &setup).unwrap().load().unwrap();
            if !model.can_pick() || model.writes().and_then(|()| model.in_order()).is_err() {
                continue;
            }
            let text: Vec<u32> = (0..70).map(|t| ((t * t * 7 + t) % model.vocabulary()) as u32).collect();
            let left = [&text[..9], &text[20..40], &text[45..]].concat();
            for i in 0..model.config.caching() {
                model.layers.swap(0, i);
                model.config.windows.swap(0, i);
                let read = |text: &[u32]| {
                    let mut session = model.session(None);
                    forja::no_grad(|| model.forward(text, &mut session));
                    session
                };
                let got = model.pick(&read(&text), &pieces([(0, 0, 9), (20, 9, 20), (45, 29, 25)]));
                assert_eq!(got.pos, left.len());
                // Further on too, after something else.
                let longer = [&left[..], &text[..30]].concat();
                let mut more = read(&left);
                more.join(&model.pick(&read(&text), &pieces([(0, left.len(), 10), (10, left.len() + 10, 5), (15, left.len() + 15, 15)])));
                for (got, left) in [(got, left.clone()), (more, longer)] {
                    let [(k, v), (want_k, want_v)] = [&got, &read(&left)].map(|s| s.caches[0].get().unwrap());
                    assert_eq!(v.to_vec(), want_v.to_vec(), "{name}, layer {i}");
                    let error = (&k - &want_k).abs().max().item() / want_k.abs().max().item();
                    // Two turns of a pair, each one with angles of up to 70 rounded to 24 bits: 2 * 70 * 2^-24, and the sums.
                    assert!(error < 1.5e-5, "{name}, layer {i}: {error}");
                }
                model.layers.swap(0, i);
                model.config.windows.swap(0, i);
            }
            moved.push(name);
        }
        moved.sort();
        let all = [
            "arcee", "cohere2", "cohere2moe", "cohere2moe-sigmoid", "command-r", "dots1", "ernie4_5", "ernie4_5-moe",
            "exaone-moe", "exaone4", "flint", "gemma", "gemma2", "gemma3", "gemma4", "gemma4-dense", "gemma4-moe", "glm4",
            "glm4moe", "gpt-oss", "gptneox", "gptneox-serial", "granite", "granite_swa", "granitemoe", "granitemoe-shared",
            "granitemoe_swa", "hy_v3", "llama", "mellum", "minimax-m2", "mistral3", "mixtral", "nemotron", "olmo", "olmo2",
            "olmo3",
            "olmoe", "phi2", "phi3", "qwen2", "qwen2moe", "qwen3", "qwen3moe", "seed_oss", "smollm3", "stablelm",
            "stablelm-parallel", "starcoder2",
        ];
        assert_eq!(moved, all.map(|name| format!("small-{name}")));
    }
}
