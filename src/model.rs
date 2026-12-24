//! Decoder-only transformers of the LLaMA family described by GGUF: `llama`, `qwen2` and `qwen3`.
//!
//! The graph is llama.cpp's: RMSNorm before attention and before the SwiGLU feed-forward,
//! rotary positions, grouped-query attention with a cache, optional biases on the projections
//! (Qwen2) and RMSNorm on each query and key head (Qwen3).

use crate::source::{Metadata, ROPE_FACTORS};
use forja::io::gguf::{Gguf, Value};
use forja::io::{Weight, Weights};
use forja::nn::{KvCache, Rope};
use forja::{DType, Error, Result, Tensor};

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
    pub context: usize,
}

impl Config {
    pub fn from_gguf(g: &Gguf) -> Result<Config> {
        Config::from_metadata(&g.metadata)
    }

    /// From the metadata of a GGUF file, or what [`crate::Source`] makes like it.
    pub fn from_metadata(g: &Metadata) -> Result<Config> {
        let arch = g
            .get("general.architecture")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let interleaved = match arch.as_str() {
            // ggml's normal mode: the converter reorders LLaMA's query and key rows for it.
            "llama" => true,
            "qwen2" | "qwen3" => false,
            other => {
                return Err(Error::Format(format!(
                    "architecture {other:?} is not supported"
                )));
            }
        };
        let key = |k: &str| format!("{arch}.{k}");
        let num = |k: &str| g.get(&key(k)).and_then(Value::as_f64);
        let int = |k: &str| {
            num(k)
                .map(|v| v as usize)
                .ok_or_else(|| Error::Format(format!("missing {}", key(k))))
        };
        let (embd, heads) = (int("embedding_length")?, int("attention.head_count")?);
        let head_dim = num("attention.key_length").map_or(embd / heads, |v| v as usize);
        let mut rope = Rope::new(
            num("rope.dimension_count").map_or(head_dim, |v| v as usize),
            num("rope.freq_base").unwrap_or(10000.0) as f32,
        );
        rope.interleaved = interleaved;
        if let Some(factors) = g.get(ROPE_FACTORS).and_then(Value::as_array) {
            let factors = factors.iter().filter_map(Value::as_f64);
            rope.factors = Some(factors.map(|v| v as f32).collect());
        }
        match g.get(&key("rope.scaling.type")).and_then(Value::as_str) {
            None | Some("none") => {}
            Some("linear") => rope.scale = 1.0 / num("rope.scaling.factor").unwrap_or(1.0) as f32,
            Some(other) => {
                return Err(Error::Format(format!(
                    "rope scaling {other:?} is not supported"
                )));
            }
        }
        Ok(Config {
            layers: int("block_count")?,
            embd,
            heads,
            kv_heads: num("attention.head_count_kv").map_or(heads, |v| v as usize),
            head_dim,
            eps: num("attention.layer_norm_rms_epsilon").unwrap_or(1e-5) as f32,
            rope,
            context: int("context_length").unwrap_or(4096),
            arch,
        })
    }
}

/// Tokens that go through the layers together.
pub const BATCH: usize = 512;

struct Linear {
    weight: Weight,
    bias: Option<Tensor>,
}

impl Linear {
    fn forward(&self, x: &Tensor) -> Tensor {
        let y = self.weight.product(x);
        match &self.bias {
            Some(b) => &y + b,
            None => y,
        }
    }
}

struct Layer {
    attn_norm: Tensor,
    q: Linear,
    k: Linear,
    v: Linear,
    q_norm: Option<Tensor>,
    k_norm: Option<Tensor>,
    out: Linear,
    ffn_norm: Tensor,
    gate: Linear,
    up: Linear,
    down: Linear,
}

pub struct Model {
    pub config: Config,
    embd: Tensor,
    norm: Tensor,
    output: Weight,
    layers: Vec<Layer>,
}

/// The state of one sequence: a cache per layer and the position reached.
pub struct Session {
    caches: Vec<KvCache>,
}

impl Session {
    pub fn len(&self) -> usize {
        self.caches.first().map_or(0, KvCache::len)
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Makes room for `len` positions at once, when their number is known.
    pub fn reserve(&mut self, len: usize) {
        self.caches.iter_mut().for_each(|c| c.reserve(len));
    }
    /// Forgets everything after the first `len` positions.
    pub fn truncate(&mut self, len: usize) {
        self.caches.iter_mut().for_each(|c| c.truncate(len));
    }
}

impl Model {
    /// Reads a GGUF model to the device and in the types that `w` says. [`crate::Source`] opens the
    /// other formats too.
    pub fn load(w: &Weights) -> Result<Model> {
        let g = w.gguf().ok_or_else(|| Error::Format("the model is not a GGUF file".into()))?;
        Model::with_config(w, Config::from_gguf(g)?)
    }

    /// Reads weights with the names of GGUF.
    pub fn with_config(w: &Weights, mut config: Config) -> Result<Model> {
        if w.contains("rope_freqs.weight") {
            // LLaMA 3.1 and later: divisors of the rotary frequencies.
            config.rope.factors = Some(w.tensor("rope_freqs.weight")?.to_vec());
        }
        let t = |name: &str| w.tensor(name);
        let opt = |name: &str| w.find(name);
        let mut layers = Vec::with_capacity(config.layers);
        for i in 0..config.layers {
            let p = |s: &str| format!("blk.{i}.{s}");
            let proj = |s: &str| -> Result<Linear> {
                Ok(Linear {
                    weight: w.weight(&p(&format!("{s}.weight")))?,
                    bias: opt(&p(&format!("{s}.bias")))?,
                })
            };
            layers.push(Layer {
                attn_norm: t(&p("attn_norm.weight"))?,
                q: proj("attn_q")?,
                k: proj("attn_k")?,
                v: proj("attn_v")?,
                q_norm: opt(&p("attn_q_norm.weight"))?,
                k_norm: opt(&p("attn_k_norm.weight"))?,
                out: proj("attn_output")?,
                ffn_norm: t(&p("ffn_norm.weight"))?,
                gate: proj("ffn_gate")?,
                up: proj("ffn_up")?,
                down: proj("ffn_down")?,
            });
        }
        let embd = t("token_embd.weight")?;
        // Tied embeddings when there is no separate output matrix.
        let output = match w.contains("output.weight") {
            true => w.weight("output.weight")?,
            false => embd.clone().into(),
        };
        Ok(Model {
            embd,
            norm: t("output_norm.weight")?,
            output,
            layers,
            config,
        })
    }

    /// Number of tokens the model knows.
    pub fn vocabulary(&self) -> usize {
        self.embd.shape()[0]
    }

    /// An empty sequence. `cache` is the type keys and values are stored in.
    pub fn session(&self, cache: Option<DType>) -> Session {
        let c = cache.map_or_else(KvCache::new, KvCache::with_dtype);
        Session {
            caches: vec![c; self.layers.len()],
        }
    }

    fn norm(&self, x: &Tensor, w: &Tensor) -> Tensor {
        x.rms_norm(w, self.config.eps)
    }

    /// Runs `tokens` after the ones already in `s` and returns the logits of the last one.
    ///
    /// Long inputs go through the layers in parts of [`BATCH`] tokens, as in llama.cpp: the scores
    /// of attention take memory in proportion to the tokens of a part times all the ones before.
    pub fn forward(&self, tokens: &[u32], s: &mut Session) -> Tensor {
        let parts = tokens.chunks(BATCH);
        let last = parts.map(|part| self.layers(part, s)).last().expect("no tokens to run");
        self.output
            .product(&self.norm(&last, &self.norm))
            .reshape(&[self.vocabulary()])
    }

    /// The hidden state of the last of `tokens` after every layer.
    fn layers(&self, tokens: &[u32], s: &mut Session) -> Tensor {
        let c = &self.config;
        let (t, pos, hd) = (tokens.len(), s.len(), c.head_dim);
        // The state is in F32, whatever the table is stored in.
        let mut x = self.embd.select(tokens).to_dtype(DType::F32);
        let positions: Vec<usize> = (pos..pos + t).collect();
        let (cos, sin) = c.rope.tables(&positions, x.device());
        for (layer, cache) in self.layers.iter().zip(&mut s.caches) {
            let h = self.norm(&x, &layer.attn_norm);
            let proj = |l: &Linear, heads: usize| {
                l.forward(&h).reshape(&[1, t, heads, hd]).permute(&[0, 2, 1, 3])
            };
            let (mut q, mut k, v) = (
                proj(&layer.q, c.heads),
                proj(&layer.k, c.kv_heads),
                proj(&layer.v, c.kv_heads),
            );
            if let Some(w) = &layer.q_norm {
                q = self.norm(&q, w);
            }
            if let Some(w) = &layer.k_norm {
                k = self.norm(&k, w);
            }
            let (q, k) = (c.rope.rotate(&q, &cos, &sin), c.rope.rotate(&k, &cos, &sin));
            let a = cache.attention(&q, &k, &v, true, None);
            let a = a.permute(&[0, 2, 1, 3]).reshape(&[t, c.heads * hd]);
            x = &x + &layer.out.forward(&a);
            let h = self.norm(&x, &layer.ffn_norm);
            let f = layer.gate.forward(&h).swiglu(&layer.up.forward(&h));
            x = &x + &layer.down.forward(&f);
        }
        x.narrow(0, t - 1, 1)
    }
}
