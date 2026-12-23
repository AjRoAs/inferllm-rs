//! Decoder-only transformers of the LLaMA family read from GGUF: `llama`, `qwen2` and `qwen3`.
//!
//! The graph is llama.cpp's: RMSNorm before attention and before the SwiGLU feed-forward,
//! rotary positions, grouped-query attention with a cache, optional biases on the projections
//! (Qwen2) and RMSNorm on each query and key head (Qwen3).

use forja::io::gguf::{Gguf, Value};
use forja::nn::{KvCache, Rope, attention};
use forja::{DType, Device, Error, Result, Tensor};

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

struct Layer {
    attn_norm: Tensor,
    q: (Tensor, Option<Tensor>),
    k: (Tensor, Option<Tensor>),
    v: (Tensor, Option<Tensor>),
    q_norm: Option<Tensor>,
    k_norm: Option<Tensor>,
    out: Tensor,
    ffn_norm: Tensor,
    gate: Tensor,
    up: Tensor,
    down: Tensor,
}

pub struct Model {
    pub config: Config,
    embd: Tensor,
    norm: Tensor,
    output: Tensor,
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
    /// Forgets everything after the first `len` positions.
    pub fn truncate(&mut self, len: usize) {
        self.caches.iter_mut().for_each(|c| c.truncate(len));
    }
}

impl Model {
    /// Reads the weights in the types they are stored in.
    pub fn load(g: &Gguf, device: &Device) -> Result<Model> {
        let mut config = Config::from_gguf(g)?;
        if g.tensors.contains_key("rope_freqs.weight") {
            // LLaMA 3.1 and later: divisors of the rotary frequencies.
            config.rope.factors = Some(g.tensor("rope_freqs.weight", &Device::cpu())?.to_vec());
        }
        let t = |name: &str| g.tensor(name, device);
        let opt = |name: &str| g.tensors.contains_key(name).then(|| t(name)).transpose();
        let mut layers = Vec::with_capacity(config.layers);
        for i in 0..config.layers {
            let p = |s: &str| format!("blk.{i}.{s}");
            let proj = |s: &str| -> Result<(Tensor, Option<Tensor>)> {
                Ok((
                    t(&p(&format!("{s}.weight")))?,
                    opt(&p(&format!("{s}.bias")))?,
                ))
            };
            layers.push(Layer {
                attn_norm: t(&p("attn_norm.weight"))?,
                q: proj("attn_q")?,
                k: proj("attn_k")?,
                v: proj("attn_v")?,
                q_norm: opt(&p("attn_q_norm.weight"))?,
                k_norm: opt(&p("attn_k_norm.weight"))?,
                out: t(&p("attn_output.weight"))?,
                ffn_norm: t(&p("ffn_norm.weight"))?,
                gate: t(&p("ffn_gate.weight"))?,
                up: t(&p("ffn_up.weight"))?,
                down: t(&p("ffn_down.weight"))?,
            });
        }
        let embd = t("token_embd.weight")?;
        // Tied embeddings when there is no separate output matrix.
        let output = opt("output.weight")?.unwrap_or_else(|| embd.clone());
        Ok(Model {
            embd,
            norm: t("output_norm.weight")?,
            output,
            layers,
            config,
        })
    }

    /// An empty sequence. `cache` is the type keys and values are stored in.
    pub fn session(&self, cache: Option<DType>) -> Session {
        let c = cache.map_or_else(KvCache::new, KvCache::with_dtype);
        Session {
            caches: vec![c; self.layers.len()],
        }
    }

    fn norm(&self, x: &Tensor, w: &Tensor) -> Tensor {
        &x.rms_normalize(&[-1], self.config.eps) * w
    }

    /// Runs `tokens` after the ones already in `s` and returns the logits of the last one.
    pub fn forward(&self, tokens: &[u32], s: &mut Session) -> Tensor {
        let c = &self.config;
        let (t, pos, hd) = (tokens.len(), s.len(), c.head_dim);
        let mut x = self.embd.select(tokens);
        let positions: Vec<usize> = (pos..pos + t).collect();
        let (cos, sin) = c.rope.tables(&positions, x.device());
        for (layer, cache) in self.layers.iter().zip(&mut s.caches) {
            let h = self.norm(&x, &layer.attn_norm);
            let proj = |(w, b): &(Tensor, Option<Tensor>), heads: usize| {
                let y = h.matmul_t(w);
                let y = match b {
                    Some(b) => &y + b,
                    None => y,
                };
                y.reshape(&[1, t, heads, hd]).permute(&[0, 2, 1, 3])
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
            let (k, v) = cache.append(&k, &v);
            let a = if cache.dtype == Some(DType::F16) {
                attention_f16(&q, &k, &v)
            } else {
                attention(&q, &k, &v, None, true, None)
            };
            let a = a.permute(&[0, 2, 1, 3]).reshape(&[t, c.heads * hd]);
            x = &x + &a.matmul_t(&layer.out);
            let h = self.norm(&x, &layer.ffn_norm);
            let f = &h.matmul_t(&layer.gate).silu() * &h.matmul_t(&layer.up);
            x = &x + &f.matmul_t(&layer.down);
        }
        let last = x.narrow(0, t - 1, 1);
        self.norm(&last, &self.norm)
            .matmul_t(&self.output)
            .reshape(&[self.output.shape()[0]])
    }
}

/// Causal attention over a half-precision cache with ggml's roundings: products with an `F16`
/// matrix round the other operand to `F16` too, so queries are rounded before `q k^T` and
/// probabilities before `p v`. This is what llama.cpp computes with its default `F16` cache and
/// flash attention off; with it on, it also accumulates `p v` in `F16`, which this leaves out.
fn attention_f16(q: &Tensor, k: &Tensor, v: &Tensor) -> Tensor {
    let s = q.shape();
    let (heads, kv_heads, tq, tk, d) = (s[1], k.shape()[1], s[2], k.shape()[2], s[3]);
    let g = heads / kv_heads;
    let group = |t: &Tensor| t.reshape(&[s[0], kv_heads, g * tq, d]);
    // Queries sharing a key head are stacked, so the keys are not copied once per query head.
    let q = group(&q.to_dtype(DType::F16).to_dtype(DType::F32));
    let mut scores = &q.matmul(&k.transpose(-1, -2)) * (1.0 / (d as f32).sqrt());
    if tq > 1 {
        let offset = tk as i64 - tq as i64;
        let hidden =
            (0..g * tq * tk).map(|i| ((i % tk) as i64 > ((i / tk) % tq) as i64 + offset) as i32);
        let mask = Tensor::from_i32(hidden.collect(), &[g * tq, tk], q.device());
        scores = scores.masked_fill(&mask, f32::NEG_INFINITY);
    }
    let p = scores.softmax(-1);
    p.to_dtype(DType::F16)
        .matmul(v)
        .reshape(&[s[0], heads, tq, d])
}
