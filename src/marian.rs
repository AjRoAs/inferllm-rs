//! The Marian transformer: encoder, decoder with caches, and the files of a model directory.

use crate::Error;
use forja::{DType, Device, Tensor, io, nn};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::Path;

/// The type of the weights of the products.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Precision {
    /// 32-bit floats: the same translations as transformers.
    #[default]
    Full,
    /// 8-bit blocks (ggml's `Q8_0`): faster on a CPU, with a few different words.
    Q8,
}

/// The search looks at the vocabulary in blocks of this many tokens.
pub const BLOCK: usize = 64;

#[derive(Debug, Clone)]
pub struct Config {
    pub size: usize,
    pub vocabulary: usize,
    pub encoder_layers: usize,
    pub encoder_heads: usize,
    pub decoder_layers: usize,
    pub decoder_heads: usize,
    /// Positions of the sinusoidal table: the longest source or translation, in tokens.
    pub max_positions: usize,
    pub embedding_scale: f32,
    activation: Activation,
    pub start: u32,
    pub eos: u32,
    pub pad: u32,
    pub beams: usize,
    /// Tokens of a translation, the start one included.
    pub max_length: usize,
    pub length_penalty: f32,
    /// Tokens that are never generated.
    pub banned: Vec<u32>,
}

#[derive(Debug, Clone, Copy)]
enum Activation {
    Silu,
    Relu,
    Gelu,
}

impl Config {
    pub fn read(dir: &Path) -> Result<Config, Error> {
        let model = json(&dir.join("config.json"))?;
        // Generation settings used to live in config.json, and some models still have only that.
        let file = dir.join("generation_config.json");
        let generation = if file.exists() { json(&file)? } else { Value::Null };
        let bad = |key: &str| Error::Model(format!("{}: missing or wrong {key}", dir.display()));
        let size = |key: &str| {
            let n = model[key].as_u64().filter(|&n| n > 0 && n < 1 << 24);
            n.map(|n| n as usize).ok_or_else(|| bad(key))
        };
        let either = |key: &str| if generation[key].is_null() { &model[key] } else { &generation[key] };
        let vocabulary = size("vocab_size")?;
        let token = |key: &str| {
            let n = either(key).as_u64().filter(|&n| n < vocabulary as u64);
            n.map(|n| n as u32).ok_or_else(|| bad(key))
        };
        for (key, want) in
            [("normalize_before", false), ("normalize_embedding", false), ("add_final_layer_norm", false)]
        {
            if model[key].as_bool().unwrap_or(want) != want {
                return Err(Error::Model(format!("{key} is not supported")));
            }
        }
        if model["share_encoder_decoder_embeddings"].as_bool() == Some(false) {
            return Err(Error::Model("separate source and target vocabularies are not supported".into()));
        }
        let config = Config {
            size: size("d_model")?,
            vocabulary,
            encoder_layers: size("encoder_layers")?,
            encoder_heads: size("encoder_attention_heads")?,
            decoder_layers: size("decoder_layers")?,
            decoder_heads: size("decoder_attention_heads")?,
            max_positions: size("max_position_embeddings")?,
            embedding_scale: match model["scale_embedding"].as_bool() {
                Some(true) => (size("d_model")? as f32).sqrt(),
                _ => 1.0,
            },
            activation: match model["activation_function"].as_str() {
                Some("swish" | "silu") => Activation::Silu,
                Some("relu") => Activation::Relu,
                Some("gelu") => Activation::Gelu,
                _ => return Err(bad("activation_function")),
            },
            start: token("decoder_start_token_id")?,
            eos: token("eos_token_id")?,
            pad: token("pad_token_id")?,
            beams: either("num_beams").as_u64().unwrap_or(1).clamp(1, 64) as usize,
            max_length: either("max_length").as_u64().unwrap_or(512).clamp(2, 1 << 16) as usize,
            length_penalty: either("length_penalty").as_f64().unwrap_or(1.0) as f32,
            banned: match either("bad_words_ids") {
                Value::Null => Vec::new(),
                words => (words.as_array().ok_or_else(|| bad("bad_words_ids"))?.iter())
                    .map(|w| match w.as_array().map(Vec::as_slice) {
                        Some([id]) => id.as_u64().filter(|&n| n < vocabulary as u64).map(|n| n as u32),
                        _ => None,
                    })
                    .collect::<Option<_>>()
                    .ok_or_else(|| bad("bad_words_ids"))?,
            },
        };
        if !config.size.is_multiple_of(config.encoder_heads) || !config.size.is_multiple_of(config.decoder_heads) {
            return Err(bad("attention heads"));
        }
        Ok(config)
    }
}

pub(crate) fn json(path: &Path) -> Result<Value, Error> {
    let text = std::fs::read(path).map_err(|e| Error::File(path.to_path_buf(), e))?;
    serde_json::from_slice(&text).map_err(|e| Error::Model(format!("{}: {e}", path.display())))
}

/// Takes the weights of a file by name, checking shapes.
struct Weights {
    tensors: BTreeMap<String, Tensor>,
    device: Device,
    precision: Precision,
}

impl Weights {
    fn take(&mut self, name: &str, shape: &[usize]) -> Result<Tensor, Error> {
        Ok(self.host(name, shape)?.to_device(&self.device))
    }

    /// In `F32`, on the CPU.
    fn host(&mut self, name: &str, shape: &[usize]) -> Result<Tensor, Error> {
        let t = self.tensors.remove(name).ok_or_else(|| Error::Model(format!("missing tensor {name}")))?;
        if t.shape() != shape {
            return Err(Error::Model(format!("{name} is {:?}, expected {shape:?}", t.shape())));
        }
        Ok(t.to_dtype(DType::F32))
    }

    fn linear(&mut self, name: &str, input: usize, output: usize) -> Result<Linear, Error> {
        let (weight, shape) = (format!("{name}.weight"), [output, input]);
        Ok(Linear {
            weight: match self.precision {
                // Blocks of 32.
                Precision::Q8 if input.is_multiple_of(32) => {
                    self.host(&weight, &shape)?.to_dtype(DType::Q8_0).to_device(&self.device)
                }
                _ => self.host(&weight, &shape)?.transpose(0, 1).to_device(&self.device),
            },
            bias: self.take(&format!("{name}.bias"), &[output])?,
        })
    }

    fn norm(&mut self, name: &str, size: usize) -> Result<Norm, Error> {
        Ok(Norm {
            weight: self.take(&format!("{name}.weight"), &[size])?,
            bias: self.take(&format!("{name}.bias"), &[size])?,
        })
    }

    fn attention(&mut self, name: &str, size: usize, heads: usize) -> Result<Attention, Error> {
        Ok(Attention {
            q: self.linear(&format!("{name}.q_proj"), size, size)?,
            k: self.linear(&format!("{name}.k_proj"), size, size)?,
            v: self.linear(&format!("{name}.v_proj"), size, size)?,
            out: self.linear(&format!("{name}.out_proj"), size, size)?,
            norm: self.norm(&format!("{name}_layer_norm"), size)?,
            heads,
        })
    }

    fn feed_forward(&mut self, name: &str, c: &Config) -> Result<FeedForward, Error> {
        let weight = format!("{name}.fc1.weight");
        let hidden = self.tensors.get(&weight).map_or(0, |t| t.shape()[0]);
        Ok(FeedForward {
            fc1: self.linear(&format!("{name}.fc1"), c.size, hidden)?,
            fc2: self.linear(&format!("{name}.fc2"), hidden, c.size)?,
            norm: self.norm(&format!("{name}.final_layer_norm"), c.size)?,
            activation: c.activation,
        })
    }
}

struct Linear {
    /// Transposed in `F32`, `[input, output]`: several times faster with the few rows of a decoder.
    weight: Tensor,
    bias: Tensor,
}

impl Linear {
    fn forward(&self, x: &Tensor) -> Tensor {
        let y = if self.weight.dtype() == DType::F32 { x.matmul(&self.weight) } else { x.matmul_t(&self.weight) };
        &y + &self.bias
    }
}

struct Norm {
    weight: Tensor,
    bias: Tensor,
}

impl Norm {
    fn forward(&self, x: &Tensor) -> Tensor {
        &(&x.normalize(&[-1], 1e-5) * &self.weight) + &self.bias
    }
}

struct Attention {
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    norm: Norm,
    heads: usize,
}

impl Attention {
    /// `[batch, time, size]` to `[batch, heads, time, size / heads]`.
    fn split(&self, x: &Tensor) -> Tensor {
        let &[b, t, size] = x.shape() else { unreachable!() };
        x.reshape(&[b, t, self.heads, size / self.heads]).permute(&[0, 2, 1, 3])
    }

    fn keys(&self, x: &Tensor) -> (Tensor, Tensor) {
        (self.split(&self.k.forward(x)), self.split(&self.v.forward(x)))
    }

    /// Attention of `x`, added to it and normalized. `mask` is added to the scores.
    fn forward(&self, x: &Tensor, (k, v): (&Tensor, &Tensor), mask: Option<&Tensor>) -> Tensor {
        let y = nn::attention(&self.split(&self.q.forward(x)), k, v, mask, false, None);
        let y = self.out.forward(&y.permute(&[0, 2, 1, 3]).reshape(x.shape()));
        self.norm.forward(&(x + &y))
    }
}

struct FeedForward {
    fc1: Linear,
    fc2: Linear,
    norm: Norm,
    activation: Activation,
}

impl FeedForward {
    fn forward(&self, x: &Tensor) -> Tensor {
        let y = self.fc1.forward(x);
        let y = match self.activation {
            Activation::Silu => y.silu(),
            Activation::Relu => y.relu(),
            Activation::Gelu => y.gelu_erf(),
        };
        self.norm.forward(&(x + &self.fc2.forward(&y)))
    }
}

struct DecoderLayer {
    own: Attention,
    cross: Attention,
    feed: FeedForward,
}

pub struct Marian {
    pub config: Config,
    embedding: Tensor,
    output: Tensor,
    output_bias: Tensor,
    positions: Tensor,
    encoder: Vec<(Attention, FeedForward)>,
    decoder: Vec<DecoderLayer>,
}

/// What the decoder keeps of a batch: per layer, the keys and values of the source, one row per
/// sentence, and those of the tokens generated so far, one row per beam.
pub struct State {
    cross: Vec<(Tensor, Tensor)>,
    own: Vec<Option<(Tensor, Tensor)>>,
    mask: Option<Tensor>,
    time: usize,
}

impl Marian {
    /// Reads `config.json` and `model.safetensors` or `pytorch_model.bin`. The latter is a pickle,
    /// which forja reads without executing anything.
    pub fn load(dir: &Path, device: &Device, precision: Precision) -> Result<Marian, Error> {
        let config = Config::read(dir)?;
        let safe = dir.join("model.safetensors");
        let host = Device::cpu();
        let tensors =
            if safe.exists() { io::load(&safe, &host) } else { io::load_pt(dir.join("pytorch_model.bin"), &host) };
        let tensors = tensors.map_err(|e| Error::Model(format!("weights of {}: {e}", dir.display())))?;
        let mut w = Weights { tensors, device: device.clone(), precision };
        let (size, vocabulary) = (config.size, config.vocabulary);
        // Whole blocks, for the search, with tokens that nothing can choose.
        let padded = vocabulary.next_multiple_of(BLOCK);
        let pad = |t: Tensor| t.pad(&[(0, padded - vocabulary), (0, 0)]);
        let mut bias = w.host("final_logits_bias", &[1, vocabulary])?.to_vec();
        // Not an infinity: WebGPU may assume that there are none.
        config.banned.iter().for_each(|&id| bias[id as usize] = -1e9);
        bias.resize(padded, -1e9);
        let output_bias = Tensor::from_vec(bias, &[1, padded], device);
        // The table is the same tensor for the source, the translation and the output, unless there
        // is a separate one for the latter.
        let table = pad(w.host("model.shared.weight", &[vocabulary, size])?);
        let embedding = table.to_device(device);
        let own = w.tensors.contains_key("lm_head.weight");
        let head = if own { pad(w.host("lm_head.weight", &[vocabulary, size])?) } else { table };
        let output = match precision {
            Precision::Full if !own => embedding.clone(),
            Precision::Q8 if size.is_multiple_of(32) => head.to_dtype(DType::Q8_0).to_device(device),
            _ => head.to_device(device),
        };
        let encoder = (0..config.encoder_layers)
            .map(|i| {
                let name = format!("model.encoder.layers.{i}");
                Ok((
                    w.attention(&format!("{name}.self_attn"), size, config.encoder_heads)?,
                    w.feed_forward(&name, &config)?,
                ))
            })
            .collect::<Result<_, Error>>()?;
        let decoder = (0..config.decoder_layers)
            .map(|i| {
                let name = format!("model.decoder.layers.{i}");
                Ok(DecoderLayer {
                    own: w.attention(&format!("{name}.self_attn"), size, config.decoder_heads)?,
                    cross: w.attention(&format!("{name}.encoder_attn"), size, config.decoder_heads)?,
                    feed: w.feed_forward(&name, &config)?,
                })
            })
            .collect::<Result<_, Error>>()?;
        let positions = Tensor::from_vec(sinusoids(config.max_positions, size), &[config.max_positions, size], device);
        Ok(Marian { config, embedding, output, output_bias, positions, encoder, decoder })
    }

    fn device(&self) -> &Device {
        self.embedding.device()
    }

    /// `[batch, time, size]` for `ids` of `batch` rows, the first at position `start`.
    fn embed(&self, ids: &[u32], batch: usize, start: usize) -> Tensor {
        let time = ids.len() / batch;
        let x = self.embedding.select(ids).reshape(&[batch, time, self.config.size]);
        &(&x * self.config.embedding_scale) + &self.positions.narrow(0, start, time)
    }

    /// Encodes a batch of sentences and prepares the decoder for it.
    pub fn encode(&self, sentences: &[&[u32]]) -> State {
        let (batch, time) = (sentences.len(), sentences.iter().map(|s| s.len()).max().unwrap_or(0));
        assert!(time > 0 && time <= self.config.max_positions, "sentence of {time} tokens");
        let mut ids = Vec::with_capacity(batch * time);
        for s in sentences {
            ids.extend_from_slice(s);
            ids.resize(ids.len() + time - s.len(), self.config.pad);
        }
        let padded = sentences.iter().any(|s| s.len() < time);
        let mask = padded.then(|| {
            let mask =
                sentences.iter().flat_map(|s| (0..time).map(|i| if i < s.len() { 0.0 } else { f32::NEG_INFINITY }));
            Tensor::from_vec(mask.collect(), &[batch, 1, 1, time], self.device())
        });
        let mut x = self.embed(&ids, batch, 0);
        for (attention, feed) in &self.encoder {
            let (k, v) = attention.keys(&x);
            x = feed.forward(&attention.forward(&x, (&k, &v), mask.as_ref()));
        }
        State {
            cross: self.decoder.iter().map(|l| l.cross.keys(&x)).collect(),
            own: vec![None; self.decoder.len()],
            mask,
            time: 0,
        }
    }

    /// Logits of what follows the last token of every beam, the beams of a sentence being
    /// consecutive and as many in each: `[rows, vocabulary]`, with the vocabulary padded to a
    /// multiple of [`BLOCK`]. Those of banned tokens and of the padding are -1e9.
    pub fn step(&self, tokens: &[u32], state: &mut State) -> Tensor {
        let (rows, size) = (tokens.len(), self.config.size);
        let sentences = state.cross[0].0.shape()[0];
        let mut x = self.embed(tokens, rows, state.time);
        for ((layer, own), (ck, cv)) in self.decoder.iter().zip(&mut state.own).zip(&state.cross) {
            let (k, v) = layer.own.keys(&x);
            let (k, v) = match own.take() {
                Some((k0, v0)) => (Tensor::cat(&[&k0, &k], 2), Tensor::cat(&[&v0, &v], 2)),
                None => (k, v),
            };
            x = layer.own.forward(&x, (&k, &v), None);
            *own = Some((k, v));
            // The beams of a sentence look at the same source: they are the queries of one product.
            x = x.reshape(&[sentences, rows / sentences, size]);
            x = layer.cross.forward(&x, (ck, cv), state.mask.as_ref());
            x = layer.feed.forward(&x).reshape(&[rows, 1, size]);
        }
        state.time += 1;
        &x.reshape(&[rows, size]).matmul_t(&self.output) + &self.output_bias
    }
}

impl State {
    /// Keeps `sentences`, and for their beams the history of the old beams `rows`.
    pub fn reorder(&mut self, sentences: Option<&[u32]>, rows: &[u32]) {
        let pick = |(k, v): &(Tensor, Tensor), idx: &[u32]| (k.index_select(0, idx), v.index_select(0, idx));
        if let Some(sentences) = sentences {
            self.cross = self.cross.iter().map(|kv| pick(kv, sentences)).collect();
            self.mask = self.mask.as_ref().map(|m| m.index_select(0, sentences));
        }
        let beams = self.own[0].as_ref().map_or(0, |(k, _)| k.shape()[0]);
        if !rows.iter().copied().eq(0..beams as u32) {
            self.own = self.own.iter().map(|kv| kv.as_ref().map(|kv| pick(kv, rows))).collect();
        }
    }
}

/// Sines in the first half of each row and cosines in the second, computed like the reference: in
/// 64 bits and rounded once.
fn sinusoids(positions: usize, size: usize) -> Vec<f32> {
    let half = size.div_ceil(2);
    let mut out = Vec::with_capacity(positions * size);
    for p in 0..positions {
        let angle = |i: usize| p as f64 / 10000f64.powf(2.0 * i as f64 / size as f64);
        out.extend((0..half).map(|i| angle(i).sin() as f32));
        out.extend((0..size - half).map(|i| angle(i).cos() as f32));
    }
    out
}
