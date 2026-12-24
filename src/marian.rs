//! The Marian transformer: encoder, decoder with caches, and the files of a model directory.

use crate::Error;
use crate::seq2seq::{BLOCK, Seq2Seq, Settings, State, pad};
use crate::weights::{Matrix, Reader, json};
use forja::io::{Recipe, Remap, Weight, Weights};
use forja::{DType, Device, Setup, Tensor, nn};
use serde_json::Value;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct Config {
    pub size: usize,
    pub vocabulary: usize,
    pub encoder_layers: usize,
    pub encoder_heads: usize,
    pub decoder_layers: usize,
    pub decoder_heads: usize,
    pub embedding_scale: f32,
    activation: Activation,
    /// The positions are those of the sinusoidal table.
    pub settings: Settings,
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
        let max_positions = size("max_position_embeddings")?;
        let config = Config {
            size: size("d_model")?,
            vocabulary,
            encoder_layers: size("encoder_layers")?,
            encoder_heads: size("encoder_attention_heads")?,
            decoder_layers: size("decoder_layers")?,
            decoder_heads: size("decoder_attention_heads")?,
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
            settings: Settings {
                start: token("decoder_start_token_id")?,
                eos: token("eos_token_id")?,
                pad: token("pad_token_id")?,
                max_positions,
                beams: either("num_beams").as_u64().unwrap_or(1).clamp(1, 64) as usize,
                max_length: (either("max_length").as_u64().unwrap_or(512).max(2) as usize).min(max_positions),
                length_penalty: either("length_penalty").as_f64().unwrap_or(1.0) as f32,
            },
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

impl Reader {
    fn linear(&self, name: &str, input: usize, output: usize) -> Result<Linear, Error> {
        Ok(Linear {
            weight: self.matrix(&format!("{name}.weight"), &[output, input])?,
            bias: self.take(&format!("{name}.bias"), &[output])?,
        })
    }

    fn norm(&self, name: &str, size: usize) -> Result<Norm, Error> {
        Ok(Norm {
            weight: self.take(&format!("{name}.weight"), &[size])?,
            bias: self.take(&format!("{name}.bias"), &[size])?,
        })
    }

    fn attention(&self, name: &str, size: usize, heads: usize) -> Result<Attention, Error> {
        Ok(Attention {
            q: self.linear(&format!("{name}.q_proj"), size, size)?,
            k: self.linear(&format!("{name}.k_proj"), size, size)?,
            v: self.linear(&format!("{name}.v_proj"), size, size)?,
            out: self.linear(&format!("{name}.out_proj"), size, size)?,
            norm: self.norm(&format!("{name}_layer_norm"), size)?,
            heads,
        })
    }

    fn feed_forward(&self, name: &str, c: &Config) -> Result<FeedForward, Error> {
        let hidden = self.weights.info(&format!("{name}.fc1.weight")).map_or(0, |i| i.shape[0]);
        Ok(FeedForward {
            fc1: self.linear(&format!("{name}.fc1"), c.size, hidden)?,
            fc2: self.linear(&format!("{name}.fc2"), hidden, c.size)?,
            norm: self.norm(&format!("{name}.final_layer_norm"), c.size)?,
            activation: c.activation,
        })
    }
}

struct Linear {
    weight: Matrix,
    bias: Tensor,
}

impl Linear {
    fn forward(&self, x: &Tensor) -> Tensor {
        &self.weight.product(x) + &self.bias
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
    output: Weight,
    output_bias: Tensor,
    positions: Tensor,
    encoder: Vec<(Attention, FeedForward)>,
    decoder: Vec<DecoderLayer>,
}

impl Marian {
    /// Reads `config.json` and the weights of a directory, in any format that forja opens, to the
    /// device and in the types of `setup`.
    pub fn load(dir: &Path, setup: &Setup) -> Result<Marian, Error> {
        let config = Config::read(dir)?;
        let device = &setup.device;
        let (size, vocabulary) = (config.size, config.vocabulary);
        // Whole blocks, for the search, with tokens that nothing can choose.
        let padded = vocabulary.next_multiple_of(BLOCK);
        let (table, head) = ("model.shared.weight", "lm_head.weight");
        let open = |recipe: Recipe| -> Result<Reader, Error> {
            let pad = move |t: Tensor| match t.shape() {
                &[rows, _] if rows == vocabulary => t.pad(&[(0, padded - vocabulary), (0, 0)]),
                _ => t,
            };
            let remap = Remap::new().map("^(model\\.shared|lm_head)\\.weight$", pad)?;
            Ok(Reader { weights: Weights::open(dir)?.to(device).recipe(recipe).remap(remap)? })
        };
        // The files have `F16`, which is slower to multiply by.
        let full = |recipe: Recipe| recipe.float(DType::F32);
        let w = open(if setup.compute == DType::F32 { full(setup.recipe.clone())? } else { setup.recipe.clone() })?;
        let mut bias = w.take("final_logits_bias", &[1, vocabulary])?.to_vec();
        // Not an infinity: WebGPU may assume that there are none.
        config.banned.iter().for_each(|&id| bias[id as usize] = -1e9);
        bias.resize(padded, -1e9);
        let output_bias = Tensor::from_vec(bias, &[1, padded], device);
        // The table is the same tensor for the source, the translation and the output, unless there
        // is a separate one for the latter.
        let shape = [padded, size];
        let output = w.weights.weight(if w.weights.contains(head) { head } else { table })?;
        w.check("the output matrix", &output.shape(), &shape)?;
        let embedding = match &output {
            Weight::Tensor(t) if t.dtype().is_float() && !w.weights.contains(head) => t.clone(),
            // Rows that are only looked up are not worth rounding.
            _ => open(Recipe::new())?.weights.tensor(table)?,
        };
        w.check(table, embedding.shape(), &shape)?;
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
        let positions = Tensor::from_vec(
            sinusoids(config.settings.max_positions, size),
            &[config.settings.max_positions, size],
            device,
        );
        Ok(Marian { config, embedding, output, output_bias, positions, encoder, decoder })
    }

    fn device(&self) -> &Device {
        self.embedding.device()
    }

    /// `[batch, time, size]` for `ids` of `batch` rows, the first at position `start`.
    fn embed(&self, ids: &[u32], batch: usize, start: usize) -> Tensor {
        let time = ids.len() / batch;
        let x = self.embedding.select(ids).to_dtype(DType::F32).reshape(&[batch, time, self.config.size]);
        &(&x * self.config.embedding_scale) + &self.positions.narrow(0, start, time)
    }
}

impl Seq2Seq for Marian {
    fn settings(&self) -> &Settings {
        &self.config.settings
    }

    fn encode(&self, sentences: &[&[u32]]) -> State {
        let (ids, time, mask) = pad(sentences, self.config.settings.pad, self.device());
        assert!(time > 0 && time <= self.config.settings.max_positions, "sentence of {time} tokens");
        let mut x = self.embed(&ids, sentences.len(), 0);
        for (attention, feed) in &self.encoder {
            let (k, v) = attention.keys(&x);
            x = feed.forward(&attention.forward(&x, (&k, &v), mask.as_ref()));
        }
        State::new(self.decoder.iter().map(|l| l.cross.keys(&x)).collect(), mask)
    }

    fn step(&self, tokens: &[u32], state: &mut State) -> Tensor {
        let (rows, size) = (tokens.len(), self.config.size);
        let sentences = state.cross[0].0.shape()[0];
        let mut x = self.embed(tokens, rows, state.time);
        for (i, layer) in self.decoder.iter().enumerate() {
            let (k, v) = state.extend(i, layer.own.keys(&x));
            x = layer.own.forward(&x, (&k, &v), None);
            // The beams of a sentence look at the same source: they are the queries of one product.
            x = x.reshape(&[sentences, rows / sentences, size]);
            let (ck, cv) = &state.cross[i];
            x = layer.cross.forward(&x, (ck, cv), state.mask.as_ref());
            x = layer.feed.forward(&x).reshape(&[rows, 1, size]);
        }
        state.time += 1;
        &self.output.product(&x.reshape(&[rows, size])) + &self.output_bias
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
