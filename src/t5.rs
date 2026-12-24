//! T5 as MADLAD-400 uses it (version 1.1): RMSNorm before each block, positions as a bias on the
//! scores that depends on the distance, gated feed-forward layers and no other biases.

use crate::Error;
use crate::seq2seq::{BLOCK, ROOM, Seq2Seq, Settings, State, pad};
use crate::weights::{Matrix, Reader, json};
use forja::io::{Recipe, Remap, Weight, Weights};
use forja::nn::{AttentionOptions, attention_with};
use forja::{DType, Setup, Tensor};
use serde_json::Value;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct Config {
    pub size: usize,
    pub vocabulary: usize,
    pub encoder_layers: usize,
    pub decoder_layers: usize,
    pub heads: usize,
    pub head_size: usize,
    pub hidden: usize,
    /// Kinds of distance between two tokens, and the distance from which all are the same.
    pub buckets: usize,
    pub max_distance: usize,
    pub eps: f32,
    /// What the state is multiplied by before the output matrix.
    output_scale: Option<f32>,
    pub settings: Settings,
}

/// Longest source and translation. The positions have no limit of their own.
const MAX_POSITIONS: usize = 1024;

impl Config {
    pub fn read(dir: &Path) -> Result<Config, Error> {
        let model = json(&dir.join("config.json"))?;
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
        if model["feed_forward_proj"] != "gated-gelu" {
            return Err(Error::Model(format!("feed_forward_proj {} is not supported", model["feed_forward_proj"])));
        }
        let (size_, buckets) = (size("d_model")?, size("relative_attention_num_buckets")?);
        let max_distance = size("relative_attention_max_distance")?;
        if buckets < 4 || !buckets.is_multiple_of(4) || max_distance <= buckets / 2 {
            return Err(bad("relative_attention_num_buckets"));
        }
        let tied = model["tie_word_embeddings"].as_bool() != Some(false);
        Ok(Config {
            size: size_,
            vocabulary,
            encoder_layers: size("num_layers")?,
            decoder_layers: size("num_decoder_layers").or_else(|_| size("num_layers"))?,
            heads: size("num_heads")?,
            head_size: size("d_kv")?,
            hidden: size("d_ff")?,
            buckets,
            max_distance,
            eps: model["layer_norm_epsilon"].as_f64().unwrap_or(1e-6) as f32,
            output_scale: tied.then(|| 1.0 / (size_ as f32).sqrt()),
            settings: Settings {
                start: token("decoder_start_token_id")?,
                eos: token("eos_token_id")?,
                pad: token("pad_token_id")?,
                max_positions: MAX_POSITIONS,
                beams: either("num_beams").as_u64().unwrap_or(1).clamp(1, 64) as usize,
                max_length: either("max_length").as_u64().unwrap_or(512).clamp(2, MAX_POSITIONS as u64) as usize,
                length_penalty: either("length_penalty").as_f64().unwrap_or(1.0) as f32,
            },
        })
    }

    /// The row of the table of biases for a key `ahead` tokens after its query.
    fn bucket(&self, ahead: i64, both_sides: bool) -> usize {
        let count = if both_sides { self.buckets / 2 } else { self.buckets };
        let side = if both_sides && ahead > 0 { count } else { 0 };
        let distance = if both_sides { ahead.unsigned_abs() } else { (-ahead).max(0) as u64 } as usize;
        let exact = count / 2;
        if distance < exact {
            return side + distance;
        }
        // In 32 bits, as the reference: the edges of the buckets depend on it.
        let far = (distance as f32 / exact as f32).ln() / ((self.max_distance as f64 / exact as f64).ln() as f32);
        side + (exact + (far * (count - exact) as f32) as usize).min(count - 1)
    }

    /// The biases `[1, heads, keys, keys]` of the encoder, from a table `[buckets, heads]`.
    fn encoder_bias(&self, table: &[f32], keys: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.heads * keys * keys);
        for head in 0..self.heads {
            for q in 0..keys {
                let of = |k: usize| table[self.bucket(k as i64 - q as i64, true) * self.heads + head];
                out.extend((0..keys).map(of));
            }
        }
        out
    }

    /// Those of the token at `time` of the decoder, `[1, heads, 1, room]`, which hide the empty
    /// places before the first one.
    fn decoder_bias(&self, table: &[f32], time: usize, room: usize) -> Vec<f32> {
        let of = |head: usize, k: usize| match k + time + 1 < room {
            true => f32::NEG_INFINITY,
            false => table[self.bucket(k as i64 + 1 - room as i64, false) * self.heads + head],
        };
        (0..self.heads).flat_map(|head| (0..room).map(move |k| of(head, k))).collect()
    }
}

struct Attention {
    q: Matrix,
    k: Matrix,
    v: Matrix,
    out: Matrix,
    norm: Tensor,
}

struct FeedForward {
    gate: Matrix,
    up: Matrix,
    down: Matrix,
    norm: Tensor,
}

struct DecoderLayer {
    own: Attention,
    cross: Attention,
    feed: FeedForward,
}

pub struct T5 {
    pub config: Config,
    embedding: Tensor,
    output: Weight,
    encoder: Vec<(Attention, FeedForward)>,
    decoder: Vec<DecoderLayer>,
    encoder_norm: Tensor,
    decoder_norm: Tensor,
    encoder_bias: Vec<f32>,
    decoder_bias: Vec<f32>,
}

impl T5 {
    /// Reads `config.json` and the weights of a directory, in any format that forja opens, to the
    /// device and in the types of `setup`.
    pub fn load(dir: &Path, setup: &Setup) -> Result<T5, Error> {
        let config = Config::read(dir)?;
        let c = &config;
        if !c.vocabulary.is_multiple_of(BLOCK) {
            return Err(Error::Model(format!("a vocabulary of {} tokens is not supported", c.vocabulary)));
        }
        let open = |recipe: Recipe| -> Result<Reader, Error> {
            // The same table has a different name in each file.
            let remap = Remap::new().rename("^(shared|encoder\\.embed_tokens|decoder\\.embed_tokens)\\.", "table.")?;
            Ok(Reader { weights: Weights::open(dir)?.to(&setup.device).recipe(recipe).remap(remap)? })
        };
        let w = open(setup.recipe.clone())?;
        let inner = c.heads * c.head_size;
        let attention = |name: &str| -> Result<Attention, Error> {
            let (head, kind) = name.rsplit_once('.').expect("a layer and its kind");
            Ok(Attention {
                q: w.matrix(&format!("{head}.{kind}.q.weight"), &[inner, c.size])?,
                k: w.matrix(&format!("{head}.{kind}.k.weight"), &[inner, c.size])?,
                v: w.matrix(&format!("{head}.{kind}.v.weight"), &[inner, c.size])?,
                out: w.matrix(&format!("{head}.{kind}.o.weight"), &[c.size, inner])?,
                norm: w.take(&format!("{head}.layer_norm.weight"), &[c.size])?,
            })
        };
        let feed = |name: String| -> Result<FeedForward, Error> {
            Ok(FeedForward {
                gate: w.matrix(&format!("{name}.DenseReluDense.wi_0.weight"), &[c.hidden, c.size])?,
                up: w.matrix(&format!("{name}.DenseReluDense.wi_1.weight"), &[c.hidden, c.size])?,
                down: w.matrix(&format!("{name}.DenseReluDense.wo.weight"), &[c.size, c.hidden])?,
                norm: w.take(&format!("{name}.layer_norm.weight"), &[c.size])?,
            })
        };
        let encoder = (0..c.encoder_layers).map(|i| {
            let name = format!("encoder.block.{i}.layer");
            Ok((attention(&format!("{name}.0.SelfAttention"))?, feed(format!("{name}.1"))?))
        });
        let encoder = encoder.collect::<Result<_, Error>>()?;
        let decoder = (0..c.decoder_layers).map(|i| {
            let name = format!("decoder.block.{i}.layer");
            Ok(DecoderLayer {
                own: attention(&format!("{name}.0.SelfAttention"))?,
                cross: attention(&format!("{name}.1.EncDecAttention"))?,
                feed: feed(format!("{name}.2"))?,
            })
        });
        let decoder = decoder.collect::<Result<_, Error>>()?;
        // Read apart: a quantized table would round the biases too.
        let exact = open(Recipe::new())?;
        let bias = |side: &str| -> Result<Vec<f32>, Error> {
            let name = format!("{side}.block.0.layer.0.SelfAttention.relative_attention_bias.weight");
            Ok(exact.take(&name, &[c.buckets, c.heads])?.to_vec())
        };
        let (table, head) = ("table.weight", "lm_head.weight");
        let tied = c.output_scale.is_some();
        let shape = [c.vocabulary, c.size];
        let output = w.weights.weight(if tied { table } else { head })?;
        w.check("the output matrix", &output.shape(), &shape)?;
        // Rows that are only looked up are not worth rounding.
        let embedding = match (&output, tied, setup.recipe.clone()) {
            (Weight::Tensor(t), true, _) if t.dtype().is_float() => t.clone(),
            _ => match w.weights.weight(table)? {
                Weight::Tensor(t) if t.dtype().is_float() => t,
                _ => exact.weights.tensor(table)?,
            },
        };
        w.check(table, embedding.shape(), &shape)?;
        Ok(T5 {
            encoder,
            decoder,
            encoder_norm: w.take("encoder.final_layer_norm.weight", &[c.size])?,
            decoder_norm: w.take("decoder.final_layer_norm.weight", &[c.size])?,
            encoder_bias: bias("encoder")?,
            decoder_bias: bias("decoder")?,
            embedding,
            output,
            config,
        })
    }

    /// `[batch, time, size]` for `ids` of `batch` rows.
    fn embed(&self, ids: &[u32], batch: usize) -> Tensor {
        self.embedding.select(ids).to_dtype(DType::F32).reshape(&[batch, ids.len() / batch, self.config.size])
    }

    /// `[batch, time, heads * size]` to `[batch, heads, time, size]`.
    fn split(&self, x: &Tensor) -> Tensor {
        let &[b, t, _] = x.shape() else { unreachable!() };
        x.reshape(&[b, t, self.config.heads, self.config.head_size]).permute(&[0, 2, 1, 3])
    }

    fn keys(&self, a: &Attention, x: &Tensor) -> (Tensor, Tensor) {
        (self.split(&a.k.product(x)), self.split(&a.v.product(x)))
    }

    /// Attention of `h`, already normalized. `mask` is added to the scores.
    fn attend(&self, a: &Attention, h: &Tensor, (k, v): (&Tensor, &Tensor), mask: Option<&Tensor>) -> Tensor {
        let &[b, t, _] = h.shape() else { unreachable!() };
        // The scores are not divided by the size of a head.
        let options = AttentionOptions { scale: Some(1.0), ..AttentionOptions::default() };
        let y = attention_with(&self.split(&a.q.product(h)), k, v, mask, &options);
        a.out.product(&y.permute(&[0, 2, 1, 3]).reshape(&[b, t, self.config.heads * self.config.head_size]))
    }

    fn feed(&self, f: &FeedForward, x: &Tensor) -> Tensor {
        let h = x.rms_norm(&f.norm, self.config.eps);
        x + &f.down.product(&(&f.gate.product(&h).gelu() * &f.up.product(&h)))
    }
}

impl Seq2Seq for T5 {
    fn settings(&self) -> &Settings {
        &self.config.settings
    }

    fn encode(&self, sentences: &[&[u32]]) -> State {
        let c = &self.config;
        let device = self.embedding.device();
        let (ids, time, mask) = pad(sentences, c.settings.pad, device);
        let bias = c.encoder_bias(&self.encoder_bias, time);
        let bias = Tensor::from_vec(bias, &[1, c.heads, time, time], device);
        let hidden = mask.as_ref().map_or_else(|| bias.clone(), |m| &bias + m);
        let mut x = self.embed(&ids, sentences.len());
        for (attention, feed) in &self.encoder {
            let h = x.rms_norm(&attention.norm, c.eps);
            let (k, v) = self.keys(attention, &h);
            x = self.feed(feed, &(&x + &self.attend(attention, &h, (&k, &v), Some(&hidden))));
        }
        let x = x.rms_norm(&self.encoder_norm, c.eps);
        State::new(self.decoder.iter().map(|l| self.keys(&l.cross, &x)).collect(), mask)
    }

    fn step(&self, tokens: &[u32], state: &mut State) -> Tensor {
        let c = &self.config;
        let (rows, size) = (tokens.len(), c.size);
        let sentences = state.cross[0].0.shape()[0];
        let room = (state.time + 1).next_multiple_of(ROOM);
        let bias = c.decoder_bias(&self.decoder_bias, state.time, room);
        let bias = Tensor::from_vec(bias, &[1, c.heads, 1, room], self.embedding.device());
        let mut x = self.embed(tokens, rows);
        for (i, layer) in self.decoder.iter().enumerate() {
            let h = x.rms_norm(&layer.own.norm, c.eps);
            let (k, v) = state.extend_with_room(i, self.keys(&layer.own, &h));
            x = &x + &self.attend(&layer.own, &h, (&k, &v), Some(&bias));
            // The beams of a sentence look at the same source: they are the queries of one product.
            x = x.reshape(&[sentences, rows / sentences, size]);
            let (ck, cv) = &state.cross[i];
            let h = x.rms_norm(&layer.cross.norm, c.eps);
            x = &x + &self.attend(&layer.cross, &h, (ck, cv), state.mask.as_ref());
            x = self.feed(&layer.feed, &x).reshape(&[rows, 1, size]);
        }
        state.time += 1;
        let x = x.reshape(&[rows, size]).rms_norm(&self.decoder_norm, c.eps);
        match c.output_scale {
            Some(scale) => self.output.product(&(&x * scale)),
            None => self.output.product(&x),
        }
    }
}
