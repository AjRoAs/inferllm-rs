//! The layers of RWKV 7, built on [`Tensor::wkv7`]: its time mix in the place of attention, and its channel mix in that
//! of the feed-forward layer. Each one has its norm, and adds to the state by itself.

use crate::mamba::MambaState;
use crate::model::{Linear, Reader};
use forja::nn::{group_norm_scaled, layer_norm_scaled};
use forja::{DType, Error, Result, Tensor};

/// Sizes shared by all RWKV 7 layers of a model.
#[derive(Clone, Copy, Debug)]
pub struct Rwkv7Shape {
    pub embd: usize,
    /// Values of each head.
    pub head_dim: usize,
    pub layers: usize,
    /// Of the norms, but for that of the heads.
    pub eps: f32,
}

/// What the published models divide the output of each head with, whatever the other norms have.
const HEADS_EPS: f32 = 64e-5;

#[derive(Clone)]
pub(crate) struct Rwkv7Layer {
    shape: Rwkv7Shape,
    /// Whether it is the last one.
    last: bool,
    pub receptance: Linear,
    pub key: Linear,
    pub value: Linear,
    pub output: Linear,
    /// Of the decay, the learning rate and the gate: a product of two matrices of a low rank.
    pub decay: [Linear; 2],
    pub rate: [Linear; 2],
    pub gate: [Linear; 2],
    /// How much of the value is that of the first layer, which does not have it.
    pub from_first: Option<[Linear; 2]>,
    pub channel_key: Linear,
    pub channel_value: Linear,
    /// The rest, as [`Rwkv7Layer::load`] has them.
    pub rest: Vec<Tensor>,
}

/// The places of `rest`.
const ATTN_NORM: usize = 0;
const CHANNEL_NORM: usize = 2;
const HEADS_NORM: usize = 4;
const LERP: usize = 6;
const CHANNEL_LERP: usize = 7;
const DECAY: usize = 8;
const RATE: usize = 9;
const ERASED: usize = 10;
const SCALED: usize = 11;
const OWN: usize = 12;
/// In the first layer, the norm of the embeddings; in the others, what is added to `from_first`.
const FIRST: usize = 13;

impl Rwkv7Layer {
    pub fn load(w: &Reader, i: usize, c: &Rwkv7Shape) -> Result<Rwkv7Layer> {
        let linear = |s: &str| Linear::load(w, i, s);
        let pair = |s: &str| Ok::<_, Error>([linear(&format!("time_mix_{s}1"))?, linear(&format!("time_mix_{s}2"))?]);
        let output = linear("time_mix_output")?;
        let device = output.weight.device().clone();
        let sized = |name: String, shape: &[usize]| {
            // The norm of the embeddings is where they are, which may not be where the layer is.
            let t = w.tensor_on(&name, &device)?;
            match t.len() == shape.iter().product::<usize>() {
                true => Ok(t.to_dtype(DType::F32).reshape(shape)),
                false => Err(Error::Format(format!("{name} is {:?}, expected {shape:?}", t.shape()))),
            }
        };
        let embd = c.embd;
        let mut rest = Vec::new();
        for (name, shape) in [
            ("attn_norm.weight", &[embd][..]),
            ("attn_norm.bias", &[embd]),
            ("attn_norm_2.weight", &[embd]),
            ("attn_norm_2.bias", &[embd]),
            ("time_mix_ln.weight", &[embd]),
            ("time_mix_ln.bias", &[embd]),
            ("time_mix_lerp_fused.weight", &[6, embd]),
            ("channel_mix_lerp_k.weight", &[1, embd]),
            ("time_mix_w0.weight", &[1, embd]),
            ("time_mix_a0.weight", &[1, embd]),
            ("time_mix_k_k.weight", &[1, embd]),
            ("time_mix_k_a.weight", &[1, embd]),
            ("time_mix_r_k.weight", &[embd / c.head_dim, c.head_dim]),
        ] {
            rest.push(sized(format!("blk.{i}.{name}"), shape)?);
        }
        let from_first = if i == 0 {
            for end in ["weight", "bias"] {
                rest.push(sized(format!("token_embd_norm.{end}"), &[embd])?);
            }
            // The files have them, and nobody uses them.
            (0..3).for_each(|n| w.skip(&format!("blk.0.time_mix_v{n}.weight")));
            None
        } else {
            rest.push(sized(format!("blk.{i}.time_mix_v0.weight"), &[1, embd])?);
            Some(pair("v")?)
        };
        Ok(Rwkv7Layer {
            shape: *c,
            last: i + 1 == c.layers,
            receptance: linear("time_mix_receptance")?,
            key: linear("time_mix_key")?,
            value: linear("time_mix_value")?,
            output,
            decay: pair("w")?,
            rate: pair("a")?,
            gate: pair("g")?,
            from_first,
            channel_key: linear("channel_mix_key")?,
            channel_value: linear("channel_mix_value")?,
            rest,
        })
    }

    fn norm(&self, x: &Tensor, at: usize) -> Tensor {
        layer_norm_scaled(x, self.shape.eps, &self.rest[at], Some(&self.rest[at + 1]))
    }

    /// The state after the layer of `x`, `[time, embd]`. Between the layers it has, after those of the state, the `embd`
    /// values of the first one, which all the others use: so they go wherever the state goes. Before the first layer and
    /// after the last one there are none.
    pub fn forward(&self, x: &Tensor, state: &mut MambaState) -> Tensor {
        let (t, embd, hd) = (x.shape()[0], self.shape.embd, self.shape.head_dim);
        let heads = embd / hd;
        let rest = |at: usize| &self.rest[at];
        let product = |l: &Linear, x: &Tensor| l.forward(x).to_dtype(DType::F32);
        let split = |x: &Tensor| x.reshape(&[1, t, heads, hd]);
        let first = self.from_first.as_ref().map(|_| x.narrow(1, embd, embd));
        let x = x.narrow(1, 0, embd);
        let x = if self.from_first.is_none() { self.norm(&x, FIRST) } else { x };
        // What entered each mix at the position before, `[2, embd]`, and the state.
        let (before, wkv) = state.before.take().unzip();
        let before = before.unwrap_or_else(|| Tensor::zeros(&[2, embd], x.device()));
        let shifted = |h: &Tensor, mix: usize| {
            let one = before.narrow(0, mix, 1);
            if t == 1 { one } else { Tensor::cat(&[&one, &h.narrow(0, 0, t - 1)], 0) }
        };

        let h = self.norm(&x, ATTN_NORM);
        let step = &shifted(&h, 0) - &h;
        // In the order of the file: receptance, decay, key, value, learning rate and gate.
        let [x_r, x_w, x_k, x_v, x_a, x_g] = [0, 1, 2, 3, 4, 5].map(|n| &h + &(&step * &rest(LERP).narrow(0, n, 1)));
        let low = |[down, up]: &[Linear; 2], x: &Tensor| product(up, &product(down, x));
        let mut v = product(&self.value, &x_v);
        let first = match (&self.from_first, first) {
            (Some(pair), Some(first)) => {
                let part = (&low(pair, &x_v) + rest(FIRST)).sigmoid();
                v = &v + &(&(&first - &v) * &part);
                first
            }
            _ => v.clone(),
        };
        let r = split(&product(&self.receptance, &x_r));
        let w = &product(&self.decay[1], &product(&self.decay[0], &x_w).tanh()) + rest(DECAY);
        // exp(-exp(-0.5) * sigmoid(w))
        let w = w.sigmoid().mul_f64(-0.606_530_659_712_633_4).exp();
        let a = (&low(&self.rate, &x_a) + rest(RATE)).sigmoid();
        let g = product(&self.gate[1], &product(&self.gate[0], &x_g).sigmoid());
        let k = product(&self.key, &x_k);
        let erased = split(&(&k * rest(ERASED)));
        // Divided by its length, of 1e-12 or more.
        let erased = &erased / &erased.square().sum_axis(-1).maximum(1e-24).sqrt();
        let k = split(&(&k * &(&(&(&a - 1.0) * rest(SCALED)) + 1.0)));
        let (w, v, a) = (split(&w), split(&v), split(&a));
        let (y, wkv) = Tensor::wkv7(&r, &k, &v, &w, &erased.neg(), &(&erased * &a), wkv.as_ref());
        let y = group_norm_scaled(&y.reshape(&[t, embd]), heads, HEADS_EPS, rest(HEADS_NORM), rest(HEADS_NORM + 1));
        let own = &(&(&k * &r) * rest(OWN)).sum_axis(-1) * &v;
        let x = &x + &product(&self.output, &(&(&y + &own.reshape(&[t, embd])) * &g));

        let c = self.norm(&x, CHANNEL_NORM);
        let mixed = &c + &(&(&shifted(&c, 1) - &c) * rest(CHANNEL_LERP));
        let x = &x + &product(&self.channel_value, &product(&self.channel_key, &mixed).relu().square());
        state.before = Some((Tensor::cat(&[&h.narrow(0, t - 1, 1), &c.narrow(0, t - 1, 1)], 0), wkv));
        if self.last { x } else { Tensor::cat(&[&x, &first], 1) }
    }

    pub fn linears(&self) -> Vec<&Linear> {
        let some = [&self.receptance, &self.key, &self.value, &self.output, &self.channel_key, &self.channel_value];
        let low = [&self.decay, &self.rate, &self.gate].into_iter().chain(&self.from_first);
        some.into_iter().chain(low.flatten()).collect()
    }

    pub fn linears_mut(&mut self) -> Vec<&mut Linear> {
        let low = [&mut self.decay, &mut self.rate, &mut self.gate].into_iter().chain(&mut self.from_first);
        let some = [&mut self.receptance, &mut self.key, &mut self.value, &mut self.output];
        some.into_iter().chain([&mut self.channel_key, &mut self.channel_value]).chain(low.flatten()).collect()
    }
}
