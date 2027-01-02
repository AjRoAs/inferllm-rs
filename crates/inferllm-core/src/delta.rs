//! The linear attention of Qwen3.5, Gated DeltaNet: instead of the keys and values of every
//! position, each head keeps a matrix that every token corrects ([`Tensor::gated_delta`]). What it
//! costs does not grow with the text, but a sequence cannot go back to an earlier position.

use crate::model::{Linear, Reader};
use forja::{DType, Device, Error, Result, Tensor};

/// Sizes that all the layers share.
#[derive(Clone, Copy, Debug)]
pub struct DeltaShape {
    pub heads: usize,
    /// Of the keys and queries: each one is for as many heads, those with the same remainder.
    pub keys: usize,
    /// Values of a query and of a key, and of a value.
    pub key: usize,
    pub value: usize,
    /// Tokens that the convolution sees.
    pub kernel: usize,
}

#[derive(Clone)]
pub(crate) struct DeltaNet {
    pub qkv: Linear,
    pub gate: Linear,
    /// How much of the memory each head keeps, and how much a token corrects it.
    pub alpha: Linear,
    pub beta: Linear,
    pub out: Linear,
    /// The weights `[1, channels]` of each token that the convolution sees, the oldest first.
    conv: Vec<Tensor>,
    /// Added to `alpha`, and what multiplies its softplus: `-exp(A_log)`.
    dt: Tensor,
    a: Tensor,
    norm: Tensor,
    /// `1 / sqrt(key)` for each value of a key.
    unit: Tensor,
}

/// What a layer remembers of a sequence.
#[derive(Clone, Default)]
pub(crate) struct DeltaState {
    /// The last `kernel - 1` inputs of the convolution, and the matrices of the heads.
    pub before: Option<(Tensor, Tensor)>,
    /// The same in the order of `dory/kernels.c`, for the layers that go through it.
    pub kept: Option<Tensor>,
}

impl DeltaState {
    pub fn tensors(&mut self) -> impl Iterator<Item = &mut Tensor> {
        self.before.iter_mut().flat_map(|(a, b)| [a, b]).chain(&mut self.kept)
    }
    pub fn to_device(&self, device: &Device) -> DeltaState {
        let mut new = self.clone();
        new.tensors().for_each(|t| *t = t.to_device(device));
        new
    }
}

/// The convolution of layer `i`, which sees each channel alone: the weights `[1, channels]` of each
/// token, the oldest first.
pub(crate) fn taps(w: &Reader, i: usize, channels: usize, kernel: usize) -> Result<Vec<Tensor>> {
    let name = format!("blk.{i}.ssm_conv1d.weight");
    let conv = w.tensor(&name)?.to_dtype(DType::F32);
    if conv.shape() != [channels, kernel] {
        let got = conv.shape();
        return Err(Error::Format(format!("{name} is {got:?}, expected [{channels}, {kernel}]")));
    }
    Ok((0..kernel).map(|t| conv.narrow(1, t, 1).reshape(&[1, channels])).collect())
}

/// What the convolution gives for the last `t` tokens of `seen`.
pub(crate) fn convolve(conv: &[Tensor], seen: &Tensor, t: usize) -> Tensor {
    let each = conv.iter().enumerate().map(|(i, w)| &seen.narrow(0, i, t) * w);
    each.reduce(|a, b| &a + &b).expect("a convolution sees at least a token")
}

impl DeltaNet {
    pub fn load(w: &Reader, i: usize, c: &DeltaShape) -> Result<DeltaNet> {
        let linear = |s: &str| Linear::load(w, i, s);
        let vector = |s: &str, len: usize| -> Result<Tensor> {
            let name = format!("blk.{i}.{s}");
            let t = w.tensor(&name)?.to_dtype(DType::F32);
            match t.shape() == [len] {
                true => Ok(t),
                false => Err(Error::Format(format!(
                    "{name} is {:?}, expected [{len}]",
                    t.shape()
                ))),
            }
        };
        let norm = vector("ssm_norm.weight", c.value)?;
        Ok(DeltaNet {
            qkv: linear("attn_qkv")?,
            gate: linear("attn_gate")?,
            alpha: linear("ssm_alpha")?,
            beta: linear("ssm_beta")?,
            out: linear("ssm_out")?,
            conv: taps(w, i, 2 * c.keys * c.key + c.heads * c.value, c.kernel)?,
            dt: vector("ssm_dt.bias", c.heads)?,
            a: vector("ssm_a", c.heads)?,
            unit: Tensor::full(1.0 / (c.key as f32).sqrt(), &[c.key], norm.device()),
            norm,
        })
    }

    /// What it has besides its matrices.
    pub fn tensors(&mut self) -> impl Iterator<Item = &mut Tensor> {
        let others = [&mut self.dt, &mut self.a, &mut self.norm, &mut self.unit];
        self.conv.iter_mut().chain(others)
    }

    /// `h` is `[time, embedding]`.
    pub fn forward(&self, h: &Tensor, c: &DeltaShape, eps: f32, state: &mut DeltaState) -> Tensor {
        let t = h.shape()[0];
        let x = self.qkv.forward(h).to_dtype(DType::F32);
        let channels = x.shape()[1];
        let (tail, memory) = match state.before.take() {
            Some((tail, memory)) => (tail, Some(memory)),
            None => (Tensor::zeros(&[c.kernel - 1, channels], x.device()), None),
        };
        let seen = Tensor::cat(&[&tail, &x], 0);
        let mixed = convolve(&self.conv, &seen, t).silu();

        // `[heads, time, ...]`, as if the heads were sequences.
        let part = |from: usize, heads: usize, size: usize| {
            mixed
                .narrow(1, from, heads * size)
                .reshape(&[t, heads, size])
                .permute(&[1, 0, 2])
        };
        let keys = c.keys * c.key;
        // `x / sqrt(sum(x^2) + 1e-6)`, whatever the epsilon of the other normalizations is.
        let unit = |x: Tensor| x.rms_norm(&self.unit, 1e-6 / c.key as f32);
        let (q, k, v) = (
            unit(part(0, c.keys, c.key)),
            unit(part(keys, c.keys, c.key)),
            part(2 * keys, c.heads, c.value),
        );
        let q = &q * (1.0 / (c.key as f32).sqrt());
        let [q, k] = [q, k].map(|x| match c.heads / c.keys {
            1 => x,
            each => Tensor::cat(&vec![&x; each], 0),
        });
        let alpha = &self.alpha.forward(h).to_dtype(DType::F32) + &self.dt;
        let decay = (&alpha.softplus() * &self.a).exp().transpose(0, 1);
        let gain = self
            .beta
            .forward(h)
            .to_dtype(DType::F32)
            .sigmoid()
            .transpose(0, 1);
        let [y, memory] = Tensor::gated_delta([&q, &k, &v], [&decay, &gain], memory.as_ref());
        state.before = Some((seen.narrow(0, t, c.kernel - 1), memory));

        let z = self.gate.forward(h).to_dtype(DType::F32).silu();
        let y = y
            .rms_norm(&self.norm, eps)
            .permute(&[1, 0, 2])
            .reshape(&[t, c.heads * c.value]);
        self.out.forward(&(&y * &z))
    }
}
