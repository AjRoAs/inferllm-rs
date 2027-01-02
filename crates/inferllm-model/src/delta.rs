//! The linear attention of Qwen3.5, Gated DeltaNet: instead of the keys and values of every
//! position, each head keeps a matrix that every token corrects ([`Tensor::gated_delta`]). What it
//! costs does not grow with the text, but a sequence cannot go back to an earlier position.

use crate::model::{Linear, Reader};
use crate::sparse::Index;
use forja::{DType, Device, Error, Result, Tensor};

/// Sizes that all the layers share.
#[derive(Clone, Copy, Debug)]
pub struct DeltaShape {
    pub heads: usize,
    /// Of the keys and queries: each one is for as many heads.
    pub keys: usize,
    /// Whether the heads of a key go together. Otherwise they are those with the same remainder.
    pub grouped: bool,
    /// Values of a query and of a key, and of a value.
    pub key: usize,
    pub value: usize,
    /// Tokens that the convolution sees.
    pub kernel: usize,
    /// The gate of what it gives is a sigmoid, and not SiLU (Qwen4).
    pub sigmoid: bool,
}

#[derive(Clone)]
pub(crate) struct DeltaNet {
    pub qkv: Linear,
    /// Without it, `qkv` gives for each key its query, itself, its values and their gates.
    pub gate: Option<Linear>,
    /// How much a token corrects the memory of each head, and how much of it stays. Without `alpha`, `beta` gives for each
    /// key the ones of its heads and then the others.
    pub beta: Linear,
    pub alpha: Option<Linear>,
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
    /// What the convolution of [`crate::engram`] saw last, and the last tokens, which stay on the host.
    pub taken: Option<Tensor>,
    pub words: Option<Tensor>,
    /// Of the layers with sparse attention instead.
    pub index: Index,
}

impl DeltaState {
    /// Those whose shape does not depend on the length of the text: all but the keys of `index`.
    pub fn tensors(&mut self) -> impl Iterator<Item = &mut Tensor> {
        let others = [&mut self.kept, &mut self.taken, &mut self.words, &mut self.index.rest];
        self.before.iter_mut().flat_map(|(a, b)| [a, b]).chain(others.into_iter().flatten())
    }
    pub fn to_device(&self, device: &Device) -> DeltaState {
        let mut new = self.clone();
        new.tensors().for_each(|t| *t = t.to_device(device));
        new.index.keys = self.index.keys.to_device(device);
        new
    }
}

/// A convolution that sees each channel alone: the weights `[1, channels]` of each
/// token, the oldest first.
pub(crate) fn taps(w: &Reader, name: &str, channels: usize, kernel: usize) -> Result<Vec<Tensor>> {
    let conv = w.tensor(name)?.to_dtype(DType::F32);
    if conv.shape() != [channels, kernel] {
        let got = conv.shape();
        return Err(Error::Format(format!("{name} is {got:?}, expected [{channels}, {kernel}]")));
    }
    Ok((0..kernel).map(|t| conv.narrow(1, t, 1).reshape(&[1, channels])).collect())
}

/// What the convolution gives for the last `t` tokens of `seen`, of which it looks at one of every `apart`.
pub(crate) fn convolve(conv: &[Tensor], seen: &Tensor, t: usize, apart: usize) -> Tensor {
    let each = conv.iter().enumerate().map(|(i, w)| &seen.narrow(0, i * apart, t) * w);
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
        let has = |s: &str| w.contains(&format!("blk.{i}.{s}.weight"));
        let (qkv, gate) = if has("ssm_in") {
            (linear("ssm_in")?, None)
        } else if has("attn_qkv_gate") {
            let values = c.heads * c.value;
            let [qkv, gate] = Linear::split(w, i, "attn_qkv_gate", [("attn_qkv", 2 * c.keys * c.key + values), ("attn_gate", values)])?;
            (qkv, Some(gate))
        } else {
            (linear("attn_qkv")?, Some(linear("attn_gate")?))
        };
        let (beta, alpha) = if has("ssm_ba") {
            (linear("ssm_ba")?, None)
        } else if has("ssm_beta_alpha") {
            let [beta, alpha] = Linear::split(w, i, "ssm_beta_alpha", [("ssm_beta", c.heads), ("ssm_alpha", c.heads)])?;
            (beta, Some(alpha))
        } else {
            (linear("ssm_beta")?, Some(linear("ssm_alpha")?))
        };
        Ok(DeltaNet {
            qkv,
            gate,
            beta,
            alpha,
            out: linear("ssm_out")?,
            conv: taps(w, &format!("blk.{i}.ssm_conv1d.weight"), 2 * c.keys * c.key + c.heads * c.value, c.kernel)?,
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
        // `size` columns of each key, all of them together.
        let of_keys = |x: &Tensor, from: usize, size: usize| {
            x.reshape(&[t, c.keys, x.shape()[1] / c.keys]).narrow(2, from, size).reshape(&[t, c.keys * size])
        };
        let (each, x) = (c.heads / c.keys, self.qkv.forward(h).to_dtype(DType::F32));
        let (x, z) = match &self.gate {
            Some(gate) => (x, gate.forward(h).to_dtype(DType::F32)),
            None => {
                let values = each * c.value;
                let parts = [(0, c.key), (c.key, c.key), (2 * c.key, values)].map(|(from, size)| of_keys(&x, from, size));
                (Tensor::cat(&parts.each_ref(), 1), of_keys(&x, 2 * c.key + values, values))
            }
        };
        let channels = x.shape()[1];
        let (tail, memory) = match state.before.take() {
            Some((tail, memory)) => (tail, Some(memory)),
            None => (Tensor::zeros(&[c.kernel - 1, channels], x.device()), None),
        };
        let seen = Tensor::cat(&[&tail, &x], 0);
        let mixed = convolve(&self.conv, &seen, t, 1).silu();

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
        let [q, k] = [q, k].map(|x| match each {
            1 => x,
            _ if c.grouped => x.repeat_interleave(each, 0),
            _ => Tensor::cat(&vec![&x; each], 0),
        });
        let beta = self.beta.forward(h).to_dtype(DType::F32);
        let (beta, alpha) = match &self.alpha {
            Some(alpha) => (beta, alpha.forward(h).to_dtype(DType::F32)),
            None => (of_keys(&beta, 0, each), of_keys(&beta, each, each)),
        };
        let alpha = &alpha + &self.dt;
        let decay = (&alpha.softplus() * &self.a).exp().transpose(0, 1);
        let gain = beta.sigmoid().transpose(0, 1);
        let [y, memory] = Tensor::gated_delta([&q, &k, &v], [&decay, &gain], memory.as_ref());
        state.before = Some((seen.narrow(0, t, c.kernel - 1), memory));

        let y = y
            .rms_norm(&self.norm, eps)
            .permute(&[1, 0, 2])
            .reshape(&[t, c.heads * c.value]);
        self.out.forward(&(&y * &if c.sigmoid { z.sigmoid() } else { z.silu() }))
    }
}
