//! The layers whose state has the same size whatever the length of the text: Mamba 1 is built on
//! [`Tensor::selective_scan`] and Mamba 2 on [`Tensor::mamba2_scan`]. Those of RWKV 7 are in [`crate::rwkv`].
//!
//! Like with [`crate::delta::DeltaNet`], a sequence cannot rewind to an earlier position without starting over.

use crate::arch::Keys;
use crate::model::{Linear, Reader};
use crate::rwkv::{Rwkv7Layer, Rwkv7Shape};
use forja::io::gguf::Value;
use forja::{DType, Device, Error, Result, Tensor};

/// The layers of a model with one of these states.
#[derive(Clone, Debug)]
pub struct Recurrent {
    pub kind: RecurrentKind,
    /// Which ones are.
    pub layers: Vec<bool>,
    pub place: Place,
}

impl Recurrent {
    /// Of a model where they are `Instead`, `None` if no layer is, and how many heads the keys of the others have. GGUF
    /// says 0 heads for those without attention.
    pub(crate) fn instead(k: &Keys, kind: RecurrentKind) -> Result<(Option<Recurrent>, Option<usize>)> {
        let layers = k.int("block_count")?;
        let heads = match k.get("attention.head_count_kv") {
            Some(Value::Array(each)) => each.iter().map_while(Value::as_u64).collect(),
            Some(one) => vec![one.as_u64().unwrap_or(0); layers],
            None => Vec::new(),
        };
        let some = heads.iter().copied().find(|&n| n > 0);
        if heads.len() != layers || heads.iter().any(|&n| n > 0 && Some(n) != some) {
            return Err(Error::Format(format!("{} with {heads:?} heads for the keys is not supported", k.arch.name)));
        }
        let on: Vec<bool> = heads.iter().map(|&n| n == 0).collect();
        let recurrent = on.contains(&true).then_some(Recurrent { kind, layers: on, place: Place::Instead });
        Ok((recurrent, some.map(|n| n as usize)))
    }
}

/// Of which kind they are, with their sizes.
#[derive(Clone, Copy, Debug)]
pub enum RecurrentKind {
    Mamba(MambaShape),
    Mamba2(Mamba2Shape),
    Rwkv7(Rwkv7Shape),
    ShortConv(ShortConvShape),
}

/// Where the layers of a model have them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    /// They are all that the layer has.
    Alone,
    /// In some layers, in place of attention.
    Instead,
    /// They read the same as attention, and both results are added.
    Beside,
}

#[derive(Clone)]
pub(crate) enum RecurrentLayer {
    Mamba(Box<MambaLayer>),
    Mamba2(Box<Mamba2Layer>),
    Rwkv7(Box<Rwkv7Layer>),
    ShortConv(Box<ShortConvLayer>),
}

impl RecurrentLayer {
    pub fn load(w: &Reader, i: usize, kind: &RecurrentKind) -> Result<RecurrentLayer> {
        Ok(match kind {
            RecurrentKind::Mamba(shape) => RecurrentLayer::Mamba(Box::new(MambaLayer::load(w, i, shape)?)),
            RecurrentKind::Mamba2(shape) => RecurrentLayer::Mamba2(Box::new(Mamba2Layer::load(w, i, shape)?)),
            RecurrentKind::Rwkv7(shape) => RecurrentLayer::Rwkv7(Box::new(Rwkv7Layer::load(w, i, shape)?)),
            RecurrentKind::ShortConv(shape) => RecurrentLayer::ShortConv(Box::new(ShortConvLayer::load(w, i, shape)?)),
        })
    }

    /// Whether what it gives is the state after the layer, and not what is added to it.
    pub fn is_whole(&self) -> bool {
        matches!(self, RecurrentLayer::Rwkv7(_))
    }

    /// Runs `[time, embd]` through it, updating `state`.
    pub fn forward(&self, h: &Tensor, state: &mut MambaState) -> Tensor {
        match self {
            RecurrentLayer::Mamba(m) => m.forward(h, state),
            RecurrentLayer::Mamba2(m) => m.forward(h, state),
            RecurrentLayer::Rwkv7(m) => m.forward(h, state),
            RecurrentLayer::ShortConv(m) => m.forward(h, state),
        }
    }

    /// The matrix that gives what it returns.
    pub fn out(&self) -> &Linear {
        match self {
            RecurrentLayer::Mamba(m) => &m.out_proj,
            RecurrentLayer::Mamba2(m) => &m.out_proj,
            RecurrentLayer::Rwkv7(m) => &m.output,
            RecurrentLayer::ShortConv(m) => &m.out_proj,
        }
    }

    pub fn linears(&self) -> Vec<&Linear> {
        match self {
            RecurrentLayer::Mamba(m) => vec![&m.in_proj, &m.x_proj, &m.dt_proj, &m.out_proj],
            RecurrentLayer::Mamba2(m) => vec![&m.in_proj, &m.out_proj],
            RecurrentLayer::Rwkv7(m) => m.linears(),
            RecurrentLayer::ShortConv(m) => vec![&m.in_proj, &m.out_proj],
        }
    }

    pub fn linears_mut(&mut self) -> Vec<&mut Linear> {
        match self {
            RecurrentLayer::Mamba(m) => vec![&mut m.in_proj, &mut m.x_proj, &mut m.dt_proj, &mut m.out_proj],
            RecurrentLayer::Mamba2(m) => vec![&mut m.in_proj, &mut m.out_proj],
            RecurrentLayer::Rwkv7(m) => m.linears_mut(),
            RecurrentLayer::ShortConv(m) => vec![&mut m.in_proj, &mut m.out_proj],
        }
    }

    /// What it has besides its matrices.
    pub fn tensors(&mut self) -> Vec<&mut Tensor> {
        match self {
            RecurrentLayer::Mamba(m) => [&mut m.conv, &mut m.a, &mut m.d].into_iter().chain(&mut m.conv_bias).chain(&mut m.norms).collect(),
            RecurrentLayer::Mamba2(m) => {
                let some = [&mut m.conv, &mut m.dt_bias, &mut m.a, &mut m.d].into_iter();
                some.chain(&mut m.conv_bias).chain(&mut m.norm).collect()
            }
            RecurrentLayer::Rwkv7(m) => m.rest.iter_mut().collect(),
            RecurrentLayer::ShortConv(m) => vec![&mut m.conv],
        }
    }
}

/// Sizes shared by all Mamba layers of a model.
#[derive(Clone, Copy, Debug)]
pub struct MambaShape {
    pub inner: usize,
    pub state: usize,
    pub conv: usize,
    pub dt_rank: usize,
    /// In Jamba, the epsilon of the norms of the step, of what enters the state and of what leaves it.
    pub norms: Option<f32>,
}

/// Those of all the Mamba 2 layers.
#[derive(Clone, Copy, Debug)]
pub struct Mamba2Shape {
    pub inner: usize,
    pub state: usize,
    pub conv: usize,
    pub heads: usize,
    /// Of heads that share what enters their state and what leaves it.
    pub groups: usize,
    /// Of the norm of each group.
    pub eps: f32,
    /// Whether every model has that norm.
    pub normed: bool,
}

#[derive(Clone)]
pub(crate) struct MambaLayer {
    shape: MambaShape,
    pub in_proj: Linear,
    pub x_proj: Linear,
    pub dt_proj: Linear,
    pub out_proj: Linear,
    /// Depthwise causal conv weights `[conv, inner]`, those of the oldest input first.
    conv: Tensor,
    conv_bias: Option<Tensor>,
    /// `-exp(A_log)` of shape `[inner, state]`.
    a: Tensor,
    /// Skip connection `D` of shape `[inner]`.
    d: Tensor,
    /// Those of [`MambaShape::norms`].
    norms: Vec<Tensor>,
}

/// Recurrent state carried for one sequence in one layer.
#[derive(Clone, Default)]
pub(crate) struct MambaState {
    /// Last `conv - 1` inputs of the depthwise convolution (`[conv - 1, channels]`) and the SSM hidden state
    /// (`[1, inner, state]`, or `[1, heads, inner / heads, state]` in Mamba 2). Of RWKV 7, the last input of its two
    /// mixes (`[2, embd]`) and the state of the heads (`[1, heads, head_dim, head_dim]`). A short convolution has only the
    /// first one, and one value that nobody reads.
    pub before: Option<(Tensor, Tensor)>,
}

impl MambaState {
    pub fn tensors(&mut self) -> impl Iterator<Item = &mut Tensor> {
        self.before.iter_mut().flat_map(|(a, b)| [a, b])
    }
    pub fn to_device(&self, device: &Device) -> MambaState {
        let mut new = self.clone();
        new.tensors().for_each(|t| *t = t.to_device(device));
        new
    }
}

/// The depthwise convolution of layer `i`, `[taps, channels]` with those of the oldest input first, and its bias.
fn convolution(w: &Reader, i: usize, name: &str, channels: usize, taps: usize) -> Result<(Tensor, Option<Tensor>)> {
    let bias = w.find(&format!("blk.{i}.{name}.bias"))?;
    let name = format!("blk.{i}.{name}.weight");
    let conv = w.tensor(&name)?.to_dtype(DType::F32);
    if conv.shape() != [channels, 1, taps] && conv.shape() != [channels, taps] {
        return Err(Error::Format(format!("{name} is {:?}, expected [{channels}, {taps}]", conv.shape())));
    }
    let bias = bias.map(|t| t.to_dtype(DType::F32).reshape(&[1, channels]));
    Ok((conv.reshape(&[channels, taps]).transpose(0, 1), bias))
}

/// That convolution of `x` `[time, channels]` after `tail`, and the tail for what comes next.
fn convolve(x: &Tensor, conv: &Tensor, bias: Option<&Tensor>, tail: Option<Tensor>) -> (Tensor, Tensor) {
    let (t, channels, taps) = (x.shape()[0], x.shape()[1], conv.shape()[0]);
    let keep = taps - 1;
    let tail = tail.unwrap_or_else(|| Tensor::zeros(&[keep, channels], x.device()));
    let seen = if keep > 0 { Tensor::cat(&[&tail, x], 0) } else { x.clone() };
    let mut mixed = if t == 1 {
        (&seen * conv).sum_axis(0).reshape(&[1, channels])
    } else {
        let tap = |k: usize| &seen.narrow(0, k, t) * &conv.narrow(0, k, 1);
        (0..taps).map(tap).reduce(|a, b| &a + &b).expect("conv kernel >= 1")
    };
    if let Some(bias) = bias {
        mixed = &mixed + bias;
    }
    let next = if keep > 0 { seen.narrow(0, t, keep) } else { Tensor::zeros(&[0, channels], x.device()) };
    (mixed, next)
}

/// Sizes of the short convolutions of LFM2.
#[derive(Clone, Copy, Debug)]
pub struct ShortConvShape {
    pub channels: usize,
    /// Tokens that it sees.
    pub taps: usize,
}

#[derive(Clone)]
pub(crate) struct ShortConvLayer {
    /// What multiplies the input before the convolution, what multiplies its result, and the input.
    in_proj: Linear,
    out_proj: Linear,
    /// `[taps, channels]`, those of the oldest input first.
    conv: Tensor,
}

impl ShortConvLayer {
    fn load(w: &Reader, i: usize, c: &ShortConvShape) -> Result<ShortConvLayer> {
        if c.taps == 0 {
            return Err(Error::Format("a convolution that sees no token".into()));
        }
        let (conv, _) = convolution(w, i, "shortconv.conv", c.channels, c.taps)?;
        let linear = |s: &str| Linear::load(w, i, s);
        Ok(ShortConvLayer { in_proj: linear("shortconv.in_proj")?, out_proj: linear("shortconv.out_proj")?, conv })
    }

    fn forward(&self, h: &Tensor, state: &mut MambaState) -> Tensor {
        let all = self.in_proj.forward(h).to_dtype(DType::F32);
        let channels = self.conv.shape()[1];
        let [before, after, x] = [0, 1, 2].map(|part| all.narrow(1, part * channels, channels));
        let (tail, none) = state.before.take().unzip();
        let (mixed, tail) = convolve(&(&before * &x), &self.conv, None, tail);
        state.before = Some((tail, none.unwrap_or_else(|| Tensor::zeros(&[1], h.device()))));
        self.out_proj.forward(&(&after * &mixed))
    }
}

impl MambaLayer {
    fn load(w: &Reader, i: usize, c: &MambaShape) -> Result<MambaLayer> {
        let linear = |s: &str| Linear::load(w, i, s);
        let p = |s: &str| format!("blk.{i}.{s}");
        let (conv, conv_bias) = convolution(w, i, "ssm_conv1d", c.inner, c.conv)?;
        let a_name = p("ssm_a");
        let a = w.tensor(&a_name)?.to_dtype(DType::F32);
        if a.shape() != [c.inner, c.state] {
            return Err(Error::Format(format!(
                "{a_name} is {:?}, expected [{}, {}]",
                a.shape(),
                c.inner,
                c.state
            )));
        }
        let d_name = p("ssm_d");
        let d = w.tensor(&d_name)?.to_dtype(DType::F32);
        if d.shape() != [c.inner] {
            return Err(Error::Format(format!(
                "{d_name} is {:?}, expected [{}]",
                d.shape(),
                c.inner
            )));
        }
        let norm = |(name, size): (&str, usize)| {
            let name = p(&format!("ssm_{name}_norm.weight"));
            match w.tensor(&name)? {
                t if t.shape() == [size] => Ok(t.to_dtype(DType::F32)),
                t => Err(Error::Format(format!("{name} is {:?}, expected [{size}]", t.shape()))),
            }
        };
        let sizes = [("dt", c.dt_rank), ("b", c.state), ("c", c.state)];
        let norms = if c.norms.is_some() { sizes.into_iter().map(norm).collect::<Result<_>>()? } else { Vec::new() };
        Ok(MambaLayer {
            norms,
            shape: *c,
            in_proj: linear("ssm_in")?,
            x_proj: linear("ssm_x")?,
            dt_proj: linear("ssm_dt")?,
            out_proj: linear("ssm_out")?,
            conv,
            conv_bias,
            a,
            d,
        })
    }

    fn forward(&self, h: &Tensor, state: &mut MambaState) -> Tensor {
        let (t, c) = (h.shape()[0], &self.shape);
        let xz = self.in_proj.forward(h).to_dtype(DType::F32);
        let x = xz.narrow(1, 0, c.inner);
        let z = xz.narrow(1, c.inner, c.inner);

        let (tail, prev_ssm) = state.before.take().unzip();
        let (mixed, next_tail) = convolve(&x, &self.conv, self.conv_bias.as_ref(), tail);
        let x_act = mixed.silu();

        let dbl = self.x_proj.forward(&x_act).to_dtype(DType::F32);
        let parts = [(0, c.dt_rank), (c.dt_rank, c.state), (c.dt_rank + c.state, c.state)];
        let mut parts = parts.map(|(start, len)| dbl.narrow(1, start, len));
        if let Some(eps) = c.norms {
            parts.iter_mut().zip(&self.norms).for_each(|(x, norm)| *x = x.rms_norm(norm, eps));
        }
        let [dt_raw, b, c_t] = parts;
        let delta = self.dt_proj.forward(&dt_raw).to_dtype(DType::F32).softplus();

        let (y, next_ssm) = Tensor::selective_scan(
            &x_act.unsqueeze(0),
            &delta.unsqueeze(0),
            &self.a,
            &b.unsqueeze(0),
            &c_t.unsqueeze(0),
            Some(&self.d),
            Some(&z.unsqueeze(0)),
            prev_ssm.as_ref(),
        );
        state.before = Some((next_tail, next_ssm));
        self.out_proj.forward(&y.reshape(&[t, c.inner]))
    }
}

/// Positions that the scan of Mamba 2 computes at once: about as many as a state has values, where the products that
/// put them together cost the same as the state.
const CHUNK: usize = 128;

#[derive(Clone)]
pub(crate) struct Mamba2Layer {
    shape: Mamba2Shape,
    in_proj: Linear,
    out_proj: Linear,
    /// Depthwise causal conv weights `[conv, inner + 2 * groups * state]`, those of the oldest input first.
    conv: Tensor,
    conv_bias: Option<Tensor>,
    /// These three are `[heads]`, and `a` is `-exp(A_log)`.
    dt_bias: Tensor,
    a: Tensor,
    d: Tensor,
    /// RMSNorm of each group, `[groups, inner / groups]`.
    norm: Option<Tensor>,
}

impl Mamba2Layer {
    fn load(w: &Reader, i: usize, c: &Mamba2Shape) -> Result<Mamba2Layer> {
        let divides = |n: usize, of: usize| n > 0 && of.is_multiple_of(n);
        if !divides(c.heads, c.inner) || !divides(c.groups, c.heads) || c.conv == 0 {
            return Err(Error::Format(format!("{c:?} is not supported")));
        }
        let sized = |name: &str, t: Tensor, shape: &[usize]| match t.len() == shape.iter().product::<usize>() {
            true => Ok(t.to_dtype(DType::F32).reshape(shape)),
            false => Err(Error::Format(format!("blk.{i}.{name} is {:?}, expected {shape:?}", t.shape()))),
        };
        // ggml has the last two with an axis of 1 more.
        let each = |name: &str| sized(name, w.tensor(&format!("blk.{i}.{name}"))?, &[c.heads]);
        let (conv, conv_bias) = convolution(w, i, "ssm_conv1d", c.inner + 2 * c.groups * c.state, c.conv)?;
        let name = format!("blk.{i}.ssm_norm.weight");
        let norm = if c.normed { Some(w.tensor(&name)?) } else { w.find(&name)? };
        Ok(Mamba2Layer {
            shape: *c,
            in_proj: Linear::load(w, i, "ssm_in")?,
            out_proj: Linear::load(w, i, "ssm_out")?,
            conv,
            conv_bias,
            dt_bias: each("ssm_dt.bias")?,
            a: each("ssm_a")?,
            d: each("ssm_d")?,
            norm: norm.map(|t| sized("ssm_norm.weight", t, &[c.groups, c.inner / c.groups])).transpose()?,
        })
    }

    fn forward(&self, h: &Tensor, state: &mut MambaState) -> Tensor {
        let (t, c) = (h.shape()[0], &self.shape);
        let bc = c.groups * c.state;
        let all = self.in_proj.forward(h).to_dtype(DType::F32).split_sizes(&[c.inner, c.inner + 2 * bc, c.heads], 1);
        let (tail, before) = state.before.take().unzip();
        let (mixed, tail) = convolve(&all[1], &self.conv, self.conv_bias.as_ref(), tail);
        let mixed = mixed.silu().split_sizes(&[c.inner, bc, bc], 1);
        let u = mixed[0].reshape(&[1, t, c.heads, c.inner / c.heads]);
        let [b, c_t] = [&mixed[1], &mixed[2]].map(|x| x.reshape(&[1, t, c.groups, c.state]));
        let delta = (&all[2] + &self.dt_bias).softplus().unsqueeze(0);
        let (y, after) = Tensor::mamba2_scan(&u, &delta, &self.a, &b, &c_t, before.as_ref(), CHUNK);
        state.before = Some((tail, after));
        let y = &y + &(&u * &self.d.unsqueeze(-1));
        let mut y = &y.reshape(&[t, c.inner]) * &all[0].silu();
        if let Some(norm) = &self.norm {
            let groups = y.reshape(&[t, c.groups, c.inner / c.groups]);
            y = (&groups.rms_normalize(&[-1], c.eps) * norm).reshape(&[t, c.inner]);
        }
        self.out_proj.forward(&y)
    }
}
