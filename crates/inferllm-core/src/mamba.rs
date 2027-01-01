//! Mamba-1 selective state space layers for language models, built on [`Tensor::selective_scan`].
//!
//! State size is fixed per layer regardless of sequence length, so like [`crate::delta::DeltaNet`]
//! a sequence cannot rewind to an earlier position without starting over.

use crate::model::{Linear, Reader};
use forja::{DType, Device, Error, Result, Tensor};

/// Sizes shared by all Mamba layers of a model.
#[derive(Clone, Copy, Debug)]
pub struct MambaShape {
    pub inner: usize,
    pub state: usize,
    pub conv: usize,
    pub dt_rank: usize,
}

#[derive(Clone)]
pub(crate) struct MambaLayer {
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
}

/// Recurrent state carried for one sequence in one Mamba layer.
#[derive(Clone, Default)]
pub(crate) struct MambaState {
    /// Last `conv - 1` inputs before the depthwise convolution (`[conv - 1, inner]`) and the SSM
    /// hidden state (`[1, inner, state]`).
    before: Option<(Tensor, Tensor)>,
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

impl MambaLayer {
    pub fn load(w: &Reader, i: usize, c: &MambaShape) -> Result<MambaLayer> {
        let linear = |s: &str| Linear::load(w, i, s);
        let p = |s: &str| format!("blk.{i}.{s}");
        let conv_name = p("ssm_conv1d.weight");
        let conv = w.tensor(&conv_name)?.to_dtype(DType::F32);
        let conv = if conv.shape() == [c.inner, 1, c.conv] {
            conv.reshape(&[c.inner, c.conv])
        } else {
            conv
        };
        if conv.shape() != [c.inner, c.conv] {
            return Err(Error::Format(format!(
                "{conv_name} is {:?}, expected [{}, {}]",
                conv.shape(),
                c.inner,
                c.conv
            )));
        }
        let conv_bias = w
            .find(&p("ssm_conv1d.bias"))?
            .map(|t| t.to_dtype(DType::F32).reshape(&[1, c.inner]));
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
        Ok(MambaLayer {
            in_proj: linear("ssm_in")?,
            x_proj: linear("ssm_x")?,
            dt_proj: linear("ssm_dt")?,
            out_proj: linear("ssm_out")?,
            conv: conv.transpose(0, 1),
            conv_bias,
            a,
            d,
        })
    }

    /// What it has besides its matrices.
    pub fn tensors(&mut self) -> impl Iterator<Item = &mut Tensor> {
        [&mut self.conv, &mut self.a, &mut self.d].into_iter().chain(&mut self.conv_bias)
    }

    /// Runs `[time, embd]` through the Mamba mixer, updating `state`.
    pub fn forward(&self, h: &Tensor, c: &MambaShape, state: &mut MambaState) -> Tensor {
        let t = h.shape()[0];
        let xz = self.in_proj.forward(h).to_dtype(DType::F32);
        let x = xz.narrow(1, 0, c.inner);
        let z = xz.narrow(1, c.inner, c.inner);

        let keep = c.conv - 1;
        let (tail, prev_ssm) = match state.before.take() {
            Some((tail, ssm)) => (tail, Some(ssm)),
            None => (Tensor::zeros(&[keep, c.inner], x.device()), None),
        };
        let seen = if keep > 0 {
            Tensor::cat(&[&tail, &x], 0)
        } else {
            x.clone()
        };
        let mut mixed = if t == 1 {
            (&seen * &self.conv).sum_axis(0).reshape(&[1, c.inner])
        } else {
            let tap = |k: usize| &seen.narrow(0, k, t) * &self.conv.narrow(0, k, 1);
            (0..c.conv).map(tap).reduce(|a, b| &a + &b).expect("conv kernel >= 1")
        };
        if let Some(bias) = &self.conv_bias {
            mixed = &mixed + bias;
        }
        let x_act = mixed.silu();

        let dbl = self.x_proj.forward(&x_act).to_dtype(DType::F32);
        let dt_raw = dbl.narrow(1, 0, c.dt_rank);
        let b = dbl.narrow(1, c.dt_rank, c.state);
        let c_t = dbl.narrow(1, c.dt_rank + c.state, c.state);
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
        let next_tail = if keep > 0 {
            seen.narrow(0, t, keep)
        } else {
            Tensor::zeros(&[0, c.inner], x.device())
        };
        state.before = Some((next_tail, next_ssm));
        self.out_proj.forward(&y.reshape(&[t, c.inner]))
    }
}
