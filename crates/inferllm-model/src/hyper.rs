//! The hyper-connections of Qwen4: in place of the sum of every block to one state, several states go side by side. A block
//! reads a mix of them, which it weighs by what they say, and adds what it gives to each one as much as they ask for.

use crate::model::{Config, Linear, Reader};
use forja::{DType, Device, Error, Result, Tensor};

/// Sizes that all the blocks share.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HyperShape {
    /// States that go side by side.
    pub count: usize,
    /// Values between the two matrices that weigh them.
    pub rank: usize,
}

/// What reads the states before a block, or after the last one.
#[derive(Clone)]
pub(crate) struct Hyper {
    /// Of each state, `[count, embd]`, and the ones that the norm takes.
    norm: Tensor,
    unit: Tensor,
    down: Linear,
    up: Linear,
    /// How much of what the block gives goes to each state. Nothing comes after the last one.
    inject: Option<Linear>,
}

/// The norm of each state apart, with a weight for each of their values, and the ones that [`each`] needs.
pub(crate) fn norms(w: &Reader, name: &str, count: usize, embd: usize) -> Result<Tensor> {
    let t = w.tensor(name)?.to_dtype(DType::F32);
    match t.len() == count * embd {
        true => Ok(t.reshape(&[count, embd])),
        false => Err(Error::Format(format!("{name} is {:?}, expected [{}]", t.shape(), count * embd))),
    }
}

/// The states `[rows, count * embd]` after their norms, `[rows, count, embd]`.
pub(crate) fn each(x: &Tensor, norm: &Tensor, unit: &Tensor, eps: f32) -> Tensor {
    let [count, embd] = norm.shape() else { unreachable!("a row for each state") };
    &x.reshape(&[x.shape()[0], *count, *embd]).rms_norm(unit, eps) * norm
}

impl Hyper {
    /// `name` is what the names of its tensors start with: `blk.0.hc_attn`, or `output_hc` for the last one.
    pub fn load(w: &Reader, name: &str, c: &Config, shape: &HyperShape) -> Result<Hyper> {
        let (wide, last) = (shape.count * c.embd, !name.starts_with("blk."));
        let linear = |part: &str, rows: usize, columns: usize| -> Result<Linear> {
            let name = format!("{name}_{part}");
            let l = Linear::outside(w, &name)?.ok_or_else(|| Error::Format(format!("the file has no {name}.weight")))?;
            match l.weight.shape() == [rows, columns] {
                true => Ok(l),
                false => Err(Error::Format(format!("{name} is {:?}, expected [{rows}, {columns}]", l.weight.shape()))),
            }
        };
        let (down, inject) = if last {
            (linear("down", shape.rank, wide)?, None)
        } else if w.contains(&format!("{name}_down_inject.weight")) {
            let both = linear("down_inject", shape.rank + shape.count, wide)?;
            let [down, inject] = both.parts([(format!("{name}_down"), shape.rank), (format!("{name}_inject"), shape.count)])?;
            (down, Some(inject))
        } else {
            (linear("down", shape.rank, wide)?, Some(linear("inject", shape.count, wide)?))
        };
        let norm = norms(w, &format!("{name}_norm.weight"), shape.count, c.embd)?;
        Ok(Hyper { unit: Tensor::ones(&[c.embd], norm.device()), norm, down, up: linear("up", wide, shape.rank)?, inject })
    }

    /// What the block reads of the states `[rows, count * embd]`, and how much of what it gives goes to each one.
    pub fn mix(&self, x: &Tensor, eps: f32) -> (Tensor, Option<Tensor>) {
        let x = each(x, &self.norm, &self.unit, eps);
        let (rows, count, embd) = (x.shape()[0], x.shape()[1], x.shape()[2]);
        let (flat, part) = (x.reshape(&[rows, count * embd]), 1.0 / count as f32);
        let (down, inject) = match &self.inject {
            Some(inject) => {
                let [down, inject] = Linear::products([&self.down, inject], &flat);
                (down, Some(inject))
            }
            None => (self.down.forward(&flat), None),
        };
        let down = (&down.to_dtype(DType::F32) * part).silu();
        let share = self.up.forward(&down).to_dtype(DType::F32).sigmoid().reshape(&[rows, count, embd]);
        let mixed = (&x * &share).mean_axis(1).reshape(&[rows, embd]);
        (mixed, inject.map(|i| &(&i.to_dtype(DType::F32) * part).sigmoid() * 2.0))
    }

    /// The states with what a block gives, `[rows, embd]`.
    pub fn add(x: &Tensor, y: &Tensor, inject: &Tensor) -> Tensor {
        x + &(&y.unsqueeze(1) * &inject.unsqueeze(-1)).reshape(x.shape())
    }

    pub fn linears(&self) -> impl Iterator<Item = &Linear> {
        [&self.down, &self.up].into_iter().chain(&self.inject)
    }
    pub fn linears_mut(&mut self) -> impl Iterator<Item = &mut Linear> {
        [&mut self.down, &mut self.up].into_iter().chain(&mut self.inject)
    }
    pub fn tensors(&mut self) -> [&mut Tensor; 2] {
        [&mut self.norm, &mut self.unit]
    }
    pub fn device(&self) -> &Device {
        self.norm.device()
    }
}
