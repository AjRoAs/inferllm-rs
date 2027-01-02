//! What each layer of Gemma 4 E2B and E4B gets of every token, apart from its state: a row of a table as large as the rest of
//! the model, and a part of its embedding.

use super::{Config, INPUTS, Linear, Norm, Reader};
use forja::{DType, Device, Error, Result, Tensor};

/// What the layers share.
#[derive(Clone)]
pub(crate) struct LayerInputs {
    /// A row for each token, with those of all the layers. In the memory of the host: a step reads a row of it per text.
    table: Tensor,
    project: Linear,
    norm: Norm,
    /// Layers, and what each one gets.
    each: [usize; 2],
    eps: f32,
}

impl LayerInputs {
    pub fn load(w: &Reader, c: &Config) -> Result<LayerInputs> {
        let missing = |what: &str| Error::Format(format!("the file has no {what}"));
        let project = Linear::outside(w, "per_layer_model_proj")?.ok_or_else(|| missing("per_layer_model_proj"))?;
        let table = w.tensor_on(INPUTS, &Device::cpu())?;
        let each = [c.layers, c.layer_inputs];
        if table.shape()[1..] != [each[0] * each[1]] || project.weight.shape() != [each[0] * each[1], c.embd] {
            return Err(Error::Format(format!("per_layer_token_embd of {:?} is not supported", table.shape())));
        }
        let norm = Norm::load(w, "per_layer_proj_norm", c, &Device::cpu())?.to_device(project.weight.device());
        Ok(LayerInputs { table, project, norm, each, eps: c.eps })
    }

    /// For the `tokens` whose embeddings are `x`, `[layers, tokens, size]`.
    pub fn of(&self, tokens: &[u32], x: &Tensor) -> Tensor {
        let (rows, [layers, size], device) = (tokens.len(), self.each, self.project.weight.device());
        assert_eq!(rows, x.shape()[0], "the layers of this model need the tokens, and not only their embeddings");
        let shape = [rows, layers, size];
        let of_token = self.table.select_stored(tokens).to_device(device).to_dtype(DType::F32).reshape(&shape);
        let of_state = &self.project.forward(&x.to_device(device)) * (1.0 / (x.shape()[1] as f32).sqrt());
        let of_state = of_state.to_dtype(DType::F32).reshape(&shape).rms_norm(&self.norm.scale, self.eps);
        let both = &(&of_token * (size as f32).sqrt()) + &of_state;
        (&both * std::f32::consts::FRAC_1_SQRT_2).permute(&[1, 0, 2])
    }

    /// Of some rows of what [`LayerInputs::of`] gives, for a layer.
    pub fn one(all: &Tensor, layer: usize, from: usize, rows: usize) -> Tensor {
        all.narrow(0, layer, 1).narrow(1, from, rows).reshape(&[rows, all.shape()[2]])
    }
}

/// How a layer takes it: its state says how much of each value, and the result is added to it.
#[derive(Clone)]
pub(crate) struct LayerInput {
    pub gate: Linear,
    pub out: Linear,
    pub norm: Norm,
}

impl LayerInput {
    pub fn load(w: &Reader, i: usize, c: &Config) -> Result<LayerInput> {
        let gate = Linear::load(w, i, "inp_gate")?;
        let norm = Norm::load(w, &format!("blk.{i}.post_norm"), c, gate.weight.device())?;
        Ok(LayerInput { out: Linear::load(w, i, "proj")?, gate, norm })
    }
}
