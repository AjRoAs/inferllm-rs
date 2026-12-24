//! What the models share: reading weights with their shapes checked, and the products with them.

use crate::Error;
use forja::io::{Weight, Weights};
use forja::{DType, Tensor};
use serde_json::Value;
use std::path::Path;

pub(crate) fn json(path: &Path) -> Result<Value, Error> {
    let text = std::fs::read(path).map_err(|e| Error::File(path.to_path_buf(), e))?;
    serde_json::from_slice(&text).map_err(|e| Error::Model(format!("{}: {e}", path.display())))
}

/// Takes the weights of a file by name, checking shapes.
pub(crate) struct Reader {
    pub weights: Weights,
}

impl Reader {
    pub fn check(&self, name: &str, got: &[usize], shape: &[usize]) -> Result<(), Error> {
        if got != shape {
            return Err(Error::Model(format!("{name} is {got:?}, expected {shape:?}")));
        }
        Ok(())
    }

    /// In `F32`: for biases, scales and what is computed on the host.
    pub fn take(&self, name: &str, shape: &[usize]) -> Result<Tensor, Error> {
        let t = self.weights.tensor(name)?;
        self.check(name, t.shape(), shape)?;
        Ok(t.to_dtype(DType::F32))
    }

    /// The matrix of a product, stored as the user asked.
    pub fn matrix(&self, name: &str, shape: &[usize]) -> Result<Matrix, Error> {
        let w = self.weights.weight(name)?;
        self.check(name, &w.shape(), shape)?;
        Ok(match w {
            Weight::Tensor(t) if t.dtype() == DType::F32 => Matrix::Turned(t.transpose(0, 1)),
            w => Matrix::Stored(w),
        })
    }
}

pub(crate) enum Matrix {
    /// `[input, output]`, in `F32`: several times faster with the few rows of a decoder.
    Turned(Tensor),
    Stored(Weight),
}

impl Matrix {
    pub fn product(&self, x: &Tensor) -> Tensor {
        match self {
            Matrix::Turned(w) => x.matmul(w),
            Matrix::Stored(w) => w.product(x),
        }
    }
}
