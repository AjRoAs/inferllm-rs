//! RWKV 7 "Goose", only from GGUF: transformers does not have it. Its layers are in [`crate::rwkv`].

use super::{Arch, LAYER_EPS};
use crate::mamba::{Place, Recurrent, RecurrentKind};
use crate::model::{Config, NormKind};
use crate::rwkv::Rwkv7Shape;
use forja::Error;

pub(super) const ARCH: Arch = Arch {
    name: "rwkv7",
    build: |k| {
        let (embd, layers, head_dim) = (k.int("embedding_length")?, k.int("block_count")?, k.int("wkv.head_size")?);
        let shifts = k.int("token_shift_count").unwrap_or(2);
        if head_dim == 0 || !embd.is_multiple_of(head_dim) || shifts != 2 {
            let why = format!("rwkv7 with heads of {head_dim} values for {embd} and {shifts} token shifts is not supported");
            return Err(Error::Format(why));
        }
        let eps = k.num(LAYER_EPS).unwrap_or(1e-5) as f32;
        let shape = Rwkv7Shape { embd, head_dim, layers, eps };
        let context = k.int("context_length").unwrap_or(1 << 20);
        Ok(Config {
            eps,
            norm: NormKind::Layer,
            // Each half of a layer does its own.
            norm_before: false,
            recurrent: Some(Recurrent { kind: RecurrentKind::Rwkv7(shape), layers: vec![true; layers], place: Place::Alone }),
            ..Config::plain(k.arch.name, layers, embd, context)
        })
    },
    ..Arch::USUAL
};
