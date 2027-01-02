//! Dory 2.0, only from GGUF. Its graph is in [`crate::dory`].

use super::Arch;
use crate::dory::LoopShape;
use crate::model::Config;

pub(super) const ARCH: Arch = Arch {
    name: "dory2",
    build: |k| {
        let mut c = Config::usual(k)?;
        c.looped = Some(LoopShape::from_metadata(k.all, k.arch.name, c.layers)?);
        Ok(c)
    },
    ..Arch::USUAL
};
