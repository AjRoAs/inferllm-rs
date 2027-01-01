//! The part of T5 that reads, alone: for the vectors of Sentence-T5.

use super::Arch;

pub(super) const ARCH: Arch = Arch {
    name: "t5encoder",
    // `t5`, with the class of transformers that has nothing else.
    hugging_face: &[],
    build: super::t5::reads,
    ..super::t5::ARCH
};
