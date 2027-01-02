//! EmbeddingGemma: a Gemma 3 whose tokens also see those after them, with half of the window to each side.

use super::{Arch, gemma3};

pub(super) const ARCH: Arch = Arch {
    name: "gemma-embedding",
    // That of Gemma 3, with `use_bidirectional_attention`.
    hugging_face: &[],
    outer: None,
    both_ways: true,
    ..gemma3::ARCH
};
