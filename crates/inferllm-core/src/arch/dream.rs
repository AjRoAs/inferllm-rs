//! Dream: Qwen2 that writes by diffusion, so its tokens also see those after them.

use super::{Arch, masked, masks};

pub(super) const ARCH: Arch = Arch {
    name: "dream",
    hugging_face: &["Dream"],
    both_ways: true,
    build: masked,
    extra: |s| masks(s, 151666, true),
    ..Arch::USUAL
};
