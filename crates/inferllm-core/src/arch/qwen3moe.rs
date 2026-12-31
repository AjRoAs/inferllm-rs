//! Qwen3-MoE: Qwen3 with experts.

use super::Arch;

pub(super) const ARCH: Arch = Arch { name: "qwen3moe", hugging_face: &["qwen3_moe"], ..Arch::USUAL };
