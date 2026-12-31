//! Qwen2 and Qwen2.5: LLaMA with biases on queries, keys and values, which are read if the file has them.

use super::Arch;

pub(super) const ARCH: Arch = Arch { name: "qwen2", hugging_face: &["qwen2"], ..Arch::USUAL };
