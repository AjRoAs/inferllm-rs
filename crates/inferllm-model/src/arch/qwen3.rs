//! Qwen3: each query and key head is normalized, with norms that are read if the file has them.

use super::Arch;

pub(super) const ARCH: Arch = Arch {
    name: "qwen3",
    hugging_face: &["qwen3"],
    defaults: |config| {
        if config["head_dim"].is_null() {
            config["head_dim"] = 128.into();
        }
    },
    ..Arch::USUAL
};
