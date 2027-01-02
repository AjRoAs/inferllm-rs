//! RND1: Qwen3-MoE that writes by diffusion, so its tokens also see those after them.

use super::{Arch, masked, masks};
use forja::io::gguf::Value;

pub(super) const ARCH: Arch = Arch {
    name: "rnd1",
    hugging_face: &["rnd1"],
    both_ways: true,
    build: masked,
    extra: |s| {
        let mut out = masks(s, 151669, true)?;
        out.push(("expert_feed_forward_length", Value::U32(s.need("moe_intermediate_size")?)));
        Ok(out)
    },
    ..Arch::USUAL
};
