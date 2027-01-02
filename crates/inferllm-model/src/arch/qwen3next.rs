//! Qwen3-Next: the layers of Qwen3.5 with the experts of Qwen2-MoE, before they had their last names and order.

use super::{Arch, COMMON, qwen2moe, qwen35, whole, with_states};

pub(super) const ARCH: Arch = Arch {
    name: "qwen3next",
    hugging_face: &["qwen3_next"],
    build: |k| {
        let mut c = (qwen35::ARCH.build)(k)?;
        if let Some((shape, _)) = &mut c.delta {
            shape.grouped = true;
        }
        Ok(c)
    },
    partial_rope: true,
    windows: qwen35::ARCH.windows,
    extra: |s| {
        let mut all = [qwen35::linear_attention(s)?, (qwen2moe::ARCH.extra)(s)?].concat();
        // It never reads images.
        all.retain(|(key, _)| *key != "rope.dimension_sections");
        Ok(all)
    },
    layer: &[
        COMMON,
        // These two stay as they are, so that adapters also fit.
        &[("linear_attn.in_proj_qkvz", "ssm_in"), ("linear_attn.in_proj_ba", "ssm_ba")],
        qwen35::LINEAR,
    ],
    alone: qwen35::ARCH.alone,
    remap: |remap, config| {
        // The layer that guesses several tokens at once.
        let remap = remap.exclude("^mtp\\.")?.map(qwen35::NORMS, |t| &whole(t) + 1.0)?;
        with_states(remap, config)
    },
    ..Arch::USUAL
};
