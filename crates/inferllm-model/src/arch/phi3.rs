//! Phi-3 and Phi-4 up to their first 4K or 16K positions: LLaMA with queries, keys and values in one matrix, and the gate
//! of the feed-forward layer in another. The long ones have other divisors after those positions, and are refused.

use super::{Arch, COMMON, llama};
use crate::source::config::{self, fill, refuse, rope_kind};
use serde_json::json;

pub(super) const ARCH: Arch = Arch {
    name: "phi3",
    hugging_face: &["phi3"],
    build: llama::with_window,
    defaults: |config| fill(config, json!({"max_position_embeddings": 4096, "rms_norm_eps": 1e-5})),
    partial_rope: true,
    windows: |config, _| config::window_everywhere(config),
    // transformers reads `su` and `yarn` as `longrope` here.
    extra: |s| match rope_kind(s.rope) {
        None | Some("default") => Ok(Vec::new()),
        Some(kind) => refuse(&format!("rope scaling {kind:?} of phi3")),
    },
    layer: &[
        &[
            ("self_attn.qkv_proj", "attn_qkv"),
            ("mlp.gate_up_proj", "ffn_up"),
            ("post_attention_layernorm", "ffn_norm"),
        ],
        COMMON,
    ],
    ..Arch::USUAL
};
