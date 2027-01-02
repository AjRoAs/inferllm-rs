//! Hunyuan, of which Hy-MT2 is one: queries and keys are normalized after they rotate.

use super::{Arch, COMMON};
use crate::model::Config;
use crate::source::config::{refuse, rope_kind};

pub(super) const ARCH: Arch = Arch {
    name: "hunyuan-dense",
    hugging_face: &["hunyuan_v1_dense"],
    build: |k| {
        let mut c = Config::usual(k)?;
        c.rotate_first = true;
        Ok(c)
    },
    // It says that the scaling is dynamic and it is not: a base for the longest context, whatever the length of the text.
    rope_base: |s| {
        let (Some("dynamic"), Some(alpha)) = (rope_kind(s.rope), s.rope["alpha"].as_f64()) else {
            return Ok(None);
        };
        if s.rope["factor"].as_f64().is_some_and(|f| f != 1.0) || s.head <= 2 {
            return refuse("rope scaling with alpha and a factor");
        }
        let head = s.head as f64;
        Ok(Some(s.theta() * alpha.powf(head / (head - 2.0))))
    },
    layer: &[
        COMMON,
        &[
            ("post_attention_layernorm", "ffn_norm"),
            ("self_attn.query_layernorm", "attn_q_norm"),
            ("self_attn.key_layernorm", "attn_k_norm"),
        ],
    ],
    ..Arch::USUAL
};
