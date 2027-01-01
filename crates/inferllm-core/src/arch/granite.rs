//! Granite 3 and 4 without experts: LLaMA with a scale on the embeddings, on what each block adds, on the scores of
//! attention and on the logits.

use super::{Arch, factor, need_factor};
use crate::model::Config;
use crate::source::config::fill;
use forja::Error;
use forja::io::gguf::Value;
use serde_json::json;

pub(super) const ARCH: Arch = Arch {
    name: "granite",
    hugging_face: &["granite"],
    build: |k| {
        if k.get("rope.scaling.finetuned").and_then(Value::as_bool) == Some(false) {
            return Err(Error::Format("granite without positions is not supported".into()));
        }
        Ok(Config {
            embd_scale: factor(k, "embedding_scale"),
            residual_scale: factor(k, "residual_scale"),
            score_scale: factor(k, "attention.scale"),
            logit_scale: factor(k, "logit_scale").map(|f| 1.0 / f),
            ..Config::usual(k)?
        })
    },
    interleaved: true,
    defaults: |config| {
        fill(config, json!({"max_position_embeddings": 2048, "embedding_multiplier": 1.0, "residual_multiplier": 1.0,
            "attention_multiplier": 1.0, "logits_scaling": 1.0}));
    },
    extra: |s| {
        let all = [
            ("embedding_scale", "embedding_multiplier"),
            ("residual_scale", "residual_multiplier"),
            ("attention.scale", "attention_multiplier"),
            ("logit_scale", "logits_scaling"),
        ];
        all.into_iter().map(|(ours, theirs)| Ok((ours, need_factor(s, theirs)?))).collect()
    },
    ..Arch::USUAL
};
