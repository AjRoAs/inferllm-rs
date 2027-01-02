//! EuroBERT: a LLaMA whose tokens also see those after them.

use super::Arch;
use crate::source::config::{classifies, fill, refuse};
use serde_json::json;

pub(super) const ARCH: Arch = Arch {
    name: "eurobert",
    hugging_face: &["eurobert"],
    both_ways: true,
    defaults: |config| fill(config, json!({"max_position_embeddings": 8192, "rms_norm_eps": 1e-5, "rope_theta": 250000.0})),
    // GGUF has no place for how it pools the states.
    extra: |s| if classifies(s.config) { refuse("a classifier of EuroBERT") } else { Ok(Vec::new()) },
    remap: |remap, _| remap.exclude("^output\\."),
    ..Arch::USUAL
};
