//! What the search needs of a model with an encoder and a decoder.

use forja::Tensor;

/// The search looks at the vocabulary in blocks of this many tokens.
pub const BLOCK: usize = 64;

/// Special tokens and limits of a model, and how it asks to be searched.
#[derive(Debug, Clone, Copy)]
pub struct Settings {
    pub start: u32,
    pub eos: u32,
    pub pad: u32,
    /// The longest source or translation, in tokens.
    pub max_positions: usize,
    pub beams: usize,
    /// Tokens of a translation, the start one included.
    pub max_length: usize,
    pub length_penalty: f32,
}

/// What the decoder keeps of a batch: per layer, the keys and values of the source, one row per
/// sentence, and those of the tokens generated so far, one row per beam.
pub struct State {
    pub cross: Vec<(Tensor, Tensor)>,
    pub own: Vec<Option<(Tensor, Tensor)>>,
    /// Added to the scores of the source, for the sentences shorter than the longest one.
    pub mask: Option<Tensor>,
    /// Tokens generated so far.
    pub time: usize,
}

pub trait Seq2Seq: Send + Sync {
    fn settings(&self) -> &Settings;

    /// Encodes a batch of sentences and prepares the decoder for it.
    fn encode(&self, sentences: &[&[u32]]) -> State;

    /// Logits of what follows the last token of every beam, the beams of a sentence being
    /// consecutive and as many in each: `[rows, vocabulary]`, with the vocabulary padded to a
    /// multiple of [`BLOCK`]. Those of the padding and of tokens that cannot be chosen are -1e9.
    fn step(&self, tokens: &[u32], state: &mut State) -> Tensor;
}

impl State {
    pub fn new(cross: Vec<(Tensor, Tensor)>, mask: Option<Tensor>) -> State {
        State { own: vec![None; cross.len()], cross, mask, time: 0 }
    }

    /// Adds the keys and values of the last token of every beam to those of layer `i`, and returns
    /// them all.
    pub fn extend(&mut self, i: usize, (k, v): (Tensor, Tensor)) -> (Tensor, Tensor) {
        let all = match self.own[i].take() {
            Some((k0, v0)) => (Tensor::cat(&[&k0, &k], 2), Tensor::cat(&[&v0, &v], 2)),
            None => (k, v),
        };
        self.own[i] = Some(all.clone());
        all
    }

    /// Keeps `sentences`, and for their beams the history of the old beams `rows`.
    pub fn reorder(&mut self, sentences: Option<&[u32]>, rows: &[u32]) {
        let pick = |(k, v): &(Tensor, Tensor), idx: &[u32]| (k.index_select(0, idx), v.index_select(0, idx));
        if let Some(sentences) = sentences {
            self.cross = self.cross.iter().map(|kv| pick(kv, sentences)).collect();
            self.mask = self.mask.as_ref().map(|m| m.index_select(0, sentences));
        }
        let beams = self.own[0].as_ref().map_or(0, |(k, _)| k.shape()[0]);
        if !rows.iter().copied().eq(0..beams as u32) {
            self.own = self.own.iter().map(|kv| kv.as_ref().map(|kv| pick(kv, rows))).collect();
        }
    }
}

/// The tokens of a batch with `pad` after the short sentences, their common length, and the mask
/// `[batch, 1, 1, time]` that hides the padding, if there is any.
pub(crate) fn pad(sentences: &[&[u32]], pad: u32, device: &forja::Device) -> (Vec<u32>, usize, Option<Tensor>) {
    let (batch, time) = (sentences.len(), sentences.iter().map(|s| s.len()).max().unwrap_or(0));
    let mut ids = Vec::with_capacity(batch * time);
    for s in sentences {
        ids.extend_from_slice(s);
        ids.resize(ids.len() + time - s.len(), pad);
    }
    let padded = sentences.iter().any(|s| s.len() < time);
    let mask = padded.then(|| {
        let hidden = |i: usize, s: &[u32]| if i < s.len() { 0.0 } else { f32::NEG_INFINITY };
        let mask = sentences.iter().flat_map(|s| (0..time).map(move |i| hidden(i, s)));
        Tensor::from_vec(mask.collect(), &[batch, 1, 1, time], device)
    });
    (ids, time, mask)
}
