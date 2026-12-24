//! What the search needs of a model with an encoder and a decoder.

use forja::Tensor;

/// The search looks at the vocabulary in blocks of this many tokens.
pub const BLOCK: usize = 64;

/// See [`State::extend_with_room`].
pub const ROOM: usize = 32;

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

    /// [`State::extend`] with room for a multiple of [`ROOM`] tokens: the last ones are those
    /// generated and the first ones are empty, for the caller to hide. Devices keep the memory they
    /// used for the next tensor of the same size, so one more token in every step would leave a
    /// large model with many times what it needs.
    pub fn extend_with_room(&mut self, i: usize, (k, v): (Tensor, Tensor)) -> (Tensor, Tensor) {
        let push = |old: Option<&Tensor>, new: &Tensor| {
            let &[rows, heads, _, size] = new.shape() else { unreachable!("[rows, heads, 1, size]") };
            let empty = || Tensor::zeros(&[rows, heads, ROOM - 1, size], new.device());
            match old {
                None => Tensor::cat(&[&empty(), new], 2),
                Some(old) if self.time.is_multiple_of(ROOM) => Tensor::cat(&[&empty(), old, new], 2),
                Some(old) => Tensor::cat(&[&old.narrow(2, 1, old.shape()[2] - 1), new], 2),
            }
        };
        let old = self.own[i].take();
        let all = (push(old.as_ref().map(|o| &o.0), &k), push(old.as_ref().map(|o| &o.1), &v));
        self.own[i] = Some(all.clone());
        all
    }

    /// Keeps `sentences`, and for their beams the history of the old beams `rows`.
    pub fn reorder(&mut self, sentences: Option<&[u32]>, rows: &[u32]) {
        // Layer by layer, or for a moment there would be two copies of everything.
        let device = self.cross[0].0.device().clone();
        let pick = |(k, v): &mut (Tensor, Tensor), idx: &[u32]| {
            *k = k.index_select(0, idx);
            *v = v.index_select(0, idx);
            tidy(&device);
        };
        if let Some(sentences) = sentences {
            self.cross.iter_mut().for_each(|kv| pick(kv, sentences));
            self.mask = self.mask.as_ref().map(|m| m.index_select(0, sentences));
        }
        let beams = self.own[0].as_ref().map_or(0, |(k, _)| k.shape()[0]);
        if !rows.iter().copied().eq(0..beams as u32) {
            self.own.iter_mut().flatten().for_each(|kv| pick(kv, rows));
        }
    }
}

/// Gives back the memory that a device keeps for the next tensors when it is much. To call when
/// their sizes change: it only serves for the same ones, and with a model of several GB it would
/// pile up to twice as much as that.
pub(crate) fn tidy(device: &forja::Device) {
    const MUCH: u64 = 1 << 30;
    if device.memory_usage().is_some_and(|m| m.idle > MUCH) {
        // If it fails, so will the next operation, which says why.
        let _ = device.release_memory();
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
