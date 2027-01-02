//! The small model that guesses what the texts of a [`Batch`] will say next. The large one reads the guesses with the
//! token it would read anyway, and draws from its own logits as always: a guess is right if it is what was drawn. So the
//! texts are the same as without it, with any sampler or grammar, up to what a step of more rows rounds differently.
//!
//! [`repeated`] guesses without a model.

use super::*;
use std::time::Instant;

/// More tokens than this are read with a cache apart, as a prompt.
const NEAR: usize = 16;

/// The same of a text as its [`Slot`], for the small model.
struct Side {
    cache: Cache,
    seen: Vec<u32>,
}

/// A text to guess.
pub(super) struct Guess<'t> {
    pub slot: usize,
    pub tokens: &'t [u32],
    /// Tokens to guess at most. With 0 it only reads all but the last one: the large model is not ready yet.
    pub most: usize,
    /// Whether it goes on after the tokens that end a text.
    pub endless: bool,
}

pub(super) struct Drafter<'a> {
    model: &'a Model,
    /// It stops before a token less likely than this.
    least: f32,
    pool: KvPool,
    empty: Session,
    sides: Vec<Side>,
    /// After running out of memory, until a text ends.
    pub paused: bool,
    /// Seconds for each token of the last guesses, if it had nothing else to read.
    pub each: Option<f64>,
}

/// Whether `draft` can guess for `target`: their tokens have to be the same, but for some at the end, and both have to
/// go back to any position. The limits are those of llama.cpp.
pub fn can_draft(target: (&Model, &Tokenizer), draft: (&Model, &Tokenizer)) -> Result<()> {
    let sizes = [target.1, draft.1].map(Tokenizer::vocab_size);
    let same = |id: &u32| target.1.token(*id) == draft.1.token(*id);
    if sizes[0].abs_diff(sizes[1]) > 128 || !(5..sizes[0].min(sizes[1]) as u32).all(|id| same(&id)) {
        return Err(Error::Format("the draft model has other tokens than the model".into()));
    }
    [target.0, draft.0].into_iter().try_for_each(goes_back)
}

/// An error if the state of `model` cannot forget the last tokens, which guesses that are wrong need.
pub fn goes_back(model: &Model) -> Result<()> {
    model.in_order()?;
    match model.session(None).can_rewind() {
        true => Ok(()),
        // shortcut: it could go back to a copy of the state and read again the guesses that were right, which is one more
        // step for each wrong guess.
        false => Err(Error::Format(
            "a model with linear attention or Mamba takes no guesses of its tokens, neither of a draft model nor of n-grams, nor is a draft model".into(),
        )),
    }
}

/// Up to `most` tokens that come after `tokens` if what came after its last `n` the last time that they were there comes
/// again, and so on.
pub(super) fn repeated(tokens: &[u32], n: usize, most: usize) -> Vec<u32> {
    let Some(start) = tokens.len().checked_sub(n).filter(|&start| start > 0) else { return Vec::new() };
    let found = tokens[..tokens.len() - 1].windows(n).rposition(|w| *w == tokens[start..]);
    found.map_or(Vec::new(), |at| tokens[at + n..].iter().copied().cycle().take(most).collect())
}

impl<'a> Drafter<'a> {
    pub fn new(model: &'a Model, slots: usize, cache: Option<DType>, least: f32) -> Drafter<'a> {
        let empty = model.session(cache);
        let mut pool = KvPool::new();
        pool.reserve(RESERVED);
        let sides = (0..slots).map(|_| Side { cache: Cache::Own(empty.clone()), seen: Vec::new() }).collect();
        Drafter { model, least, pool, empty, sides, paused: false, each: None }
    }

    /// Forgets all it has read, and gives the memory back.
    pub fn forget(&mut self) {
        self.pool.clear();
        for side in &mut self.sides {
            *side = Side { cache: Cache::Own(self.empty.clone()), seen: Vec::new() };
        }
    }

    /// Goes on reading the texts, and returns what it guesses for each slot: `None` while it has not read all.
    /// The tokens are fewer than `vocabulary`.
    pub fn guess(&mut self, texts: &[Guess], tokenizer: &Tokenizer, vocabulary: usize) -> Vec<Option<Vec<u32>>> {
        let start = Instant::now();
        self.each = None;
        let mut out = vec![None; self.sides.len()];
        let mut takes = vec![0; self.sides.len()];
        let mut ready: Vec<&Guess> = Vec::new();
        let mut room = BATCH;
        for text in texts {
            let side = &mut self.sides[text.slot];
            // shortcut: what it read for another slot, or for one that waits on the host, is read again; copy it as the
            // large model does if the small one is ever slow at reading.
            let kept = common(&side.seen, text.tokens).min(text.tokens.len() - 1);
            let end = text.tokens.len() - usize::from(text.most == 0);
            let strange = |id: &u32| *id as usize >= self.model.vocabulary();
            if text.tokens.len() + text.most > self.model.config.context || text.tokens[kept..].iter().any(strange) {
                continue;
            }
            match &mut side.cache {
                Cache::Own(session) => {
                    session.truncate(kept);
                }
                Cache::Pooled(id) if kept > 0 && end - kept <= NEAR => self.pool.truncate(*id, kept),
                Cache::Pooled(id) => {
                    let id = *id;
                    let session = if kept > 0 { Session::of(self.pool.get(id, kept)) } else { self.empty.clone() };
                    side.cache = Cache::Own(session);
                    self.pool.remove(id);
                }
            }
            side.seen.truncate(kept);
            let take = (end - kept).min(room);
            // Those in the pool go whole.
            if matches!(side.cache, Cache::Pooled(_)) && take < end - kept {
                continue;
            }
            room -= take;
            takes[text.slot] = take;
            if text.most > 0 && take == end - kept {
                ready.push(text);
                out[text.slot] = Some(Vec::new());
            }
        }

        // The rows of the logits: those of the pool come first, and the last one of each text counts.
        let (mut ids, mut tokens, mut last, mut parts) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for text in texts.iter().filter(|t| takes[t.slot] > 0) {
            let Side { cache: Cache::Pooled(id), seen } = &self.sides[text.slot] else { continue };
            tokens.extend_from_slice(&text.tokens[seen.len()..][..takes[text.slot]]);
            ids.resize(tokens.len(), *id);
            last.push((text.slot, tokens.len() - 1));
        }
        let mut rows = tokens.len();
        for (slot, Side { cache, seen }) in self.sides.iter_mut().enumerate().filter(|(i, _)| takes[*i] > 0) {
            let Cache::Own(session) = cache else { continue };
            let text = texts.iter().find(|t| t.slot == slot).expect("it takes tokens");
            let logits = ready.iter().any(|t| t.slot == slot);
            session.reserve(text.tokens.len());
            parts.push(Part { tokens: &text.tokens[seen.len()..][..takes[slot]], session, logits: logits.into() });
            if logits {
                last.push((slot, rows));
                rows += 1;
            }
        }
        if ids.is_empty() && parts.is_empty() {
            return out;
        }
        let next = (!ids.is_empty()).then_some(Next { pool: &mut self.pool, ids: &ids, tokens: &tokens });
        let logits = self.model.forward_batch(next, &mut parts).map(|t| t.to_vec()).unwrap_or_default();
        for text in texts {
            let side = &mut self.sides[text.slot];
            side.seen.extend_from_slice(&text.tokens[side.seen.len()..][..takes[text.slot]]);
        }

        let vocab = self.model.vocabulary();
        let mut found: Vec<(usize, (u32, f32))> =
            last.iter().map(|&(slot, row)| (slot, self.best(&logits[row * vocab..][..vocab]))).collect();
        // One token is what it reads for the next guess, and two after a step whose guesses were all right.
        let mut passes = usize::from(!ready.is_empty() && takes.iter().all(|&take| take <= 2));
        let mut first = if passes > 0 { start } else { Instant::now() };
        loop {
            found.retain(|&(slot, (id, p))| {
                let text = ready.iter().find(|t| t.slot == slot).expect("it has logits");
                let good = p >= self.least && (id as usize) < vocabulary && (text.endless || !tokenizer.is_end(id));
                let guess = out[slot].as_mut().expect("it is ready");
                if good {
                    guess.push(id);
                }
                good && guess.len() < text.most
            });
            if found.is_empty() {
                self.each = (passes > 0).then(|| first.elapsed().as_secs_f64() / passes as f64);
                return out;
            }
            let (mut ids, mut tokens) = (Vec::new(), Vec::new());
            if passes == 0 {
                first = Instant::now();
            }
            passes += 1;
            for &(slot, (token, _)) in &found {
                let side = &mut self.sides[slot];
                if let Cache::Own(session) = &side.cache {
                    side.cache = Cache::Pooled(self.pool.insert(session.caches()));
                }
                let Cache::Pooled(id) = side.cache else { unreachable!("just put there") };
                ids.push(id);
                tokens.push(token);
            }
            let next = Next { pool: &mut self.pool, ids: &ids, tokens: &tokens };
            let logits = self.model.forward_batch(Some(next), &mut []).expect("a row for each").to_vec();
            for ((slot, best), row) in found.iter_mut().zip(logits.chunks_exact(vocab)) {
                self.sides[*slot].seen.push(best.0);
                *best = self.best(row);
            }
        }
    }

    /// The most likely token, and how likely it is if that matters.
    fn best(&self, row: &[f32]) -> (u32, f32) {
        let (id, &top) = row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).expect("a vocabulary");
        let p = if self.least > 0.0 { 1.0 / row.iter().map(|x| (x - top).exp()).sum::<f32>() } else { 1.0 };
        (id as u32, p)
    }
}

#[cfg(test)]
mod tests {
    use super::repeated;

    #[test]
    fn what_came_after_the_last_tokens() {
        let text = [1, 2, 3, 4, 5, 1, 2, 9, 8, 1, 2];
        assert_eq!(repeated(&text, 2, 3), [9, 8, 1]);
        // What it guesses counts as read: after the end comes the guess itself.
        assert_eq!(repeated(&text, 2, 6), [9, 8, 1, 2, 9, 8]);
        assert_eq!(repeated(&[7, 7, 7], 2, 4), [7; 4]);
        assert_eq!(repeated(&[5, 6, 5, 6, 5], 1, 3), [6, 5, 6]);
        for (text, n, most) in [(&text[..], 3, 3), (&text[..], 2, 0), (&text[..], 11, 3), (&text[..], 40, 3), (&[], 1, 3), (&[1], 1, 3)] {
            assert!(repeated(text, n, most).is_empty(), "{text:?} {n} {most}");
        }
    }
}
