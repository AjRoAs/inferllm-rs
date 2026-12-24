//! Beam search with the rules of transformers, so that translations are the same.

use crate::seq2seq::{BLOCK, Seq2Seq, State};
use forja::Tensor;

#[derive(Debug, Clone, PartialEq)]
pub struct Hypothesis {
    /// Generated tokens, the final `</s>` included.
    pub tokens: Vec<u32>,
    /// Sum of log-probabilities over `tokens.len()` to the length penalty. 0 from a language model,
    /// which gives only one.
    pub score: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct Search {
    pub beams: usize,
    /// Tokens of a translation, the start one included. The last one is always `</s>`.
    pub max_length: usize,
    pub length_penalty: f32,
}

struct Beam {
    tokens: Vec<u32>,
    score: f32,
}

/// A sentence whose search goes on.
struct Live {
    index: usize,
    running: Vec<Beam>,
    /// Best first, at most `beams`.
    finished: Vec<Hypothesis>,
}

struct Candidate {
    score: f32,
    beam: usize,
    token: u32,
}

impl Search {
    /// The one that the model asks for.
    pub fn of(model: &dyn Seq2Seq) -> Search {
        let s = model.settings();
        Search { beams: s.beams, max_length: s.max_length.min(s.max_positions), length_penalty: s.length_penalty }
    }

    /// Translates a batch of tokenized sentences. Every one gets up to `beams` hypotheses, best first.
    pub fn run(&self, model: &dyn Seq2Seq, sentences: &[&[u32]]) -> Vec<Vec<Hypothesis>> {
        let s = self;
        let mut done = vec![Vec::new(); sentences.len()];
        if sentences.is_empty() {
            return done;
        }
        assert!(s.beams > 0 && s.max_length >= 2 && s.max_length <= model.settings().max_positions);
        forja::no_grad(|| {
            let mut state = model.encode(sentences);
            // All beams would start equal, so there is one until the first choice.
            let mut live: Vec<Live> = (0..sentences.len())
                .map(|index| Live {
                    index,
                    running: vec![Beam { tokens: Vec::new(), score: 0.0 }],
                    finished: Vec::new(),
                })
                .collect();
            while !live.is_empty() {
                self.advance(model, &mut live, &mut state, &mut done);
            }
        });
        done
    }

    fn advance(&self, model: &dyn Seq2Seq, live: &mut Vec<Live>, state: &mut State, done: &mut [Vec<Hypothesis>]) {
        let s = self;
        let eos = model.settings().eos;
        let per_sentence = live[0].running.len();
        let last = |b: &Beam| b.tokens.last().copied().unwrap_or(model.settings().start);
        let tokens: Vec<u32> = live.iter().flat_map(|l| l.running.iter().map(last)).collect();
        let length = live[0].running[0].tokens.len() + 1;
        // At the length limit only `</s>` is allowed, whatever its probability.
        let closing = length + 1 >= s.max_length;
        let candidates = if closing {
            let close = |(beam, b): (usize, &Beam)| Candidate { score: b.score, beam, token: eos };
            live.iter().map(|l| l.running.iter().enumerate().map(close).collect()).collect()
        } else {
            let scores: Vec<f32> = live.iter().flat_map(|l| l.running.iter().map(|b| b.score)).collect();
            best(&model.step(&tokens, state).log_softmax(-1), &scores, live.len(), 2 * s.beams)
        };
        let mut candidates = candidates.into_iter();
        let penalty = (length as f32).powf(s.length_penalty);

        let mut rows = Vec::new();
        let mut kept = Vec::new();
        let sentences = live.len();
        let mut position = 0;
        live.retain_mut(|l| {
            let i = position;
            position += 1;
            let candidates: Vec<Candidate> = candidates.next().unwrap();
            let mut running: Vec<Beam> = Vec::with_capacity(s.beams);
            for (rank, c) in candidates.iter().enumerate() {
                let extended = || {
                    let mut tokens = Vec::with_capacity(length + 8);
                    tokens.extend_from_slice(&l.running[c.beam].tokens);
                    tokens.push(c.token);
                    tokens
                };
                if c.token == eos {
                    // One that ends outside the best `beams` is lost.
                    if rank < s.beams {
                        l.finished.push(Hypothesis { tokens: extended(), score: c.score / penalty });
                    }
                } else if running.len() < s.beams {
                    running.push(Beam { tokens: extended(), score: c.score });
                    rows.push((i * per_sentence + c.beam) as u32);
                }
            }
            l.finished.sort_by(|a, b| b.score.total_cmp(&a.score));
            l.finished.truncate(s.beams);
            let full = l.finished.len() == s.beams;
            // With one beam the search is greedy: it stops at the first `</s>`.
            let better = |b: &Beam| s.beams > 1 && b.score / penalty > l.finished.last().unwrap().score;
            let go_on = running.first().is_some_and(|b| !full || better(b));
            if go_on {
                kept.push(i as u32);
                l.running = running;
            } else {
                rows.truncate(rows.len() - running.len());
                done[l.index] = std::mem::take(&mut l.finished);
            }
            go_on
        });
        if !live.is_empty() {
            state.reorder((kept.len() < sentences).then_some(&kept), &rows);
        }
    }
}

/// The `count` best continuations of every sentence, best first, from the log-probabilities
/// `[beams, vocabulary]` of all of them. `scores` are those of the beams, `beams / sentences` each.
///
/// Reading everything from a GPU costs more than the model. The best `count` values are inside the
/// `count` blocks with the largest maxima, so the maxima are read first and then only those blocks.
fn best(log_probs: &Tensor, scores: &[f32], sentences: usize, count: usize) -> Vec<Vec<Candidate>> {
    let &[rows, vocabulary] = log_probs.shape() else { unreachable!() };
    assert!(rows == scores.len() && vocabulary.is_multiple_of(BLOCK));
    let (blocks, beams) = (vocabulary / BLOCK, rows / sentences);
    let table = log_probs.reshape(&[rows * blocks, BLOCK]);
    let maxima = table.max_axis(-1).to_vec();
    let chosen: Vec<u32> = (0..sentences)
        .flat_map(|s| {
            let first = s * beams * blocks;
            let of_sentence = (first..first + beams * blocks).map(|b| (maxima[b] + scores[b / blocks], b as u32));
            top(of_sentence, count.min(beams * blocks)).into_iter().map(|(_, b)| b)
        })
        .collect();
    let values = table.select(&chosen).to_vec();
    let each = chosen.len() / sentences;
    (chosen.chunks_exact(each).zip(values.chunks_exact(each * BLOCK)))
        .map(|(chosen, values)| {
            let all = chosen.iter().zip(values.as_chunks::<BLOCK>().0).flat_map(|(&b, values)| {
                let score = scores[b as usize / blocks];
                values.iter().enumerate().map(move |(i, v)| (v + score, b * BLOCK as u32 + i as u32))
            });
            let candidate = |(score, at): (f32, u32)| Candidate {
                score,
                beam: at as usize / vocabulary % beams,
                token: at % vocabulary as u32,
            };
            top(all, count).into_iter().map(candidate).collect()
        })
        .collect()
}

/// The `count` largest, in descending order; of equal ones, those with the lowest index.
fn top(values: impl Iterator<Item = (f32, u32)>, count: usize) -> Vec<(f32, u32)> {
    let before = |a: &(f32, u32), b: &(f32, u32)| a.0 > b.0 || a.0 == b.0 && a.1 < b.1;
    let mut top: Vec<(f32, u32)> = Vec::with_capacity(count + 1);
    for v in values {
        if top.len() < count || before(&v, &top[count - 1]) {
            top.insert(top.partition_point(|t| before(t, &v)), v);
            top.truncate(count);
        }
    }
    top
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn best_agrees_with_sorting() {
        let mut rng = forja::Rng::new(5);
        for (sentences, beams, blocks, count) in
            [(1, 1, 1, 8), (3, 1, 9, 8), (5, 4, 20, 8), (2, 3, 1, 6), (2, 2, 3, 64)]
        {
            let vocabulary = blocks * BLOCK;
            let rows = sentences * beams;
            // Few different values, so that there are ties.
            let values: Vec<f32> = (0..rows * vocabulary).map(|_| (rng.uniform() * 300.0).round() - 300.0).collect();
            let scores: Vec<f32> = (0..rows).map(|i| -(i as f32)).collect();
            let table = Tensor::from_vec(values.clone(), &[rows, vocabulary], &forja::Device::cpu());
            let got = best(&table, &scores, sentences, count);
            for (s, got) in got.iter().enumerate() {
                let first = s * beams;
                let mut all: Vec<(f32, usize, usize)> = (first * vocabulary..(first + beams) * vocabulary)
                    .map(|i| (values[i] + scores[i / vocabulary], i / vocabulary - first, i % vocabulary))
                    .collect();
                all.sort_by(|a, b| b.0.total_cmp(&a.0));
                let scores: Vec<f32> = got.iter().map(|c| c.score).collect();
                assert_eq!(scores, all[..count].iter().map(|c| c.0).collect::<Vec<_>>());
                let mut seen = std::collections::HashSet::new();
                for c in got {
                    assert!(all.contains(&(c.score, c.beam, c.token as usize)) && seen.insert((c.beam, c.token)));
                }
            }
        }
    }
}
