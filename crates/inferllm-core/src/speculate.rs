//! Speculative decoding: a small draft model proposes `lookahead` tokens at a time and the target
//! model verifies all of them in a single batched pass ([`Model::forward_all`]).
//!
//! At `temperature <= 0`, accepted tokens match greedy decoding of the target model exactly,
//! producing the same sequence as [`crate::generate`]. At `temperature > 0`, rejection sampling
//! (Leviathan et al., 2023) preserves the exact target sampling distribution.

use crate::{Model, Sampler, Session, Tokenizer};
use forja::{Error, Result};

/// Statistics of a speculative decoding run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpeculativeStats {
    /// Total tokens generated (excluding EOS).
    pub tokens: usize,
    /// Total draft tokens proposed.
    pub drafted: usize,
    /// Total draft tokens accepted by the target model.
    pub accepted: usize,
    /// Number of forward passes executed on the target model (including prefill).
    pub target_steps: usize,
}

impl SpeculativeStats {
    pub fn acceptance_rate(&self) -> f64 {
        if self.drafted == 0 {
            0.0
        } else {
            self.accepted as f64 / self.drafted as f64
        }
    }
}

/// Generates up to `max` tokens after `prompt` using `draft` to propose up to `lookahead` tokens
/// per target step, calling `each` with every emitted token.
///
/// Both models must share the same vocabulary and support session rewinding
/// ([`Session::can_rewind`]).
#[allow(clippy::too_many_arguments)]
pub fn generate_speculative(
    target: &Model,
    target_session: &mut Session,
    draft: &Model,
    draft_session: &mut Session,
    tokenizer: &Tokenizer,
    sampler: &mut Sampler,
    prompt: &[u32],
    max: usize,
    lookahead: usize,
    mut each: impl FnMut(u32),
) -> Result<(Vec<u32>, SpeculativeStats)> {
    if target.vocabulary() != draft.vocabulary() {
        return Err(Error::Format(format!(
            "speculative decoding requires matching vocabularies (target {}, draft {})",
            target.vocabulary(),
            draft.vocabulary()
        )));
    }
    if sampler.remembers() {
        return Err(Error::Format("speculative decoding does not go with DRY, XTC or Mirostat".into()));
    }
    if !target_session.can_rewind() || !draft_session.can_rewind() {
        return Err(Error::Format(
            "speculative decoding requires models whose sessions can rewind".into(),
        ));
    }
    let mut stats = SpeculativeStats::default();
    let mut out = Vec::new();
    if max == 0 || prompt.is_empty() {
        return Ok((out, stats));
    }
    let lookahead = lookahead.max(1);
    let vocab = target.vocabulary();
    let greedy = sampler.is_greedy();

    forja::no_grad(|| {
        // Prefill both models on the prompt and emit the first token from target.
        let t_logits = target.forward(prompt, target_session).to_vec();
        stats.target_steps += 1;
        let _ = draft.forward(prompt, draft_session);

        let first = sampler.sample_with(&t_logits, &out, 0, None).0;
        if tokenizer.is_end(first) {
            return;
        }
        out.push(first);
        each(first);
        stats.tokens += 1;
        if out.len() >= max {
            return;
        }

        // Invariant:
        // - `target_session` has processed `[prompt, out[..out.len()-1]]`; `pending` is `out[last]`.
        // - `draft_session` is behind `out` by `draft_pending` (ending with `pending`).
        let mut pending = first;
        let mut draft_pending = vec![first];

        while out.len() < max {
            let remaining = max - out.len();
            let k_max = lookahead.min(remaining);

            // 1. Draft up to `k_max` tokens with the small model.
            let mut drafts: Vec<u32> = Vec::with_capacity(k_max);
            let mut draft_probs: Vec<Vec<f32>> = Vec::with_capacity(k_max);
            let mut draft_generated = out.clone();

            let mut d_logits = draft.forward(&draft_pending, draft_session).to_vec();
            // Position of `draft_session` right after processing `pending` (before any `drafts`).
            let draft_base = draft_session.len();
            for j in 0..k_max {
                if j > 0 {
                    d_logits = draft.forward(&[drafts[j - 1]], draft_session).to_vec();
                }
                let (d_tok, q) = if greedy {
                    (sampler.sample_with(&d_logits, &draft_generated, 0, None).0, Vec::new())
                } else {
                    let q = sampler.probs(&d_logits, &draft_generated);
                    let tok = draw_from(&q, sampler.uniform());
                    (tok, q)
                };
                drafts.push(d_tok);
                if !greedy {
                    draft_probs.push(q);
                }
                if tokenizer.is_end(d_tok) {
                    break;
                }
                draft_generated.push(d_tok);
            }

            let k = drafts.len();
            stats.drafted += k;

            // 2. Verify `[pending, d_0, ..., d_{k-1}]` in ONE target forward pass.
            let target_base = target_session.len();
            let mut verify = Vec::with_capacity(k + 1);
            verify.push(pending);
            verify.extend_from_slice(&drafts);
            let rows = target.forward_all(&verify, target_session).to_vec();
            stats.target_steps += 1;

            // 3. Accept or reject sequentially.
            let mut accepted = 0usize;
            let mut rejected = None;
            let mut hit_end = false;

            for j in 0..k {
                let row = &rows[j * vocab..(j + 1) * vocab];
                let d_tok = drafts[j];
                if greedy {
                    let t_tok = sampler.sample_with(row, &out, 0, None).0;
                    if t_tok == d_tok {
                        accepted += 1;
                        stats.accepted += 1;
                        if tokenizer.is_end(d_tok) {
                            hit_end = true;
                            break;
                        }
                        out.push(d_tok);
                        each(d_tok);
                        stats.tokens += 1;
                        if out.len() >= max {
                            hit_end = true;
                            break;
                        }
                    } else {
                        rejected = Some(t_tok);
                        break;
                    }
                } else {
                    let p = sampler.probs(row, &out);
                    let q = &draft_probs[j];
                    let pj = p[d_tok as usize];
                    let qj = q[d_tok as usize];
                    let accept = (qj <= 0.0 && pj > 0.0) || sampler.uniform() * qj < pj;
                    if accept {
                        accepted += 1;
                        stats.accepted += 1;
                        if tokenizer.is_end(d_tok) {
                            hit_end = true;
                            break;
                        }
                        out.push(d_tok);
                        each(d_tok);
                        stats.tokens += 1;
                        if out.len() >= max {
                            hit_end = true;
                            break;
                        }
                    } else {
                        let t_tok = sample_residual(&p, q, sampler.uniform());
                        rejected = Some(t_tok);
                        break;
                    }
                }
            }

            if hit_end {
                target_session.truncate(target_base + 1 + accepted);
                draft_session.truncate(draft_base + accepted);
                break;
            }

            if let Some(t_tok) = rejected {
                // Rewind both caches to keep `pending` + the `accepted` draft tokens.
                target_session.truncate(target_base + 1 + accepted);
                draft_session.truncate(draft_base + accepted);
                if tokenizer.is_end(t_tok) {
                    break;
                }
                out.push(t_tok);
                each(t_tok);
                stats.tokens += 1;
                if out.len() >= max {
                    break;
                }
                pending = t_tok;
                draft_pending = vec![t_tok];
            } else {
                // All `k` drafts accepted! Sample the bonus token from row `k`.
                let bonus_row = &rows[k * vocab..(k + 1) * vocab];
                let bonus = if greedy {
                    sampler.sample_with(bonus_row, &out, 0, None).0
                } else {
                    let p = sampler.probs(bonus_row, &out);
                    draw_from(&p, sampler.uniform())
                };
                if tokenizer.is_end(bonus) {
                    break;
                }
                out.push(bonus);
                each(bonus);
                stats.tokens += 1;
                if out.len() >= max {
                    break;
                }
                // `target_session` already has `d_{k-1}`; `draft_session` still needs `d_{k-1}`
                // followed by `bonus`.
                pending = bonus;
                draft_pending = vec![drafts[k - 1], bonus];
            }
        }
    });

    Ok((out, stats))
}

fn draw_from(probs: &[f32], mut u: f32) -> u32 {
    let mut last = 0u32;
    for (i, &p) in probs.iter().enumerate() {
        if p > 0.0 {
            last = i as u32;
            if u < p {
                return last;
            }
            u -= p;
        }
    }
    last
}

fn sample_residual(p: &[f32], q: &[f32], u: f32) -> u32 {
    let mut residual = vec![0.0f32; p.len()];
    let mut sum = 0.0f32;
    for i in 0..p.len() {
        let d = (p[i] - q[i]).max(0.0);
        residual[i] = d;
        sum += d;
    }
    if sum > 0.0 {
        for x in &mut residual {
            *x /= sum;
        }
        draw_from(&residual, u)
    } else {
        draw_from(p, u)
    }
}
