//! The texts of a model that writes by [diffusion](crate::diffusion). They have no cache: every step reads them whole.

use super::{Batch, Event, Pass, Working};
use crate::diffusion::Canvas;
use inferllm_model::Model;
use std::sync::Arc;

pub(super) struct Painting {
    pub id: u64,
    pub canvas: Canvas,
    pub ignore_end: bool,
    /// The model with the strengths of its adapters, if they are not the ones of the batch.
    pub model: Option<Arc<Model>>,
    pub started: bool,
}

impl Painting {
    pub fn working(&self) -> Working {
        let (prompt, generated) = (self.canvas.prompt(), self.canvas.told());
        Working { id: self.id, prompt, generated, left: self.canvas.tokens().len() - prompt - generated }
    }
}

impl Batch<'_> {
    /// [`Batch::step`] for these: a step of each one that has a slot.
    // shortcut: each text goes in a pass of its own, join them in one if a server has many at once.
    pub(super) fn paint(&mut self) -> Vec<(u64, Event)> {
        let (mut events, mut pass, whole) = (Vec::new(), Pass::default(), self.model);
        for p in self.paintings.iter_mut().take(self.slots.len()) {
            let id = p.id;
            if !std::mem::replace(&mut p.started, true) {
                events.push((id, Event::Start { cached: 0 }));
                pass.read += p.canvas.prompt();
            }
            pass.writing += usize::from(p.canvas.told() > 0);
            pass.busy += 1;
            pass.longest = pass.longest.max(p.canvas.tokens().len());
            let model = p.model.as_deref().unwrap_or(whole);
            let last = match forja::attempt(|| p.canvas.step(model).map(<[u32]>::to_vec)).and_then(|done| done) {
                Ok(new) => {
                    let end = new.iter().position(|&t| !p.ignore_end && self.tokenizer.is_end(t));
                    events.extend(new[..end.unwrap_or(new.len())].iter().map(|&t| (id, Event::Token(t))));
                    match end {
                        Some(_) => Event::End,
                        None if p.canvas.is_over() => Event::Length,
                        None => continue,
                    }
                }
                Err(e) => Event::Failed(e.to_string()),
            };
            events.push((id, last));
        }
        let over = |id: u64| events.iter().any(|(i, e)| *i == id && matches!(e, Event::End | Event::Length | Event::Failed(_)));
        self.paintings.retain(|p| !over(p.id));
        self.last = pass;
        events
    }
}
