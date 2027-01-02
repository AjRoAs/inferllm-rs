//! A conversation: the messages so far, the template that turns them into text and the cache of
//! what the model has already read.

use crate::batch::{common, mark};
use crate::diffusion::{self, Options, diffuse};
use crate::generate_until;
use forja::{Error, Result};
use inferllm_base::{TextStream, Tokenizer};
use inferllm_grammar::Grammar;
use inferllm_model::model::{BATCH, Part};
use inferllm_model::{Model, Session};
use inferllm_sampling::Sampler;
use inferllm_template::Template;
use serde_json::{Map, Value as Json, json};

pub struct Chat<'a> {
    model: &'a Model,
    tokenizer: &'a Tokenizer,
    template: &'a Template,
    session: Session,
    /// The tokens behind the positions of `session`.
    seen: Vec<u32>,
    pub messages: Vec<Json>,
    /// Variables for the template, such as `enable_thinking`.
    pub vars: Map<String, Json>,
    /// What every answer has to follow.
    pub grammar: Option<Grammar>,
    /// For a model that writes by [diffusion](crate::diffusion).
    pub diffusion: Options,
    /// An answer ends before any of these texts.
    pub stops: Vec<String>,
}

/// What one answer took.
pub struct Turn {
    pub text: String,
    /// Tokens of the whole conversation up to the answer, and how many of them were not in the
    /// cache.
    pub prompt: usize,
    pub read: usize,
    pub tokens: usize,
}

impl<'a> Chat<'a> {
    /// A new conversation. `session` must be empty.
    pub fn new(
        model: &'a Model,
        tokenizer: &'a Tokenizer,
        template: &'a Template,
        session: Session,
    ) -> Chat<'a> {
        assert!(session.is_empty(), "a conversation starts without tokens");
        Chat {
            model,
            tokenizer,
            template,
            session,
            seen: Vec::new(),
            messages: Vec::new(),
            vars: Map::new(),
            grammar: None,
            diffusion: Options::default(),
            stops: Vec::new(),
        }
    }

    /// Adds a message without asking for an answer.
    pub fn push(&mut self, role: &str, content: &str) {
        self.messages
            .push(json!({"role": role, "content": content}));
    }

    /// Sends `text` as the user and generates up to `max` tokens of answer, calling `each` with
    /// every one. On an error the conversation stays as it was.
    pub fn send(
        &mut self,
        text: &str,
        sampler: &mut Sampler,
        max: usize,
        each: impl FnMut(u32),
    ) -> Result<Turn> {
        self.push("user", text);
        let turn = self.answer(sampler, max, each);
        match &turn {
            Ok(turn) => self.push("assistant", &turn.text),
            Err(_) => {
                self.messages.pop();
            }
        }
        turn
    }

    /// Reads `ids` up to the last position to come back to, and keeps the state there.
    fn read(&mut self, ids: &[u32], mark: Option<usize>) {
        loop {
            let from = self.session.len();
            let to = self.session.stop(mark, ids.len());
            if to == ids.len() {
                return;
            }
            for tokens in ids[from..to].chunks(BATCH) {
                let part = Part { tokens, session: &mut self.session, logits: 0 };
                forja::no_grad(|| self.model.forward_batch(None, &mut [part]));
                self.seen.extend(tokens);
            }
            self.session.keep(mark);
        }
    }

    fn answer(&mut self, sampler: &mut Sampler, max: usize, mut each: impl FnMut(u32)) -> Result<Turn> {
        if self.model.config.diffusion.is_none() {
            self.model.continues()?;
        }
        let messages = Json::Array(self.messages.clone());
        let text = self.template.render(&messages, &self.vars, true)?;
        let ids = self.tokenizer.encode_chat(&text);
        let context = self.model.config.context;
        if ids.is_empty() || ids.len() >= context {
            return Err(Error::Format(format!(
                "the conversation takes {} tokens and the model reads {context}",
                ids.len()
            )));
        }
        // What the cache already has, except for the last token: its logits are needed.
        let kept = self.session.truncate(common(&self.seen, &ids[..ids.len() - 1]));
        // If it fails, only these are still in the cache.
        self.seen.truncate(kept);
        if !self.session.can_rewind() {
            let without = self.template.render(&messages, &self.vars, false).ok();
            self.read(&ids, without.and_then(|text| mark(&ids, &self.tokenizer.encode_chat(&text))));
        }
        let read = self.session.len();
        let (mut stream, mut text) = (TextStream::new(self.stops.clone()), String::new());
        let channels = self.tokenizer.has_channels();
        let max = max.min(context - ids.len());
        let each = |id| {
            each(id);
            text += &stream.push(&self.tokenizer.bytes(id, channels));
            !stream.stopped()
        };
        if let Some(how) = self.model.config.diffusion {
            diffusion::check(how, sampler, self.grammar.is_some(), &ids)?;
            let out = diffuse(self.model, self.tokenizer, sampler, &ids, max, &self.diffusion, each)?;
            text += &stream.finish();
            return Ok(Turn { text, prompt: ids.len(), read: ids.len(), tokens: out.len() });
        }
        let out = generate_until(
            self.model,
            &mut self.session,
            self.tokenizer,
            sampler,
            self.grammar.as_ref(),
            &ids,
            read,
            max,
            each,
        )?;
        text += &stream.finish();
        // The last message is the answer: the template does not take the others.
        if let Some((_, last)) = text.rsplit_once("<|message|>").filter(|_| channels) {
            text = last.into();
        }
        for (open, close) in [("<|START_TEXT|>", "<|END_TEXT|>"), ("<|START_RESPONSE|>", "<|END_RESPONSE|>")] {
            if let Some((_, last)) = text.rsplit_once(open).filter(|_| channels) {
                text = last.strip_suffix(close).unwrap_or(last).into();
            }
        }
        let turn = Turn {
            text,
            prompt: ids.len(),
            read: ids.len() - kept,
            tokens: out.len(),
        };
        self.seen = ids;
        self.seen.extend(out);
        // The last token of a cut answer has not gone through the model.
        self.seen.truncate(self.session.len());
        Ok(turn)
    }
}
