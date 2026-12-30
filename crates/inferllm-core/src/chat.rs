//! A conversation: the messages so far, the template that turns them into text and the cache of
//! what the model has already read.

use crate::{Grammar, Model, Sampler, Session, Template, Tokenizer, generate_with};
use forja::{Error, Result};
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

    fn answer(&mut self, sampler: &mut Sampler, max: usize, each: impl FnMut(u32)) -> Result<Turn> {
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
        let same = self.seen.iter().zip(&ids).take_while(|(a, b)| a == b);
        let kept = same.count().min(ids.len() - 1);
        let kept = self.session.truncate(kept);
        // If it fails, only these are still in the cache.
        self.seen.truncate(kept);
        let out = generate_with(
            self.model,
            &mut self.session,
            self.tokenizer,
            sampler,
            self.grammar.as_ref(),
            &ids,
            kept,
            max.min(context - ids.len()),
            each,
        )?;
        let turn = Turn {
            text: self.tokenizer.decode(&out, false),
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
