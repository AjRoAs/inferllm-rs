//! Chat templates: the Jinja text of `tokenizer.chat_template`, rendered as transformers'
//! `apply_chat_template` does. [`crate::jinja`] says how a template that cannot be trusted is
//! contained.

mod jinja;

use inferllm_base::{Metadata, Tokenizer};
use jinja::Jinja;
use forja::io::gguf::Value as Meta;
use forja::{Error, Result};
use serde_json::{Map, Value as Json};

/// A chat template that is ready to write conversations.
pub struct Template {
    source: String,
    jinja: Jinja,
    /// Texts of the special tokens, by the names templates use.
    tokens: Vec<(&'static str, String)>,
}

fn err(m: impl std::fmt::Display) -> Error {
    Error::Format(format!("chat template: {m}"))
}

impl Template {
    /// The template of a model: see `Source::template` of inferllm-model.
    pub fn from_metadata(g: &Metadata, tokenizer: &Tokenizer) -> Result<Template> {
        let source = g.get("tokenizer.chat_template").and_then(Meta::as_str);
        let source = source.ok_or_else(|| err("the model has none"))?;
        Template::new(source, tokenizer.named_tokens(g))
    }

    /// `tokens` are the values of names such as `bos_token`.
    pub fn new(source: &str, tokens: Vec<(&'static str, String)>) -> Result<Template> {
        let jinja = Jinja::new(source).map_err(err)?;
        Ok(Template { source: source.into(), jinja, tokens })
    }

    /// As [`Template::new`], and `text` can also be one of [`names`].
    pub fn of(text: &str, tokens: Vec<(&'static str, String)>) -> Result<Template> {
        // Any text is Jinja, and one like this would be the whole prompt.
        if text.contains("{%") || text.contains("{{") {
            return Template::new(text, tokens);
        }
        let known = || names().collect::<Vec<_>>().join(", ");
        let source = named(text.trim()).ok_or_else(|| err(format!("{text:?} is not Jinja, nor one of {}", known())))?;
        Template::new(&source, tokens)
    }

    /// The Jinja text.
    pub fn source(&self) -> &str {
        &self.source
    }

    /// The text of a conversation: a list of objects with `role` and `content`. `extra` adds or
    /// replaces variables, such as `enable_thinking` or `tools`. With `answer`, the text ends where
    /// the assistant starts to write.
    pub fn render(
        &self,
        messages: &Json,
        extra: &Map<String, Json>,
        answer: bool,
    ) -> Result<String> {
        let mut vars = Map::new();
        for (name, text) in &self.tokens {
            vars.insert(name.to_string(), Json::from(text.as_str()));
        }
        vars.insert("tools".into(), Json::Null);
        vars.insert("documents".into(), Json::Null);
        vars.extend(extra.clone());
        let messages = messages
            .as_array()
            .ok_or_else(|| err("messages is not a list"))?;
        let mut messages: Vec<Json> = messages.iter().map(plain_message).collect();
        if self.source.contains("<|channel|>analysis<|message|>") {
            // That of gpt-oss refuses a call with both a thought and a text. llama.cpp leaves the thought too.
            let both = |m: &&mut Json| m["tool_calls"].as_array().is_some_and(|c| !c.is_empty()) && m["thinking"].is_string();
            messages.iter_mut().filter(both).filter_map(Json::as_object_mut).for_each(|m| drop(m.remove("content")));
        }
        if self.source.contains("List of tools: ") && !self.source.contains("tool_calls") {
            for m in &mut messages {
                lfm_calls(m)?;
            }
        }
        vars.insert("messages".into(), Json::Array(messages));
        vars.insert("add_generation_prompt".into(), answer.into());
        self.jinja.render(&vars).map_err(err)
    }
}

/// The first templates of LFM2, which most of its GGUF files have, forget the calls of an answer. They go in its text, as the
/// later ones write them.
fn lfm_calls(message: &mut Json) -> Result<()> {
    const CALLS: &str = r#"{{ content }}<|tool_call_start|>[{% for c in tool_calls %}{% set f = c.function or c %}{{ f.name }}(
        {%- for k, v in (f.arguments or {}).items() %}{{ k }}=
        {%- if v is string %}'{{ v | replace("\\", "\\\\") | replace("'", "\\'") | replace("\n", "\\n") | replace("\r", "\\r") }}'
        {%- elif v is mapping or v is iterable %}{{ v | tojson }}{% else %}{{ v }}{% endif %}
        {%- if not loop.last %}, {% endif %}{% endfor %}){% if not loop.last %}, {% endif %}{% endfor %}]<|tool_call_end|>"#;
    if message["tool_calls"].as_array().is_none_or(Vec::is_empty) {
        return Ok(());
    }
    let mut vars = message.as_object().cloned().unwrap_or_default();
    vars.entry("content").or_insert_with(|| "".into());
    message["content"] = Jinja::new(CALLS).and_then(|j| j.render(&vars)).map_err(err)?.into();
    Ok(())
}

/// What transformers does to a message first: fields without a value go away, because many templates
/// print them, and the reasoning is under each of the names that templates read.
fn plain_message(message: &Json) -> Json {
    let Json::Object(fields) = message else {
        return message.clone();
    };
    let mut fields = fields.clone();
    fields.retain(|_, v| !v.is_null());
    let names = ["reasoning_content", "thinking", "reasoning"];
    if let Some(text) = names.iter().find_map(|n| fields.get(*n)).cloned() {
        fields.entry("thinking").or_insert_with(|| text.clone());
        fields.insert("reasoning_content".into(), text);
    }
    Json::Object(fields)
}

mod named;
#[cfg(test)]
mod tests;

pub use named::{named, names};
