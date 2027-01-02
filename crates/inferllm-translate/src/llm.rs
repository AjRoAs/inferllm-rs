//! Language models that translate when they are asked to: Hy-MT2 and Index-Translate, run by
//! inferllm-core. Here are only their prompts, which are those of their authors.

use crate::Error;
use crate::languages::{codes, names};
use forja::Setup;
use forja::io::gguf::Value;
use inferllm_core::{Model, Sampler, Source, Template, Tokenizer, generate};
use serde_json::{Map, Value as Json, json};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    HyMt2,
    IndexTranslate,
}

impl Kind {
    /// That of a GGUF file. In a directory it would read the weights too.
    pub fn of(path: &Path) -> Result<Kind, Error> {
        Kind::named(&Source::open(path, &Setup::default())?, path)
    }

    fn named(source: &Source, path: &Path) -> Result<Kind, Error> {
        match source.metadata.get("general.architecture").and_then(Value::as_str) {
            Some("hunyuan-dense") => Ok(Kind::HyMt2),
            Some("qwen35") => Ok(Kind::IndexTranslate),
            other => {
                let other = other.unwrap_or("unknown");
                Err(Error::Model(format!("{}: {other} is not a translation model", path.display())))
            }
        }
    }

    /// The codes of its languages.
    pub fn languages(self) -> Vec<&'static str> {
        codes(self == Kind::HyMt2)
    }

    /// The names of a language in English and in Chinese.
    fn language(self, code: &str, path: &Path) -> Result<(&'static str, &'static str), Error> {
        let unknown = || Error::Language { code: code.into(), model: path.into() };
        names(code, self == Kind::HyMt2).ok_or_else(unknown)
    }
}

/// What a translation has to take into account.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Hints {
    /// Terms of the text and their translations.
    pub terms: Vec<(String, String)>,
    /// What comes before the text, which is not translated.
    pub context: String,
}

pub struct Llm {
    pub kind: Kind,
    model: Model,
    tokenizer: Tokenizer,
    template: Template,
    /// The languages in English and in Chinese.
    from: (&'static str, &'static str),
    to: (&'static str, &'static str),
}

/// Tokens that a text and its translation may take together.
const CONTEXT: usize = 4096;

impl Llm {
    /// Opens a directory of Hugging Face or a GGUF file.
    pub fn open(path: &Path, from: &str, to: &str, setup: &Setup) -> Result<Llm, Error> {
        let source = Source::open(path, setup)?;
        let kind = Kind::named(&source, path)?;
        let (from, to) = (kind.language(from, path)?, kind.language(to, path)?);
        let (tokenizer, template) = (source.tokenizer()?, source.template()?);
        let model = source.place(setup, CONTEXT, None)?.load()?;
        Ok(Llm { kind, model, tokenizer, template, from, to })
    }

    /// Changes the languages. `path` is that of the model, for the error.
    pub(crate) fn between(&mut self, from: &str, to: &str, path: &Path) -> Result<(), Error> {
        (self.from, self.to) = (self.kind.language(from, path)?, self.kind.language(to, path)?);
        Ok(())
    }

    /// What the model is asked.
    pub fn request(&self, text: &str, hints: &Hints) -> String {
        match self.kind {
            Kind::HyMt2 if *hints == Hints::default() => {
                let to = self.to.0;
                format!(
                    "Translate the following text into {to}. Note that you should only output the translated result \
                     without any additional explanation:\n\n{text}"
                )
            }
            // In Chinese: with the English form it copies the context into the translation and forgets
            // some terms.
            Kind::HyMt2 => {
                let to = self.to.1;
                let mut out = String::new();
                if !hints.terms.is_empty() {
                    out.push_str("参考下面的翻译：\n");
                    hints.terms.iter().for_each(|(a, b)| out.push_str(&format!("{a} 翻译成 {b}\n")));
                }
                if hints.context.is_empty() {
                    out + &format!("将以下文本翻译为{to}，注意只需要输出翻译后的结果，不要额外解释：\n\n{text}")
                } else {
                    let context = &hints.context;
                    out + &format!(
                        "【背景信息】\n{context}\n\n请结合背景信息将以下文本翻译为{to}。\n\n【待翻译文本】\n{text}"
                    )
                }
            }
            Kind::IndexTranslate => {
                let (from, to) = (self.from.1, self.to.1);
                if *hints == Hints::default() {
                    return format!("请将以下{from}文本翻译为{to}，直接输出翻译结果，不要进行任何解释。\n\n{text}");
                }
                let mut rules = Vec::new();
                if !hints.terms.is_empty() {
                    let terms: Vec<String> = hints.terms.iter().map(|(a, b)| format!("{a}→{b}")).collect();
                    rules.push(format!("【硬性要求】专名/术语对照: {}", terms.join("、")));
                }
                if !hints.context.is_empty() {
                    // «Context (what comes before, only for reference, do not translate it)».
                    rules.push(format!("【注意】语境（上文，仅供参考，不要翻译）：{}", hints.context));
                }
                let rules: Vec<String> = rules.iter().enumerate().map(|(i, r)| format!("{}. {r}", i + 1)).collect();
                format!(
                    "请将以下{from}文本翻译成{to}，并且严格遵循所有约束要求。\n\n【源文】\n{text}\n\n【约束要求】\n{}\n\n\
                     只输出译文，不要有任何额外说明。",
                    rules.join("\n")
                )
            }
        }
    }

    pub fn encode(&self, text: &str, hints: &Hints) -> Result<Vec<u32>, Error> {
        let messages = json!([{"role": "user", "content": self.request(text, hints)}]);
        let vars: Map<String, Json> = [("enable_thinking".to_string(), Json::Bool(false))].into_iter().collect();
        Ok(self.tokenizer.encode_chat(&self.template.render(&messages, &vars, true)?))
    }

    /// Tokens of a text on its own.
    pub fn length(&self, text: &str) -> usize {
        self.tokenizer.encode_raw(text, false).len()
    }

    /// The most likely answer, token by token, of up to `most`.
    pub fn answer(&self, tokens: &[u32], most: usize) -> Result<Vec<u32>, Error> {
        let limit = self.model.config.context.min(2 * CONTEXT);
        if tokens.len() >= limit {
            return Err(Error::TooLong { tokens: tokens.len(), limit });
        }
        let mut session = self.model.session(None);
        let most = most.min(limit - tokens.len());
        Ok(generate(&self.model, &mut session, &self.tokenizer, &mut Sampler::greedy(), tokens, most, |_| {}))
    }

    pub fn decode(&self, tokens: &[u32]) -> String {
        self.tokenizer.decode(tokens, false).trim().to_string()
    }
}
