//! Calls to tools as the families of models write them when it is not the JSON of [`parts`](super::parts): what their
//! chat templates make of a call.

use super::parts::{TOOL_CALL, TOOL_CALLS, object};
use super::*;

const DEEPSEEK: &str = "<｜tool▁calls▁begin｜>";
const DEEPSEEK_3_2: &str = "<｜DSML｜function_calls>";
const KIMI: &str = "<|tool_calls_section_begin|>";
const MINIMAX: &str = "<minimax:tool_call>";
const GEMMA: &str = "<|tool_call>";
const LFM: &str = "<|tool_call_start|>";
const QUOTE: &str = "<|\"|>";

/// What announces calls.
pub(super) const MARKS: [&str; 8] = [TOOL_CALL, TOOL_CALLS, DEEPSEEK, DEEPSEEK_3_2, KIMI, MINIMAX, GEMMA, LFM];
/// What goes around the thinking.
pub(super) const THINKING: [(&str, &str); 4] =
    [("<think>", "</think>"), ("[THINK]", "[/THINK]"), ("<|channel>thought\n", "<channel|>"), (SECTIONS[0].0, SECTIONS[0].1)];
/// The rest of what has to be seen to read all those, which in many models are tokens of control.
pub(super) const SIGNS: [&str; 17] = [
    "</tool_call>", "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>", "[ARGS]", "[CALL_ID]", "<｜tool▁calls▁end｜>",
    "<｜tool▁call▁begin｜>", "<｜tool▁call▁end｜>", "<｜tool▁sep｜>", "<|tool_calls_section_end|>", "<|tool_call_begin|>",
    "<|tool_call_end|>", "<|tool_call_argument_begin|>", "<tool_call|>", QUOTE,
];

/// What starts the answer of gpt-oss: a channel, or the tool that it calls. Its template ends before either of them.
pub(super) const CHANNELS: [&str; 2] = ["<|channel|>", "to=functions."];
/// The tokens of control that separate its messages.
pub(super) const MESSAGES: [&str; 5] = ["<|channel|>", "<|message|>", "<|constrain|>", "<|start|>", "<|end|>"];

/// The answers of Cohere, all of whose parts are inside of something: North's text in `TEXT`, and that of Command R7B and
/// A in `RESPONSE`.
pub(super) const SECTIONS: [(&str, &str, Section); 4] = [
    ("<|START_THINKING|>", "<|END_THINKING|>", Section::Thinking),
    ("<|START_TEXT|>", "<|END_TEXT|>", Section::Text),
    ("<|START_RESPONSE|>", "<|END_RESPONSE|>", Section::Text),
    ("<|START_ACTION|>", "<|END_ACTION|>", Section::Calls),
];

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Section {
    Thinking,
    Text,
    Calls,
}

/// The calls of a whole `ACTION`, if all of it is that.
pub(super) fn actions(text: &str, defs: &[ToolDef]) -> Option<Vec<(String, Json)>> {
    let all: Vec<Json> = serde_json::from_str(text).ok()?;
    let one = |call: Json| {
        let name = call["tool_name"].as_str().filter(|name| defs.iter().any(|t| t.name == *name))?;
        Some((name.to_string(), object(call["parameters"].clone())?))
    };
    all.into_iter().map(one).collect::<Option<Vec<_>>>().filter(|all| !all.is_empty())
}

/// What a message of gpt-oss is.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Channel {
    Thinking,
    Text,
    /// A call to this tool.
    Call(String),
}

/// From the head of a message, which ends before `<|message|>`. The tool can be before the channel or after it.
pub(super) fn channel(head: &str, defs: &[ToolDef]) -> Channel {
    let to = head.split_once("to=").map(|(_, to)| to.split(|c: char| c.is_whitespace() || c == '<').next().unwrap_or_default());
    match to.filter(|&to| to != "assistant") {
        Some(to) => match to.strip_prefix("functions.").filter(|name| defs.iter().any(|t| t.name == *name)) {
            Some(name) => Channel::Call(name.into()),
            // For a tool of its own or that is not there, which the person does not read.
            None => Channel::Thinking,
        },
        None => match head.rsplit_once("<|channel|>").is_some_and(|(_, name)| name.trim_start().starts_with("analysis")) {
            true => Channel::Thinking,
            false => Channel::Text,
        },
    }
}

/// Arguments inside others.
const MAX_DEPTH: usize = 64;

/// Why there are no calls: the text is not whole, or it is something else.
pub(super) enum Stop {
    More,
    No,
}

type Read<T> = Result<T, Stop>;

/// What is left of a text, and whether nothing follows it.
struct Left<'a>(&'a str, bool);

/// The calls that follow `mark`, and the length of their text. At the `end` it is never [`Stop::More`].
pub(super) fn read(mark: &str, text: &str, defs: &[ToolDef], end: bool) -> Read<(Vec<(String, Json)>, usize)> {
    let mut left = Left(text, end);
    let calls = match mark {
        TOOL_CALL => vec![left.tagged_call(defs)?],
        TOOL_CALLS => {
            let (name, stop) = left.name(&["[ARGS]", "[CALL_ID]"], defs)?;
            if stop == 1 {
                left.until("[ARGS]")?;
            }
            vec![(name, left.json()?)]
        }
        DEEPSEEK => left.many("<｜tool▁call▁begin｜>", "<｜tool▁calls▁end｜>", |left| {
            // The name of V3.1 goes where the others have the kind of tool.
            let old = left.either(&["function<｜tool▁sep｜>"])?.is_some();
            let (name, _) = left.name(&[if old { "\n" } else { "<｜tool▁sep｜>" }], defs)?;
            if old {
                left.word("```json")?;
            }
            let input = left.json()?;
            if old {
                left.word("```")?;
            }
            left.close("<｜tool▁call▁end｜>")?;
            Ok((name, input))
        })?,
        KIMI => left.many("<|tool_call_begin|>", "<|tool_calls_section_end|>", |left| {
            left.word("functions.")?;
            let (name, _) = left.name(&[":"], defs)?;
            if left.until("<|tool_call_argument_begin|>")?.contains(|c: char| !c.is_ascii_digit()) {
                return Err(Stop::No);
            }
            let input = left.json()?;
            left.close("<|tool_call_end|>")?;
            Ok((name, input))
        })?,
        MINIMAX => left.many("<invoke name=\"", "</minimax:tool_call>", |left| left.invoked("", defs))?,
        DEEPSEEK_3_2 => left.many("<｜DSML｜invoke name=\"", "</｜DSML｜function_calls>", |left| left.invoked("｜DSML｜", defs))?,
        GEMMA => {
            left.word("call:")?;
            let (name, _) = left.name(&["{"], defs)?;
            let input = left.gemma_object(0)?;
            left.close("<tool_call|>")?;
            vec![(name, input)]
        }
        LFM => {
            left.word("[")?;
            let mut calls = Vec::new();
            loop {
                calls.push(left.python_call(defs)?);
                if left.next(&[",", "]"])?.ok_or(Stop::No)? == 1 {
                    break;
                }
            }
            left.close("<|tool_call_end|>")?;
            calls
        }
        _ => return Err(Stop::No),
    };
    Ok((calls, text.len() - left.0.len()))
}

impl<'a> Left<'a> {
    fn no_more<T>(&self) -> Read<T> {
        Err(if self.1 { Stop::No } else { Stop::More })
    }

    /// Takes the one of `words` that comes, if any does.
    fn either(&mut self, words: &[&str]) -> Read<Option<usize>> {
        if let Some((i, rest)) = words.iter().enumerate().find_map(|(i, w)| Some((i, self.0.strip_prefix(w)?))) {
            self.0 = rest;
            return Ok(Some(i));
        }
        if !self.1 && words.iter().any(|w| w.starts_with(self.0)) {
            return Err(Stop::More);
        }
        Ok(None)
    }

    /// The same, after blanks.
    fn next(&mut self, words: &[&str]) -> Read<Option<usize>> {
        self.0 = self.0.trim_start();
        self.either(words)
    }

    fn word(&mut self, word: &str) -> Read<()> {
        self.next(&[word])?.map(drop).ok_or(Stop::No)
    }

    /// A word that closes something, without which a text can end.
    fn close(&mut self, word: &str) -> Read<()> {
        self.0 = self.0.trim_start();
        if self.1 && word.starts_with(self.0) {
            self.0 = "";
            return Ok(());
        }
        self.word(word)
    }

    fn until(&mut self, word: &str) -> Read<&'a str> {
        let Some((text, rest)) = self.0.split_once(word) else { return self.no_more() };
        self.0 = rest;
        Ok(text)
    }

    /// The name of a tool before one of `stops`, and which one. What cannot be one is known as soon as it comes.
    fn name(&mut self, stops: &[&str], defs: &[ToolDef]) -> Read<(String, usize)> {
        self.0 = self.0.trim_start();
        let mut more = false;
        for name in defs.iter().map(|t| &t.name[..]) {
            if let Some(rest) = self.0.strip_prefix(name) {
                let mut rest = Left(rest, self.1);
                match rest.either(stops) {
                    Ok(Some(stop)) => {
                        self.0 = rest.0;
                        return Ok((name.to_string(), stop));
                    }
                    Err(Stop::More) => more = true,
                    _ => {}
                }
            }
            more |= name.starts_with(self.0);
        }
        if more { self.no_more() } else { Err(Stop::No) }
    }

    /// Arguments in JSON.
    fn json(&mut self) -> Read<Json> {
        self.0 = self.0.trim_start();
        let mut all = serde_json::Deserializer::from_str(self.0).into_iter::<Json>();
        match all.next() {
            Some(Ok(v)) => {
                self.0 = &self.0[all.byte_offset()..];
                object(v).ok_or(Stop::No)
            }
            Some(Err(e)) if !e.is_eof() => Err(Stop::No),
            _ => self.no_more(),
        }
    }

    /// Calls that start with `open` until `close`.
    fn many(
        &mut self,
        open: &str,
        close: &str,
        mut one: impl FnMut(&mut Self) -> Read<(String, Json)>,
    ) -> Read<Vec<(String, Json)>> {
        let mut calls = Vec::new();
        loop {
            match self.next(&[open, close])? {
                Some(0) => calls.push(one(self)?),
                None if calls.is_empty() => return Err(Stop::No),
                Some(_) if !calls.is_empty() => return Ok(calls),
                None if self.1 && close.starts_with(self.0) => {
                    self.0 = "";
                    return Ok(calls);
                }
                _ => return Err(Stop::No),
            }
        }
    }

    /// The name and the arguments of MiniMax, and of DeepSeek V3.2 with its own sign in each tag.
    fn invoked(&mut self, sign: &str, defs: &[ToolDef]) -> Read<(String, Json)> {
        let (name, _) = self.name(&["\">"], defs)?;
        let mut input = Map::new();
        let (open, close) = (format!("<{sign}parameter name=\""), format!("</{sign}parameter>"));
        while self.next(&[&open, &format!("</{sign}invoke>")])?.ok_or(Stop::No)? == 0 {
            let (key, kind) = self.until(">")?.split_once('"').ok_or(Stop::No)?;
            let text = self.until(&close)?;
            let value = match kind.trim() {
                "string=\"true\"" => text.into(),
                "string=\"false\"" => serde_json::from_str(text).map_err(|_| Stop::No)?,
                _ => typed(text, key, &name, defs),
            };
            input.insert(key.into(), value);
        }
        Ok((name, input.into()))
    }

    /// Those of Qwen3-Coder and Qwen3.5, and those of GLM.
    fn tagged_call(&mut self, defs: &[ToolDef]) -> Read<(String, Json)> {
        let mut input = Map::new();
        if self.next(&["<function="])?.is_some() {
            let (name, _) = self.name(&[">"], defs)?;
            while self.next(&["<parameter=", "</function>"])?.ok_or(Stop::No)? == 0 {
                let key = self.until(">")?;
                if key.contains(['<', '\n']) {
                    return Err(Stop::No);
                }
                let text = self.until("</parameter>")?;
                let text = text.strip_prefix('\n').unwrap_or(text);
                input.insert(key.into(), typed(text.strip_suffix('\n').unwrap_or(text), key, &name, defs));
            }
            self.close(TOOL_CLOSE)?;
            return Ok((name, input.into()));
        }
        let (name, stop) = self.name(&["\n", "<arg_key>", TOOL_CLOSE], defs)?;
        let mut more = match stop {
            0 => self.next(&["<arg_key>", TOOL_CLOSE])?.ok_or(Stop::No)? == 0,
            stop => stop == 1,
        };
        while more {
            let key = self.until("</arg_key>")?;
            self.word("<arg_value>")?;
            let text = self.until("</arg_value>")?;
            input.insert(key.into(), typed(text, key, &name, defs));
            more = self.next(&["<arg_key>", TOOL_CLOSE])?.ok_or(Stop::No)? == 0;
        }
        Ok((name, input.into()))
    }

    /// Gemma's arguments, after their `{`: `{a:1,b:[<|"|>text<|"|>]}`.
    fn gemma_object(&mut self, depth: usize) -> Read<Json> {
        let mut all = Map::new();
        if self.next(&["}"])?.is_some() {
            return Ok(all.into());
        }
        loop {
            let key = if self.next(&[QUOTE])?.is_some() {
                let key = self.until(QUOTE)?;
                self.word(":")?;
                key
            } else {
                self.until(":")?.trim()
            };
            if key.is_empty() || key.contains([',', '{', '}', '[', ']']) {
                return Err(Stop::No);
            }
            all.insert(key.into(), self.gemma_value(depth + 1)?);
            if self.next(&[",", "}"])?.ok_or(Stop::No)? == 1 {
                return Ok(all.into());
            }
        }
    }

    fn gemma_value(&mut self, depth: usize) -> Read<Json> {
        if depth > MAX_DEPTH {
            return Err(Stop::No);
        }
        match self.next(&[QUOTE, "{", "["])? {
            Some(0) => Ok(self.until(QUOTE)?.into()),
            Some(1) => self.gemma_object(depth),
            Some(_) => {
                let mut all = Vec::new();
                if self.next(&["]"])?.is_some() {
                    return Ok(all.into());
                }
                loop {
                    all.push(self.gemma_value(depth + 1)?);
                    if self.next(&[",", "]"])?.ok_or(Stop::No)? == 1 {
                        return Ok(all.into());
                    }
                }
            }
            None => {
                let Some(end) = self.0.find([',', '}', ']']) else { return self.no_more() };
                let (text, rest) = self.0.split_at(end);
                self.0 = rest;
                match text.trim() {
                    // As its template writes it, which is Python's name.
                    "None" => Ok(Json::Null),
                    text => serde_json::from_str(text).map_err(|_| Stop::No),
                }
            }
        }
    }

    /// A call as in Python, all of whose arguments have a name: `f(a=1, b='text')`.
    fn python_call(&mut self, defs: &[ToolDef]) -> Read<(String, Json)> {
        let (name, _) = self.name(&["("], defs)?;
        let mut input = Map::new();
        if self.next(&[")"])?.is_some() {
            return Ok((name, input.into()));
        }
        loop {
            let key = self.until("=")?.trim();
            if key.is_empty() || key.contains(|c: char| c.is_whitespace() || "'\"()[]{},:".contains(c)) {
                return Err(Stop::No);
            }
            input.insert(key.into(), self.python_value(0)?);
            if self.next(&[",", ")"])?.ok_or(Stop::No)? == 1 {
                return Ok((name, input.into()));
            }
        }
    }

    /// A literal of Python, or of JSON.
    fn python_value(&mut self, depth: usize) -> Read<Json> {
        if depth > MAX_DEPTH {
            return Err(Stop::No);
        }
        match self.next(&["'", "\"", "[", "{"])? {
            Some(0) => self.python_text('\''),
            Some(1) => self.python_text('"'),
            Some(2) => {
                let mut all = Vec::new();
                if self.next(&["]"])?.is_some() {
                    return Ok(all.into());
                }
                loop {
                    all.push(self.python_value(depth + 1)?);
                    if self.next(&[",", "]"])?.ok_or(Stop::No)? == 1 {
                        return Ok(all.into());
                    }
                }
            }
            Some(_) => {
                let mut all = Map::new();
                if self.next(&["}"])?.is_some() {
                    return Ok(all.into());
                }
                loop {
                    let Json::String(key) = self.python_value(depth + 1)? else { return Err(Stop::No) };
                    self.word(":")?;
                    all.insert(key, self.python_value(depth + 1)?);
                    if self.next(&[",", "}"])?.ok_or(Stop::No)? == 1 {
                        return Ok(all.into());
                    }
                }
            }
            None => {
                let Some(end) = self.0.find([',', ')', ']', '}']) else { return self.no_more() };
                let (text, rest) = self.0.split_at(end);
                self.0 = rest;
                match text.trim() {
                    "None" => Ok(Json::Null),
                    "True" => Ok(true.into()),
                    "False" => Ok(false.into()),
                    text => serde_json::from_str(text).map_err(|_| Stop::No),
                }
            }
        }
    }

    /// The rest of a text until its `quote`, read as one of JSON.
    fn python_text(&mut self, quote: char) -> Read<Json> {
        let mut json = String::from("\"");
        let mut chars = self.0.char_indices();
        while let Some((i, c)) = chars.next() {
            match c {
                '\\' => match chars.next() {
                    Some((_, '\'')) => json.push('\''),
                    Some((_, c)) => {
                        // Python leaves the sign in front of what means nothing.
                        json.push_str(if "\"\\/bfnrtu".contains(c) { "\\" } else { "\\\\" });
                        json.push(c);
                    }
                    None => break,
                },
                c if c == quote => {
                    self.0 = &self.0[i + c.len_utf8()..];
                    return serde_json::from_str(&(json + "\"")).map_err(|_| Stop::No);
                }
                '"' => json.push_str("\\\""),
                c if c.is_control() => json.push_str(&format!("\\u{:04x}", c as u32)),
                c => json.push(c),
            }
        }
        self.no_more()
    }
}

const TOOL_CLOSE: &str = "</tool_call>";

/// The value of an argument that the model writes without quotes if it is a text: what its schema says decides.
fn typed(text: &str, key: &str, tool: &str, defs: &[ToolDef]) -> Json {
    let schema = defs.iter().find(|t| t.name == tool).map(|t| &t.parameters["properties"][key]);
    let mut kinds = Vec::new();
    let mut add = |schema: &Json| match &schema["type"] {
        Json::String(one) => kinds.push(one.clone()),
        Json::Array(all) => kinds.extend(all.iter().filter_map(Json::as_str).map(str::to_string)),
        // Without a type, its values have one.
        _ => kinds.extend(schema["enum"].as_array().into_iter().flatten().map(|v| kind_of(v).to_string())),
    };
    if let Some(schema) = schema {
        add(schema);
        ["anyOf", "oneOf"].iter().filter_map(|of| schema[*of].as_array()).flatten().for_each(add);
    }
    let is = |kind: &str| kinds.iter().any(|k| k == kind);
    let value = serde_json::from_str::<Json>(text).ok().filter(|v| {
        let kind = kind_of(v);
        // One that is not of its type is not for this to decide.
        kinds.is_empty() || is(kind) || kind == "integer" && is("number") || !is("string")
    });
    value.unwrap_or_else(|| text.into())
}

fn kind_of(v: &Json) -> &'static str {
    match v {
        Json::Null => "null",
        Json::Bool(_) => "boolean",
        Json::Number(n) if n.is_f64() => "number",
        Json::Number(_) => "integer",
        Json::String(_) => "string",
        Json::Array(_) => "array",
        Json::Object(_) => "object",
    }
}
