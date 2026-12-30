//! Anthropic's API: `/v1/messages`, whole or in streaming, and `/v1/messages/count_tokens`. A request becomes one
//! of `/v1/chat/completions`, and takes the same other options.

use super::*;

const PATH: &str = "/v1/messages";
const COUNT: &str = "/v1/messages/count_tokens";

pub(super) fn is(path: &str) -> bool {
    path == PATH || path == COUNT
}

impl Refusal {
    /// As Anthropic writes it.
    pub(super) fn anthropic(&self) -> Json {
        let kind = match self.0 {
            401 => "authentication_error",
            403 => "permission_error",
            404 => "not_found_error",
            503 => "overloaded_error",
            500.. => "api_error",
            _ => "invalid_request_error",
        };
        json!({"type": "error", "error": {"type": kind, "message": self.1}})
    }
}

/// The blocks of a content: a text is one.
fn blocks(content: Option<&Json>, of: &str) -> Result<Vec<Json>, Refusal> {
    match content {
        None | Some(Json::Null) => Ok(Vec::new()),
        Some(Json::String(text)) => Ok(vec![json!({"type": "text", "text": text})]),
        Some(Json::Array(all)) if all.iter().all(Json::is_object) => Ok(all.clone()),
        Some(_) => bad(format!("{of} must be a text or a list of blocks")),
    }
}

fn text_of<'a>(block: &'a Json, field: &str) -> Result<&'a str, Refusal> {
    match block[field].as_str() {
        Some(text) => Ok(text),
        None => bad(format!("a block of type {} needs a text in {field}", block["type"])),
    }
}

/// The text of some blocks, which cannot have anything else.
fn only_text(blocks: &[Json], of: &str) -> Result<String, Refusal> {
    let one = |block: &Json| match block["type"].as_str() {
        Some("text") => text_of(block, "text").map(str::to_string),
        _ => bad(format!("a block of type {} in {of} is not supported", block["type"])),
    };
    blocks.iter().map(one).collect()
}

/// Claude Code starts the system prompt with a stamp that changes in each request, and nothing after it would be
/// found in the cache. llama.cpp writes the same in its place.
fn steady(text: &str) -> String {
    let stamp = text.starts_with("x-anthropic-billing-header:").then(|| text.find("cch=")).flatten();
    match stamp.map(|at| at + 4) {
        Some(at) if text.as_bytes().get(at + 5) == Some(&b';') && text.is_char_boundary(at + 5) => {
            format!("{}fffff{}", &text[..at], &text[at + 5..])
        }
        _ => text.to_string(),
    }
}

/// The messages of OpenAI's API that one of Anthropic's is.
fn messages(message: &Json, out: &mut Vec<Json>) -> Result<(), Refusal> {
    let role = match message["role"].as_str() {
        Some(role @ ("user" | "assistant" | "system")) => role,
        _ => return bad("the role of a message must be user, assistant or system"),
    };
    let (mut said, mut thought, mut calls) = (Vec::new(), String::new(), Vec::new());
    for block in blocks(message.get("content"), "the content of a message")? {
        match (block["type"].as_str(), role) {
            (Some("text"), _) => said.push(block),
            (Some("thinking"), "assistant") => thought += text_of(&block, "thinking")?,
            // Only its author can read it.
            (Some("redacted_thinking"), "assistant") => {}
            (Some("tool_use"), "assistant") => {
                let input = block.get("input").filter(|input| input.is_object());
                let Some(input) = input else { return bad("the input of a tool_use must be an object") };
                calls.push(json!({"id": text_of(&block, "id")?, "type": "function",
                    "function": {"name": text_of(&block, "name")?, "arguments": input.to_string()}}));
            }
            // The results go before the text that comes with them.
            (Some("tool_result"), "user") => {
                let content = only_text(&blocks(block.get("content"), "the content of a tool_result")?, "a tool_result")?;
                out.push(json!({"role": "tool", "tool_call_id": text_of(&block, "tool_use_id")?, "content": content}));
            }
            _ => return bad(format!("a block of type {} is not supported in a message of {role}", block["type"])),
        }
    }
    if said.is_empty() && thought.is_empty() && calls.is_empty() {
        return Ok(());
    }
    let mut new = json!({"role": role, "content": only_text(&said, "a message")?});
    if !thought.is_empty() {
        new["reasoning_content"] = thought.into();
    }
    if !calls.is_empty() {
        new["tool_calls"] = calls.into();
    }
    out.push(new);
    Ok(())
}

/// The same request for `/v1/chat/completions`.
fn converted(mut body: Map<String, Json>) -> Result<Map<String, Json>, Refusal> {
    let mut take = |name: &str| body.remove(name).filter(|v| !v.is_null());
    for name in ["mcp_servers", "container", "n"] {
        if take(name).is_some_and(|v| v != json!([]) && v != json!(1)) {
            return bad(format!("{name} is not supported"));
        }
    }
    let mut all = Vec::new();
    if let Some(system) = take("system") {
        let mut system = blocks(Some(&system), "system")?;
        for block in &mut system {
            if let Some(text) = block["text"].as_str() {
                block["text"] = steady(text).into();
            }
        }
        all.push(json!({"role": "system", "content": only_text(&system, "system")?}));
    }
    let Some(Json::Array(given)) = take("messages") else {
        return bad("messages must be a list");
    };
    if given.last().is_some_and(|m| m["role"] == "assistant") {
        return bad("the last message must be of the user: an answer that is already started is not supported");
    }
    given.iter().try_for_each(|m| messages(m, &mut all))?;

    let mut new = Map::from_iter([("messages".to_string(), Json::Array(all))]);
    match take("tools") {
        None => {}
        Some(Json::Array(tools)) => {
            let one = |tool: &Json| {
                if tool.get("type").is_some_and(|t| !t.is_null() && t != "custom") {
                    return bad(format!("tools of type {} are not supported", tool["type"]));
                }
                let mut function = json!({"name": tool["name"], "parameters": tool["input_schema"]});
                if let Some(text) = tool.get("description").filter(|d| !d.is_null()) {
                    function["description"] = text.clone();
                }
                Ok(json!({"type": "function", "function": function}))
            };
            new.insert("tools".into(), tools.iter().map(one).collect::<Result<_, _>>()?);
        }
        Some(_) => return bad("tools must be a list"),
    }
    if let Some(choice) = take("tool_choice") {
        let choice = match choice["type"].as_str() {
            Some(same @ ("auto" | "none")) => same.into(),
            Some("any") => "required".into(),
            Some("tool") => json!({"type": "function", "function": {"name": choice["name"]}}),
            _ => return bad("the type of tool_choice must be auto, any, tool or none"),
        };
        new.insert("tool_choice".into(), choice);
    }
    if let Some(stops) = take("stop_sequences") {
        new.insert("stop".into(), stops);
    }
    if let Some(config) = take("output_config")
        && let Some(format) = config.get("format").filter(|f| !f.is_null())
    {
        if format["type"] != "json_schema" || !format["schema"].is_object() {
            return bad("the format of output_config must be a json_schema with its schema");
        }
        new.insert("json_schema".into(), format["schema"].clone());
    }
    if let Some(thinking) = take("thinking") {
        let on = match thinking["type"].as_str() {
            Some("disabled") => false,
            Some(_) => true,
            None => return bad("thinking must have a type"),
        };
        let vars = body.entry("chat_template_kwargs").or_insert_with(|| json!({}));
        if let Some(vars) = vars.as_object_mut() {
            vars.entry("enable_thinking").or_insert(on.into());
        }
    }
    body.extend(new);
    Ok(body)
}

#[derive(PartialEq)]
enum Stage {
    Start,
    Thinking,
    Answer,
}

/// Separates what a model thinks, between `<think>` and `</think>`, from its answer, while they come.
struct Parts {
    tools: bool,
    stage: Stage,
    /// Holds what may be the start of the end of the thinking, or of a call to a tool.
    gate: TextStream,
    /// How much of the text has gone through `gate`.
    read: usize,
    /// Where the answer starts.
    answer: usize,
    /// How much of it has come out.
    sent: usize,
    /// Whether only blanks have come of this part, which do not count.
    blank: bool,
}

impl Parts {
    /// `open`: the prompt ends in `<think>`.
    fn new(open: bool, tools: bool) -> Parts {
        let stage = if open { Stage::Thinking } else { Stage::Start };
        Parts { tools, stage, gate: TextStream::new(vec!["</think>".into()]), read: 0, answer: 0, sent: 0, blank: true }
    }

    fn start_answer(&mut self, at: usize, blank: bool) {
        let marks = if self.tools { vec!["<tool_call>".into(), "[TOOL_CALLS]".into()] } else { Vec::new() };
        (self.stage, self.gate) = (Stage::Answer, TextStream::new(marks));
        (self.read, self.answer, self.blank) = (at, at, blank);
    }

    /// What is new in `text`, which has all that came: thinking and answer. Keeps the calls to tools, and at the
    /// `end` what is left of the answer is after `sent`.
    fn take(&mut self, text: &str, end: bool) -> (String, String) {
        let (mut thinking, mut answer) = (String::new(), String::new());
        if self.stage == Stage::Start {
            let start = text.trim_start();
            if let Some(rest) = start.strip_prefix("<think>") {
                (self.stage, self.read) = (Stage::Thinking, text.len() - rest.len());
            } else if !end && "<think>".starts_with(start) {
                return (thinking, answer);
            } else {
                self.start_answer(0, false);
            }
        }
        if self.stage == Stage::Thinking {
            thinking = self.gate.push(&text.as_bytes()[self.read..]);
            self.read = text.len();
            if end {
                thinking += &self.gate.finish();
                self.answer = text.len();
            }
            if self.blank {
                thinking = thinking.trim_start().to_string();
                self.blank = thinking.is_empty();
            }
            if self.gate.stopped() {
                let mark = "</think>";
                self.start_answer(text.find(mark).expect("it has come") + mark.len(), true);
            }
        }
        if self.stage == Stage::Answer {
            let rest = text[self.answer..].trim_start();
            if self.blank {
                self.answer = text.len() - rest.len();
                self.read = self.answer;
                self.blank = rest.is_empty();
            }
            // It may be a call without marks.
            if !(self.tools && (rest.is_empty() || rest.starts_with(['{', '[']))) {
                answer = self.gate.push(&text.as_bytes()[self.read..]);
                self.read = text.len();
                self.sent += answer.len();
            }
        }
        (thinking, answer)
    }
}

/// The text that is left and the calls to tools, with their arguments, of a whole answer.
fn called(answer: &str, tools: Option<(&[ToolDef], bool)>) -> (String, Vec<(String, Json)>) {
    let all = || (answer.to_string(), Vec::new());
    let Some((defs, one)) = tools else { return all() };
    let (text, calls) = parse_tool_calls(answer, defs, false);
    let read = |(name, args): (String, String)| {
        Some((name, serde_json::from_str::<Json>(&args).ok().filter(Json::is_object)?))
    };
    // Calls that cannot be read are text.
    match calls.into_iter().map(read).collect::<Option<Vec<_>>>() {
        Some(mut calls) if !calls.is_empty() => {
            calls.truncate(if one { 1 } else { usize::MAX });
            (text.unwrap_or_default(), calls)
        }
        _ => all(),
    }
}

fn line(event: Json) -> String {
    format!("event: {}\ndata: {event}\n\n", event["type"].as_str().unwrap_or_default())
}

/// The blocks of a stream, one after another.
#[derive(Default)]
struct Written {
    lines: String,
    index: usize,
    /// The type of the one that is open.
    open: Option<&'static str>,
}

impl Written {
    fn delta(&mut self, delta: Json) {
        self.lines += &line(json!({"type": "content_block_delta", "index": self.index, "delta": delta}));
    }

    fn close(&mut self) {
        if let Some(kind) = self.open.take() {
            if kind == "thinking" {
                self.delta(json!({"type": "signature_delta", "signature": ""}));
            }
            self.lines += &line(json!({"type": "content_block_stop", "index": self.index}));
            self.index += 1;
        }
    }

    fn start(&mut self, kind: &'static str, block: Json) {
        self.close();
        self.lines += &line(json!({"type": "content_block_start", "index": self.index, "content_block": block}));
        self.open = Some(kind);
    }

    fn thinking(&mut self, text: &str) {
        if !text.is_empty() {
            if self.open != Some("thinking") {
                self.start("thinking", json!({"type": "thinking", "thinking": "", "signature": ""}));
            }
            self.delta(json!({"type": "thinking_delta", "thinking": text}));
        }
    }

    fn text(&mut self, text: &str) {
        if !text.is_empty() {
            if self.open != Some("text") {
                self.start("text", json!({"type": "text", "text": ""}));
            }
            self.delta(json!({"type": "text_delta", "text": text}));
        }
    }
}

impl Server<'_> {
    pub(super) fn anthropic(
        &self,
        c: &mut Connection,
        r: &Request,
        path: &str,
        headers: &[(&str, &str)],
    ) -> Result<Reply, Refusal> {
        let body = object(&r.body)?;
        let one = body.get("tool_choice").is_some_and(|t| t["disable_parallel_tool_use"] == true);
        let body = self.with_defaults(converted(body)?);
        if path == COUNT {
            let (tools, _, choice) = parse_tools(&body)?;
            return Ok(Reply::Whole(json!({"input_tokens": self.conversation(&body, &tools, &choice)?.len()})));
        }
        Ok(Reply::Sent(self.say(c, r, headers, self.ask(&body, true)?, one)))
    }

    /// Generates and answers. `one`: no more than a call to a tool.
    fn say(&self, c: &mut Connection, r: &Request, headers: &[(&str, &str)], ask: Ask, one: bool) -> io::Result<()> {
        let (mut choices, mut events) = self.submit(&ask);
        let number = format!("{:x}_{:x}", self.started, self.answers.fetch_add(1, Relaxed));
        let prompt = &ask.prompts[0];
        let tools = (ask.tool_choice != ToolChoice::None).then_some((&ask.tools[..], one));
        // A grammar does not let the model go on thinking.
        let tail = self.tokenizer.decode(&prompt[prompt.len().saturating_sub(8)..], true);
        let open = ask.grammar.is_none() && tail.trim_end().ends_with("<think>");
        let mut parts = Parts::new(open, tools.is_some());

        let usage = |c: &Choice| {
            json!({"input_tokens": prompt.len().saturating_sub(c.cached), "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": c.cached, "output_tokens": c.ids.len()})
        };
        let message = |c: &Choice, content: Json, stop: Json| {
            json!({"id": format!("msg_{number}"), "type": "message", "role": "assistant", "model": self.face.name,
                "content": content, "stop_reason": stop["stop_reason"], "stop_sequence": stop["stop_sequence"],
                "usage": usage(c)})
        };
        let stop = |c: &Choice, called: bool| {
            let why = match c.finish {
                Some("length") if c.ids.len() < ask.max => "model_context_window_exceeded",
                Some("length") => "max_tokens",
                _ if called => "tool_use",
                _ if c.stream.word().is_some() => "stop_sequence",
                _ => "end_turn",
            };
            json!({"stop_reason": why, "stop_sequence": c.stream.word().filter(|_| why == "stop_sequence")})
        };
        let tool = |(i, (name, input)): (usize, &(String, Json))| {
            json!({"type": "tool_use", "id": format!("toolu_{number}_{i}"), "name": name, "input": input})
        };

        if !ask.stream {
            while let Some((_, event)) = events.next(&choices.0, &|| c.gone())? {
                if let Err(refusal) = choices.0[0].take(event, self.tokenizer) {
                    return refuse_with(c, refusal.0, &refusal.anthropic(), headers, r.keep);
                }
            }
            let choice = &choices.0[0];
            let (thinking, _) = parts.take(&choice.text, true);
            let (text, calls) = called(&choice.text[parts.answer..], tools);
            let mut content = Vec::new();
            if !thinking.is_empty() {
                content.push(json!({"type": "thinking", "thinking": thinking, "signature": ""}));
            }
            if !text.is_empty() {
                content.push(json!({"type": "text", "text": text}));
            }
            content.extend(calls.iter().enumerate().map(tool));
            let body = message(choice, content.into(), stop(choice, !calls.is_empty()));
            let headers = [headers, &[("Content-Type", "application/json")]].concat();
            return c.answer(200, &headers, body.to_string().as_bytes(), r.keep);
        }

        let headers = [headers, &[("Content-Type", "text/event-stream")]].concat();
        let mut out = c.start(r, &headers)?;
        let (mut written, mut started) = (Written::default(), false);
        while let Some((_, event)) = events.next(&choices.0, &|| out.gone())? {
            let choice = &mut choices.0[0];
            if let Err(refusal) = choice.take(event, self.tokenizer) {
                out.send(&line(refusal.anthropic()))?;
                return out.end();
            }
            // Until it starts, what the cache has is not known.
            if !started && choice.started.is_some() {
                started = true;
                written.lines += &line(json!({"type": "message_start", "message": message(choice, json!([]), Json::Null)}));
            }
            let end = choice.finish.is_some();
            let (thinking, text) = parts.take(&choice.text, end);
            written.thinking(&thinking);
            written.text(&text);
            if end {
                let answer = &choice.text[parts.answer..];
                let (text, calls) = called(answer, tools);
                let sent = &answer[..parts.sent];
                let rest = if calls.is_empty() { &text[parts.sent..] } else { text.strip_prefix(sent.trim()).unwrap_or(&text) };
                written.text(rest);
                for block in calls.iter().enumerate().map(tool) {
                    let mut empty = block.clone();
                    empty["input"] = json!({});
                    written.start("tool_use", empty);
                    written.delta(json!({"type": "input_json_delta", "partial_json": block["input"].to_string()}));
                }
                written.close();
                let delta = stop(choice, !calls.is_empty());
                written.lines += &line(json!({"type": "message_delta", "delta": delta, "usage": usage(choice)}));
                written.lines += &line(json!({"type": "message_stop"}));
            }
            if !written.lines.is_empty() {
                out.send(&std::mem::take(&mut written.lines))?;
            }
        }
        out.end()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Cut anywhere, the parts are those of the whole text, and no mark comes out.
    #[test]
    fn parts_of_a_text() {
        let defs = [ToolDef { name: "f".into(), parameters: json!({"type": "object"}) }];
        let call = r#"<tool_call>{"name": "f", "arguments": {"ñ": 1}}</tool_call>"#;
        let cases = [
            ("hola < ñ", false, false, "", "hola < ñ", 0),
            (" <think>\n a</b ñ</think>\n\nsí", false, false, "a</b ñ", "sí", 0),
            ("a</think>b", true, false, "a", "b", 0),
            ("<think>\n\n</think>\n\nb", false, false, "", "b", 0),
            ("<think>a", false, true, "a", "", 0),
            ("a <tool_c b", false, true, "", "a <tool_c b", 0),
            (&format!("<think>x</think> voy {call}\n{call} ya"), false, true, "x", "voy \n ya", 2),
            (r#"{"name": "f", "arguments": {}}"#, false, true, "", "", 1),
            (r#"{"name": "g"} no"#, false, true, "", r#"{"name": "g"} no"#, 0),
            // Arguments that are not an object.
            (r#"<tool_call>{"name": "f", "arguments": "x"}</tool_call>"#, false, true, "", r#"<tool_call>{"name": "f", "arguments": "x"}</tool_call>"#, 0),
        ];
        for (text, open, tools, thought, said, calls) in cases {
            let tools = tools.then_some((&defs[..], false));
            for cut in (0..=text.len()).filter(|&i| text.is_char_boundary(i)) {
                let mut parts = Parts::new(open, tools.is_some());
                let (mut thinking, mut answer) = parts.take(&text[..cut], false);
                let (more, new) = parts.take(text, true);
                thinking += &more;
                answer += &new;
                let (all, found) = called(&text[parts.answer..], tools);
                assert_eq!((thinking.as_str(), all.as_str(), found.len()), (thought, said, calls), "{text} at {cut}");
                assert!(all.starts_with(answer.trim()) && !answer.contains("<tool_call>"), "{text} at {cut}: {answer}");
                assert_eq!(answer, text[parts.answer..][..parts.sent]);
            }
        }
    }

    #[test]
    fn requests_become_those_of_conversations() {
        let of = |body: Json| converted(body.as_object().unwrap().clone());
        let got = of(json!({
            "system": [{"type": "text", "text": "x-anthropic-billing-header: a=1; cch=a5145;You"}, {"type": "text", "text": " are", "cache_control": {}}],
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": [{"type": "thinking", "thinking": "hm", "signature": "s"}, {"type": "text", "text": "ok"},
                    {"type": "tool_use", "id": "t1", "name": "f", "input": {"a": 1}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "text", "text": "2"}]},
                    {"type": "text", "text": "go"}, {"type": "text", "text": " on"}]},
            ],
            "tools": [{"name": "f", "description": "d", "input_schema": {"type": "object"}}],
            "tool_choice": {"type": "tool", "name": "f"}, "stop_sequences": ["x"], "thinking": {"type": "disabled"}, "top_k": 3,
            "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": {"type": "object"}}},
        }));
        let want = json!({
            "messages": [
                {"role": "system", "content": "x-anthropic-billing-header: a=1; cch=fffff;You are"},
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "ok", "reasoning_content": "hm",
                    "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "f", "arguments": "{\"a\":1}"}}]},
                {"role": "tool", "tool_call_id": "t1", "content": "2"},
                {"role": "user", "content": "go on"},
            ],
            "tools": [{"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object"}}}],
            "tool_choice": {"type": "function", "function": {"name": "f"}}, "stop": ["x"], "json_schema": {"type": "object"},
            "chat_template_kwargs": {"enable_thinking": false}, "top_k": 3,
        });
        assert_eq!(Json::Object(got.ok().unwrap()), want);
        let user = |content: Json| json!({"messages": [{"role": "user", "content": content}]});
        for wrong in [
            json!({}),
            json!({"messages": [{"role": "assistant", "content": "a"}]}),
            json!({"messages": [{"role": "tool", "content": "a"}]}),
            user(json!([{"type": "image", "source": {}}])),
            user(json!([{"type": "tool_result", "tool_use_id": "a", "content": [{"type": "image"}]}])),
            user(json!([{"type": "tool_use", "id": "a", "name": "f", "input": {}}])),
            user(json!(["a"])),
            json!({"messages": [], "tools": [{"type": "web_search_20250305", "name": "web_search"}]}),
            json!({"messages": [], "tool_choice": "auto"}),
            json!({"messages": [], "n": 2}),
        ] {
            assert!(of(wrong.clone()).is_err(), "{wrong}");
        }
    }
}
