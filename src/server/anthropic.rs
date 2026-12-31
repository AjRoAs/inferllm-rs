//! Anthropic's API: `/v1/messages`, whole or in streaming, and `/v1/messages/count_tokens`. A request becomes one
//! of `/v1/chat/completions`, and takes the same other options.

use super::parts::{Piece, line};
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
        if on && let Some(budget) = thinking.get("budget_tokens") {
            new.insert("thinking_budget_tokens".into(), budget.clone());
        }
        let vars = body.entry("chat_template_kwargs").or_insert_with(|| json!({}));
        if let Some(vars) = vars.as_object_mut() {
            vars.entry("enable_thinking").or_insert(on.into());
        }
    }
    body.extend(new);
    Ok(body)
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
        let mut parts = self.parts(&ask, one);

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
        let mut calls = 0;
        let mut tool = |name: &str| {
            calls += 1;
            json!({"type": "tool_use", "id": format!("toolu_{number}_{}", calls - 1), "name": name, "input": {}})
        };

        if !ask.stream {
            while let Some((_, event)) = events.next(&choices.0, &|| c.gone())? {
                if let Err(refusal) = choices.0[0].take(event, self.tokenizer) {
                    return refuse_with(c, refusal.0, &refusal.anthropic(), headers, r.keep);
                }
            }
            let choice = &choices.0[0];
            let pieces = parts.take(&choice.text, true);
            // The text around some calls has no blanks at its ends.
            let around = |text: String| if parts.called() { text.trim().to_string() } else { text };
            let mut content: Vec<Json> = Vec::new();
            for piece in pieces {
                match piece {
                    Piece::Thinking(text) => content.push(json!({"type": "thinking", "thinking": text, "signature": ""})),
                    Piece::Text(text) => match content.last_mut().filter(|last| last["type"] == "text") {
                        Some(last) => last["text"] = (last["text"].as_str().unwrap_or_default().to_string() + &text).into(),
                        None => content.push(json!({"type": "text", "text": text})),
                    },
                    Piece::Call(name) => content.push(tool(&name)),
                    Piece::Arguments(all) => {
                        if let Some(last) = content.last_mut() {
                            last["input"] = serde_json::from_str(&all).unwrap_or_default();
                        }
                    }
                    Piece::End => {}
                }
            }
            for block in content.iter_mut().filter(|block| block["type"] == "text") {
                block["text"] = around(block["text"].as_str().unwrap_or_default().to_string()).into();
            }
            let body = message(choice, content.into(), stop(choice, parts.called()));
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
            for piece in parts.take(&choice.text, end) {
                match piece {
                    Piece::Thinking(new) => written.thinking(&new),
                    Piece::Text(new) => written.text(&new),
                    Piece::Call(name) => written.start("tool_use", tool(&name)),
                    Piece::Arguments(new) => written.delta(json!({"type": "input_json_delta", "partial_json": new})),
                    Piece::End => {}
                }
            }
            if end {
                written.close();
                let delta = stop(choice, parts.called());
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
        let got = of(json!({"messages": [{"role": "user", "content": "hi"}], "thinking": {"type": "enabled", "budget_tokens": 1024}})).ok().unwrap();
        assert_eq!((&got["thinking_budget_tokens"], &got["chat_template_kwargs"]["enable_thinking"]), (&json!(1024), &json!(true)));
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
