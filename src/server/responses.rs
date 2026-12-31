//! OpenAI's `/v1/responses`, whole or in streaming, and `/v1/responses/input_tokens`. A request becomes one of
//! `/v1/chat/completions`, and takes the same other options. Nothing is stored: each request brings the whole
//! conversation.

use super::parts::{Parts, Piece, line};
use super::*;

const PATH: &str = "/v1/responses";
const COUNT: &str = "/v1/responses/input_tokens";

pub(super) fn is(path: &str) -> bool {
    path == PATH || path == COUNT
}

fn text_of<'a>(item: &'a Json, field: &str) -> Result<&'a str, Refusal> {
    match item[field].as_str() {
        Some(text) => Ok(text),
        None => bad(format!("an item of type {} needs a text in {field}", item["type"])),
    }
}

/// The text of a content, which cannot have anything else.
fn text(content: &Json) -> Result<String, Refusal> {
    match content {
        Json::Null => Ok(String::new()),
        Json::String(text) => Ok(text.clone()),
        Json::Array(parts) => {
            let one = |part: &Json| match part["type"].as_str() {
                Some("input_text" | "output_text" | "reasoning_text" | "text") => text_of(part, "text").map(str::to_string),
                Some("refusal") => text_of(part, "refusal").map(str::to_string),
                _ => bad(format!("a content of type {} is not supported", part["type"])),
            };
            parts.iter().map(one).collect()
        }
        _ => bad("a content must be a text or a list of parts"),
    }
}

/// Adds an item to the messages of a conversation. What the model gave in a turn comes in several items, and is a
/// single message.
fn add(item: &Json, out: &mut Vec<Json>) -> Result<(), Refusal> {
    // The message of this turn, if it does not have yet any of `fields`.
    let mut turn = |fields: &[&str]| {
        let fits = |m: &Json| m["role"] == "assistant" && fields.iter().all(|&f| m.get(f).is_none_or(|v| v == ""));
        if !out.last().is_some_and(fits) {
            out.push(json!({"role": "assistant", "content": ""}));
        }
        out.pop().expect("just seen")
    };
    let new = match item["type"].as_str() {
        None | Some("message") => {
            let content = text(&item["content"])?;
            match item["role"].as_str() {
                Some("assistant") => {
                    let mut message = turn(&["content", "tool_calls"]);
                    message["content"] = content.into();
                    message
                }
                Some(role @ ("user" | "system" | "developer")) => json!({"role": role, "content": content}),
                _ => return bad("the role of a message must be user, assistant, system or developer"),
            }
        }
        Some("reasoning") => {
            let thought = text(&item["content"])?;
            if thought.is_empty() {
                // A summary, or what only its author can read.
                return Ok(());
            }
            let mut message = turn(&["reasoning_content", "content", "tool_calls"]);
            message["reasoning_content"] = thought.into();
            message
        }
        Some("function_call") => {
            let call = json!({"id": text_of(item, "call_id")?, "type": "function",
                "function": {"name": text_of(item, "name")?, "arguments": text_of(item, "arguments")?}});
            let mut message = turn(&[]);
            match message.get_mut("tool_calls").and_then(Json::as_array_mut) {
                Some(calls) => calls.push(call),
                None => message["tool_calls"] = json!([call]),
            }
            message
        }
        Some("function_call_output") => {
            json!({"role": "tool", "tool_call_id": text_of(item, "call_id")?, "content": text(&item["output"])?})
        }
        Some(other) => return bad(format!("items of type {other:?} are not supported")),
    };
    out.push(new);
    Ok(())
}

/// The same request for `/v1/chat/completions`.
fn converted(mut body: Map<String, Json>) -> Result<Map<String, Json>, Refusal> {
    let mut take = |name: &str| body.remove(name).filter(|v| !v.is_null());
    for name in ["previous_response_id", "conversation", "prompt", "background", "moderation", "n", "top_logprobs"] {
        if take(name).is_some_and(|v| v != false && v != json!(if name == "n" { 1 } else { 0 })) {
            return bad(format!("{name} is not supported"));
        }
    }
    if take("include").is_some_and(|all| all.as_array().is_some_and(|all| all.contains(&json!("message.output_text.logprobs")))) {
        return bad("logprobs are not supported here: use /v1/chat/completions");
    }
    let mut messages = Vec::new();
    match take("instructions") {
        None => {}
        Some(Json::String(text)) => messages.push(json!({"role": "system", "content": text})),
        Some(_) => return bad("instructions must be a text"),
    }
    match take("input") {
        Some(Json::String(text)) => messages.push(json!({"role": "user", "content": text})),
        Some(Json::Array(items)) => items.iter().try_for_each(|item| add(item, &mut messages))?,
        _ => return bad("input must be a text or a list of items"),
    }
    let mut new = Map::from_iter([("messages".to_string(), Json::Array(messages))]);
    match take("tools") {
        None => {}
        Some(Json::Array(tools)) => {
            let one = |tool: &Json| match tool.as_object().filter(|t| t.get("type").is_some_and(|t| t == "function")) {
                Some(fields) => {
                    let of = |(name, _): &(&String, &Json)| ["name", "description", "parameters"].contains(&name.as_str());
                    let fields = fields.iter().filter(of).filter(|(_, v)| !v.is_null());
                    let function: Map<_, _> = fields.map(|(name, v)| (name.clone(), v.clone())).collect();
                    Ok(json!({"type": "function", "function": function}))
                }
                None => bad(format!("tools of type {} are not supported", tool["type"])),
            };
            new.insert("tools".into(), tools.iter().map(one).collect::<Result<_, _>>()?);
        }
        Some(_) => return bad("tools must be a list"),
    }
    match take("tool_choice") {
        None => {}
        Some(name @ Json::String(_)) => {
            new.insert("tool_choice".into(), name);
        }
        Some(choice) if choice["type"] == "function" => {
            new.insert("tool_choice".into(), json!({"type": "function", "function": {"name": choice["name"]}}));
        }
        Some(choice) => return bad(format!("a tool_choice of type {} is not supported", choice["type"])),
    }
    if let Some(max) = take("max_output_tokens") {
        new.insert("max_tokens".into(), max);
    }
    if let Some(format) = take("text").and_then(|t| t.get("format").cloned()).filter(|f| !f.is_null()) {
        let format = match format["type"].as_str() {
            Some("json_schema") => json!({"type": "json_schema", "json_schema": {"schema": format["schema"]}}),
            _ => format,
        };
        new.insert("response_format".into(), format);
    }
    if let Some(effort) = take("reasoning").and_then(|r| r.get("effort").cloned()).filter(|e| !e.is_null()) {
        let vars = body.entry("chat_template_kwargs").or_insert_with(|| json!({}));
        if let Some(vars) = vars.as_object_mut() {
            vars.entry("enable_thinking").or_insert((effort != "none").into());
        }
    }
    body.extend(new);
    Ok(body)
}

/// The items of an answer, and the events that tell them.
struct Written {
    number: String,
    lines: String,
    sequence: usize,
    output: Vec<Json>,
    /// Whether the one that is open is thinking, and its text.
    open: Option<(bool, String)>,
    /// The call that is open, with its arguments so far.
    call: Option<(Json, String)>,
}

fn part(thinking: bool, text: &str) -> Json {
    match thinking {
        true => json!({"type": "reasoning_text", "text": text}),
        false => json!({"type": "output_text", "text": text, "annotations": [], "logprobs": []}),
    }
}

impl Written {
    fn event(&mut self, kind: &str, fields: Json) {
        let mut event = json!({"type": kind, "sequence_number": self.sequence});
        if let (Some(event), Json::Object(fields)) = (event.as_object_mut(), fields) {
            event.extend(fields);
        }
        self.sequence += 1;
        self.lines += &line(event);
    }

    fn id(&self, thinking: bool) -> String {
        format!("{}_{}_{}", if thinking { "rs" } else { "msg" }, self.number, self.output.len())
    }

    fn item(&self, thinking: bool, content: Json, status: &str) -> Json {
        let id = self.id(thinking);
        match thinking {
            true => json!({"id": id, "type": "reasoning", "summary": [], "content": content, "status": status}),
            false => json!({"id": id, "type": "message", "role": "assistant", "content": content, "status": status}),
        }
    }

    fn text(&mut self, thinking: bool, new: &str) {
        if new.is_empty() {
            return;
        }
        if self.open.as_ref().is_none_or(|open| open.0 != thinking) {
            self.close("completed");
            let (at, id) = (self.output.len(), self.id(thinking));
            let item = self.item(thinking, json!([]), "in_progress");
            self.event("response.output_item.added", json!({"output_index": at, "item": item}));
            let place = json!({"item_id": id, "output_index": at, "content_index": 0, "part": part(thinking, "")});
            self.event("response.content_part.added", place);
            self.open = Some((thinking, String::new()));
        }
        self.about(thinking, "delta", json!({"delta": new}));
        if let Some((_, text)) = &mut self.open {
            *text += new;
        }
    }

    /// An event of the text that is open.
    fn about(&mut self, thinking: bool, what: &str, mut fields: Json) {
        let place = [("item_id", self.id(thinking).into()), ("output_index", self.output.len().into()), ("content_index", 0.into())];
        place.into_iter().for_each(|(name, v): (_, Json)| fields[name] = v);
        if !thinking {
            fields["logprobs"] = json!([]);
        }
        self.event(&format!("response.{}.{what}", if thinking { "reasoning_text" } else { "output_text" }), fields);
    }

    fn close(&mut self, status: &str) {
        if let Some((mut item, input)) = self.call.take() {
            // It has no end.
            (item["arguments"], item["status"]) = (input.into(), "incomplete".into());
            self.done(item);
        }
        if let Some((thinking, text)) = self.open.take() {
            let (at, id, part) = (self.output.len(), self.id(thinking), part(thinking, &text));
            self.about(thinking, "done", json!({"text": text}));
            let place = json!({"item_id": id, "output_index": at, "content_index": 0, "part": part});
            self.event("response.content_part.done", place);
            self.done(self.item(thinking, json!([part]), status));
        }
    }

    fn done(&mut self, item: Json) {
        self.event("response.output_item.done", json!({"output_index": self.output.len(), "item": item}));
        self.output.push(item);
    }

    fn call(&mut self, name: &str) {
        self.close("completed");
        let at = self.output.len();
        let item = json!({"id": format!("fc_{}_{at}", self.number), "type": "function_call",
            "call_id": format!("call_{}_{at}", self.number), "name": name, "arguments": "", "status": "in_progress"});
        self.event("response.output_item.added", json!({"output_index": at, "item": item}));
        self.call = Some((item, String::new()));
    }

    fn arguments(&mut self, new: &str) {
        if let Some((item, input)) = &mut self.call {
            *input += new;
            let place = json!({"item_id": item["id"], "output_index": self.output.len(), "delta": new});
            self.event("response.function_call_arguments.delta", place);
        }
    }

    fn called(&mut self) {
        if let Some((mut item, input)) = self.call.take() {
            let place = json!({"item_id": item["id"], "output_index": self.output.len(), "name": item["name"], "arguments": input});
            self.event("response.function_call_arguments.done", place);
            (item["arguments"], item["status"]) = (input.into(), "completed".into());
            self.done(item);
        }
    }
}

/// An answer on its way.
struct Response<'a> {
    parts: Parts<'a>,
    written: Written,
    /// What the answer says of the request, and its output at the end.
    body: Json,
    /// How many tokens are thinking.
    thought: usize,
}

impl Response<'_> {
    /// What `choice` has now.
    fn take(&mut self, choice: &Choice, read: usize) {
        let end = choice.finish.is_some();
        if !self.parts.answering() {
            self.thought = choice.ids.len();
        }
        for piece in self.parts.take(&choice.text, end) {
            match piece {
                Piece::Thinking(new) => self.written.text(true, &new),
                Piece::Text(new) => self.written.text(false, &new),
                Piece::Call(name) => self.written.call(&name),
                Piece::Arguments(new) => self.written.arguments(&new),
                Piece::End => self.written.called(),
            }
        }
        if self.written.output.is_empty() && !matches!(self.written.open, Some((true, _))) {
            // What came before was not thinking.
            self.thought = 0;
        }
        if !end {
            return;
        }
        let cut = choice.finish == Some("length");
        let status = if cut { "incomplete" } else { "completed" };
        self.written.close(status);
        let (body, written) = (&mut self.body, choice.ids.len());
        body["status"] = status.into();
        if cut {
            body["incomplete_details"] = json!({"reason": "max_output_tokens"});
        } else {
            body["completed_at"] = now().into();
        }
        body["output"] = std::mem::take(&mut self.written.output).into();
        body["usage"] = json!({"input_tokens": read, "output_tokens": written, "total_tokens": read + written,
            "input_tokens_details": {"cached_tokens": choice.cached, "cache_write_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": self.thought}});
        let body = body.clone();
        self.written.event(&format!("response.{status}"), json!({"response": body}));
    }
}

impl Server<'_> {
    pub(super) fn responses(
        &self,
        c: &mut Connection,
        r: &Request,
        path: &str,
        headers: &[(&str, &str)],
    ) -> Result<Reply, Refusal> {
        let given = object(&r.body)?;
        let body = self.with_defaults(converted(given.clone())?);
        if path == COUNT {
            let (tools, _, choice) = parse_tools(&body)?;
            let tokens = self.conversation(&body, &tools, &choice)?.len();
            return Ok(Reply::Whole(json!({"object": "response.input_tokens", "input_tokens": tokens})));
        }
        let ask = self.ask(&body, true)?;
        let echo = |name: &str, default: Json| given.get(name).filter(|v| !v.is_null()).cloned().unwrap_or(default);
        // As it was given, not as it is kept.
        let short = |x: f32| x.to_string().parse::<f64>().unwrap_or_default();
        let number = format!("{:x}_{:x}", self.started, self.answers.fetch_add(1, Relaxed));
        let about = json!({
            "id": format!("resp_{number}"), "object": "response", "created_at": now(), "completed_at": null,
            "status": "in_progress", "error": null, "incomplete_details": null, "model": self.face.name,
            "output": [], "usage": null, "store": false, "background": false, "previous_response_id": null,
            "truncation": "disabled", "temperature": short(ask.sampler.temperature), "top_p": short(ask.sampler.top_p),
            "instructions": echo("instructions", Json::Null), "metadata": echo("metadata", json!({})),
            "max_output_tokens": echo("max_output_tokens", Json::Null), "tools": echo("tools", json!([])),
            "tool_choice": echo("tool_choice", "auto".into()),
            "parallel_tool_calls": echo("parallel_tool_calls", true.into()),
            "reasoning": echo("reasoning", json!({"effort": null, "summary": null})),
            "text": echo("text", json!({"format": {"type": "text"}})),
        });
        Ok(Reply::Sent(self.respond(c, r, headers, &ask, about, number)))
    }

    fn respond(
        &self,
        c: &mut Connection,
        r: &Request,
        headers: &[(&str, &str)],
        ask: &Ask,
        body: Json,
        number: String,
    ) -> io::Result<()> {
        let (mut choices, mut events) = self.submit(ask);
        let read = ask.prompts[0].len();
        let one = body["parallel_tool_calls"] == false;
        let mut response = Response {
            parts: self.parts(ask, one),
            written: Written { number, lines: String::new(), sequence: 0, output: Vec::new(), open: None, call: None },
            body,
            thought: 0,
        };
        if !ask.stream {
            while let Some((_, event)) = events.next(&choices.0, &|| c.gone())? {
                if let Err(refusal) = choices.0[0].take(event, self.tokenizer) {
                    return refuse(c, &refusal, headers, r.keep);
                }
                response.take(&choices.0[0], read);
            }
            let headers = [headers, &[("Content-Type", "application/json")]].concat();
            return c.answer(200, &headers, response.body.to_string().as_bytes(), r.keep);
        }
        let headers = [headers, &[("Content-Type", "text/event-stream")]].concat();
        let mut out = c.start(r, &headers)?;
        for name in ["response.created", "response.in_progress"] {
            response.written.event(name, json!({"response": response.body}));
        }
        out.send(&std::mem::take(&mut response.written.lines))?;
        while let Some((_, event)) = events.next(&choices.0, &|| out.gone())? {
            if let Err(refusal) = choices.0[0].take(event, self.tokenizer) {
                let mut body = response.body;
                body["status"] = "failed".into();
                body["error"] = json!({"code": "server_error", "message": refusal.1});
                response.written.event("response.failed", json!({"response": body}));
                out.send(&response.written.lines)?;
                return out.end();
            }
            response.take(&choices.0[0], read);
            if !response.written.lines.is_empty() {
                out.send(&std::mem::take(&mut response.written.lines))?;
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
        let call = |id: &str| json!({"type": "function_call", "id": "fc", "call_id": id, "name": "f", "arguments": "{}"});
        let said = |id: &str| json!({"id": id, "type": "function", "function": {"name": "f", "arguments": "{}"}});
        let got = of(json!({
            "instructions": "be",
            "input": [
                {"role": "user", "content": "hi"},
                {"type": "reasoning", "id": "rs", "summary": [], "content": [{"type": "reasoning_text", "text": "hm"}]},
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "ok"}]},
                call("a"), call("b"),
                {"type": "function_call_output", "call_id": "a", "output": "1"},
                {"type": "function_call_output", "call_id": "b", "output": [{"type": "input_text", "text": "2"}]},
                {"type": "reasoning", "summary": [], "encrypted_content": "x"},
                {"role": "assistant", "content": "done"},
                {"role": "assistant", "content": "really"},
                {"role": "developer", "content": [{"type": "input_text", "text": "go"}]},
            ],
            "tools": [{"type": "function", "name": "f", "parameters": {"type": "object"}, "strict": true, "description": null}],
            "tool_choice": {"type": "function", "name": "f"}, "max_output_tokens": 5, "reasoning": {"effort": "none"}, "store": false,
            "text": {"format": {"type": "json_schema", "name": "n", "schema": {"type": "object"}}, "verbosity": "low"},
            "include": ["reasoning.encrypted_content"], "previous_response_id": null, "background": false, "top_p": 0.5,
        }));
        let want = json!({
            "messages": [
                {"role": "system", "content": "be"},
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "ok", "reasoning_content": "hm", "tool_calls": [said("a"), said("b")]},
                {"role": "tool", "tool_call_id": "a", "content": "1"},
                {"role": "tool", "tool_call_id": "b", "content": "2"},
                {"role": "assistant", "content": "done"},
                {"role": "assistant", "content": "really"},
                {"role": "developer", "content": "go"},
            ],
            "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}],
            "tool_choice": {"type": "function", "function": {"name": "f"}}, "max_tokens": 5, "store": false, "top_p": 0.5,
            "response_format": {"type": "json_schema", "json_schema": {"schema": {"type": "object"}}},
            "chat_template_kwargs": {"enable_thinking": false},
        });
        assert_eq!(Json::Object(got.ok().unwrap()), want);
        for wrong in [
            json!({}),
            json!({"input": 1}),
            json!({"input": [{"role": "tool", "content": "a"}]}),
            json!({"input": [{"role": "user", "content": [{"type": "input_image", "image_url": "u"}]}]}),
            json!({"input": [{"type": "item_reference", "id": "a"}]}),
            json!({"input": [{"type": "function_call", "name": "f"}]}),
            json!({"input": "a", "previous_response_id": "resp_1"}),
            json!({"input": "a", "background": true}),
            json!({"input": "a", "top_logprobs": 2}),
            json!({"input": "a", "include": ["message.output_text.logprobs"]}),
            json!({"input": "a", "tools": [{"type": "web_search"}]}),
            json!({"input": "a", "tool_choice": {"type": "allowed_tools"}}),
        ] {
            assert!(of(wrong.clone()).is_err(), "{wrong}");
        }
    }
}
