//! An HTTP server with the part of OpenAI's API that generates text: `/v1/chat/completions` and
//! `/v1/completions`, whole or in streaming, and `/v1/models` and `/health`.
//!
//! One thread runs the model, on a [`Batch`] of all the texts at once; each connection has another
//! one, which does the templates, the tokens and the JSON. What a request asks for and this server
//! does not do is an error, not an answer that looks right.
//!
//! Web pages can send requests to a program that only listens on this machine. Those from pages of
//! other places are refused, and so are those for another name than this machine's, which is how a
//! page of outside pretends to be local.

use crate::batch::{Batch, Event, Request as Text};
use crate::http::{Bad, Connection, Request};
use crate::{Model, Sampler, Template, TextStream, Tokenizer};
use forja::DType;
use serde_json::{Map, Value as Json, json};
use std::collections::HashMap;
use std::io;
use std::net::{IpAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Connections open at once; each one is a thread.
const MAX_CONNECTIONS: usize = 512;
/// Texts that one request can ask for.
const MAX_CHOICES: usize = 128;
const MAX_STOPS: usize = 16;
/// How often to look whether a client that waits is still there.
const LOOK: Duration = Duration::from_millis(250);

#[derive(Clone, Debug)]
pub struct Options {
    /// The name that `/v1/models` and the answers give.
    pub name: String,
    /// Texts generated at once; the others wait.
    pub parallel: usize,
    /// Tokens of a text, prompt included.
    pub context: usize,
    /// How keys and values are stored.
    pub cache: Option<DType>,
    /// What clients must send as `Authorization: Bearer`.
    pub key: Option<String>,
}

/// A text for the thread of the model.
struct Ticket {
    text: Text,
    client: Client,
}

/// Where the events of a text go.
struct Client {
    index: usize,
    events: Sender<(usize, Event)>,
    /// Set when nobody wants more of it.
    quit: Arc<AtomicBool>,
}

struct Server<'a> {
    tokenizer: &'a Tokenizer,
    template: Option<&'a Template>,
    options: &'a Options,
    vocabulary: usize,
    /// Bytes of the longest token.
    longest: usize,
    context: usize,
    /// Only this machine can connect.
    local: bool,
    started: u64,
    answers: AtomicU64,
    connections: AtomicUsize,
    queue: Sender<Ticket>,
}

/// An error for the client: status, message and OpenAI's code.
struct Refusal(u16, String, Option<&'static str>);

impl Refusal {
    fn json(&self) -> Json {
        let kind = match self.0 {
            401 => "authentication_error",
            500.. => "server_error",
            _ => "invalid_request_error",
        };
        json!({"error": {"message": self.1, "type": kind, "param": null, "code": self.2}})
    }
}

fn bad<T>(message: impl Into<String>) -> Result<T, Refusal> {
    Err(Refusal(400, message.into(), None))
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

/// Serves on `listener` until the program ends. Without a template, conversations are refused.
///
/// The model runs on this thread: call it inside [`forja::Setup::run`] to compute in the type that
/// the user chose. If it panics the program ends, because nobody would answer the connections.
pub fn serve(
    listener: &TcpListener,
    model: &Model,
    tokenizer: &Tokenizer,
    template: Option<&Template>,
    options: &Options,
) -> io::Result<()> {
    let batch = Batch::new(model, tokenizer, options.parallel, options.context, options.cache);
    let (queue, tickets) = channel();
    let server = Server {
        tokenizer,
        template,
        options,
        vocabulary: model.vocabulary(),
        longest: tokenizer.longest(),
        context: batch.context(),
        local: listener.local_addr()?.ip().is_loopback(),
        started: now(),
        answers: AtomicU64::new(0),
        connections: AtomicUsize::new(0),
        queue,
    };
    struct End;
    impl Drop for End {
        fn drop(&mut self) {
            if std::thread::panicking() {
                std::process::exit(101);
            }
        }
    }
    std::thread::scope(|threads| {
        let server = &server;
        threads.spawn(move || {
            loop {
                let Ok((stream, _)) = listener.accept() else {
                    // Too many open files, most likely: some will close.
                    std::thread::sleep(Duration::from_millis(50));
                    continue;
                };
                server.connections.fetch_add(1, Relaxed);
                let talk = move || {
                    struct Count<'a>(&'a AtomicUsize);
                    impl Drop for Count<'_> {
                        fn drop(&mut self) {
                            self.0.fetch_sub(1, Relaxed);
                        }
                    }
                    let _count = Count(&server.connections);
                    server.talk(stream);
                };
                if std::thread::Builder::new().spawn_scoped(threads, talk).is_err() {
                    server.connections.fetch_sub(1, Relaxed);
                }
            }
        });
        let _end = End;
        forja::no_grad(|| run(batch, tickets));
    });
    Ok(())
}

/// The thread of the model.
fn run(mut batch: Batch, tickets: Receiver<Ticket>) {
    let mut clients: HashMap<u64, Client> = HashMap::new();
    loop {
        let first = if batch.is_idle() {
            match tickets.recv() {
                Ok(ticket) => Some(ticket),
                Err(_) => return,
            }
        } else {
            None
        };
        for Ticket { text, client } in first.into_iter().chain(tickets.try_iter()) {
            match batch.submit(text) {
                Ok(id) => {
                    clients.insert(id, client);
                }
                Err(e) => {
                    let _ = client.events.send((client.index, Event::Failed(e.to_string())));
                }
            }
        }
        clients.retain(|&id, client| {
            let stays = !client.quit.load(Relaxed);
            if !stays {
                batch.cancel(id);
            }
            stays
        });
        for (id, event) in batch.step() {
            let last = !matches!(event, Event::Start { .. } | Event::Token(_));
            if let Some(client) = clients.get(&id) {
                let _ = client.events.send((client.index, event));
            }
            if last {
                clients.remove(&id);
            }
        }
    }
}

/// What a request to generate asks for.
struct Ask {
    chat: bool,
    prompts: Vec<Vec<u32>>,
    /// Texts for each prompt.
    n: usize,
    max: usize,
    sampler: [f32; 3],
    top_k: usize,
    seed: u64,
    stops: Vec<String>,
    ignore_end: bool,
    stream: bool,
    /// Whether a stream ends with the count of tokens.
    usage: bool,
}

/// One of the texts of an answer.
struct Choice {
    stream: TextStream,
    text: String,
    cached: usize,
    tokens: usize,
    finish: Option<&'static str>,
    quit: Arc<AtomicBool>,
}

/// However an answer ends, its texts stop.
struct Choices(Vec<Choice>);

impl Drop for Choices {
    fn drop(&mut self) {
        self.0.iter().for_each(|c| c.quit.store(true, Relaxed));
    }
}

impl Choice {
    /// What the event adds to the text.
    fn take(&mut self, event: Event, tokenizer: &Tokenizer) -> Result<String, Refusal> {
        if self.finish.is_some() {
            // Came after the text was cut.
            return Ok(String::new());
        }
        let mut new = match event {
            Event::Start { cached } => {
                self.cached = cached;
                String::new()
            }
            Event::Token(id) => {
                self.tokens += 1;
                self.stream.push(&tokenizer.bytes(id, false))
            }
            Event::End => {
                self.finish = Some("stop");
                self.stream.finish()
            }
            Event::Length => {
                self.finish = Some("length");
                self.stream.finish()
            }
            Event::Failed(e) => return Err(Refusal(500, e, None)),
        };
        if self.stream.stopped() {
            self.finish = Some("stop");
            self.quit.store(true, Relaxed);
        }
        self.text += &new;
        new.shrink_to_fit();
        Ok(new)
    }
}

impl Server<'_> {
    fn talk(&self, stream: TcpStream) {
        let Ok(mut connection) = Connection::new(stream) else {
            return;
        };
        if self.connections.load(Relaxed) > MAX_CONNECTIONS {
            let _ = self.refuse(&mut connection, &Refusal(503, "too many connections".into(), None), &[], false);
            return connection.close();
        }
        loop {
            let request = match connection.read() {
                Ok(request) => request,
                Err(Bad::Gone) => return,
                Err(Bad::Status(status, why)) => {
                    let _ = self.refuse(&mut connection, &Refusal(status, why.into(), None), &[], false);
                    return connection.close();
                }
            };
            match self.answer(&mut connection, &request) {
                Ok(()) if request.keep => {}
                Ok(()) => return connection.close(),
                Err(_) => return,
            }
        }
    }

    fn refuse(&self, c: &mut Connection, r: &Refusal, headers: &[(&str, &str)], keep: bool) -> io::Result<()> {
        let mut headers = headers.to_vec();
        headers.push(("Content-Type", "application/json"));
        if r.0 == 401 {
            headers.push(("WWW-Authenticate", "Bearer"));
        }
        c.answer(r.0, &headers, r.json().to_string().as_bytes(), keep)
    }

    /// Whether the request may come in, by where it comes from.
    fn check(&self, r: &Request) -> Result<(), Refusal> {
        let host = r.header("host").unwrap_or_default();
        if self.local && !is_here(host) {
            return Err(Refusal(403, format!("this server is not {host:?}"), None));
        }
        if r.has("origin") {
            let origin = r.header("origin").unwrap_or_default();
            let place = origin.split_once("://").map_or("", |(_, place)| place);
            if !is_here(place) && place != host {
                return Err(Refusal(403, format!("requests from {origin:?} are not allowed"), None));
            }
        }
        Ok(())
    }

    fn authorized(&self, r: &Request) -> bool {
        let Some(key) = &self.options.key else {
            return true;
        };
        let given = r.header("authorization").and_then(|v| v.split_once(' '));
        let given = given.filter(|(kind, _)| kind.eq_ignore_ascii_case("bearer"));
        // Takes the same time wherever the first difference is.
        given.is_some_and(|(_, given)| {
            let (given, key) = (given.trim().as_bytes(), key.as_bytes());
            given.len() == key.len() && given.iter().zip(key).fold(0, |all, (a, b)| all | (a ^ b)) == 0
        })
    }

    fn answer(&self, c: &mut Connection, r: &Request) -> io::Result<()> {
        if let Err(refusal) = self.check(r) {
            return self.refuse(c, &refusal, &[], r.keep);
        }
        // `check` has seen that the origin is a page of this machine.
        let mut headers = vec![("Cache-Control", "no-store")];
        if let Some(origin) = r.header("origin") {
            headers.extend([("Access-Control-Allow-Origin", origin), ("Vary", "Origin")]);
        }
        if r.method == "OPTIONS" {
            headers.push(("Access-Control-Allow-Methods", "GET, POST, OPTIONS"));
            headers.push(("Access-Control-Allow-Headers", "Authorization, Content-Type"));
            return c.answer(204, &headers, b"", r.keep);
        }
        let ok = |c: &mut Connection, body: Json| {
            let headers = [&headers[..], &[("Content-Type", "application/json")]].concat();
            c.answer(200, &headers, body.to_string().as_bytes(), r.keep)
        };
        let method = if r.path == "/health" || r.path == "/v1/models" { "GET" } else { "POST" };
        let refusal = match r.path.as_str() {
            "/health" | "/v1/models" | "/v1/completions" | "/v1/chat/completions" if r.method != method => {
                Refusal(405, format!("{} takes {method}", r.path), None)
            }
            "/health" => return ok(c, json!({"status": "ok"})),
            _ if !self.authorized(r) => {
                Refusal(401, "the API key is not the one of this server".into(), Some("invalid_api_key"))
            }
            "/v1/models" => {
                let model = json!({"id": self.options.name, "object": "model", "created": self.started,
                    "owned_by": "inferllm-rs", "meta": {"n_ctx": self.context, "n_vocab": self.vocabulary}});
                return ok(c, json!({"object": "list", "data": [model]}));
            }
            "/v1/completions" | "/v1/chat/completions" => {
                match self.ask(&r.body, r.path == "/v1/chat/completions") {
                    Ok(ask) => return self.generate(c, r, &headers, ask),
                    Err(refusal) => refusal,
                }
            }
            other => Refusal(404, format!("there is no {other}"), None),
        };
        self.refuse(c, &refusal, &headers, r.keep)
    }

    /// Reads the body of a request to generate.
    fn ask(&self, body: &[u8], chat: bool) -> Result<Ask, Refusal> {
        let body: Json = match serde_json::from_slice(body) {
            Ok(body) => body,
            Err(e) => return bad(format!("the body is not JSON: {e}")),
        };
        let Some(body) = body.as_object() else {
            return bad("the body is not an object");
        };
        let given = |name: &str| body.get(name).filter(|v| !v.is_null());
        unsupported(body, chat)?;

        let whole = |name: &str, default: usize, least: u64| match given(name) {
            None => Ok(default),
            Some(v) => match v.as_u64() {
                Some(n) if n >= least => Ok(n.min(u32::MAX.into()) as usize),
                _ => bad(format!("{name} must be a whole number from {least} on")),
            },
        };
        let number = |name: &str, default: f32, most: f64| match given(name) {
            None => Ok(default),
            Some(v) => match v.as_f64() {
                Some(n) if (0.0..=most).contains(&n) => Ok(n as f32),
                _ => bad(format!("{name} must be a number from 0 to {most}")),
            },
        };
        let flag = |v: Option<&Json>, name: &str| match v {
            None | Some(Json::Null) => Ok(false),
            Some(Json::Bool(b)) => Ok(*b),
            Some(_) => bad(format!("{name} must be true or false")),
        };
        let stops = match given("stop") {
            None => Vec::new(),
            Some(Json::String(s)) => vec![s.clone()],
            Some(Json::Array(all)) => {
                let texts = all.iter().map(|s| s.as_str().map(str::to_string)).collect::<Option<Vec<_>>>();
                texts.filter(|t| t.len() <= MAX_STOPS).ok_or_else(|| {
                    Refusal(400, format!("stop must be a text or a list of up to {MAX_STOPS}"), None)
                })?
            }
            Some(_) => return bad("stop must be a text or a list of them"),
        };
        let seed = match given("seed") {
            // The keys of every hasher are random.
            None => std::hash::BuildHasher::hash_one(&std::hash::RandomState::new(), 0),
            Some(v) => match v.as_i64().map(|n| n as u64).or(v.as_u64()) {
                Some(n) => n,
                None => return bad("seed must be a whole number"),
            },
        };
        let prompts = if chat { vec![self.conversation(body)?] } else { self.prompts(given("prompt"))? };
        for prompt in &prompts {
            if prompt.is_empty() {
                return bad("the prompt is empty");
            }
            self.fits(prompt.len())?;
        }
        let n = whole("n", 1, 1)?;
        if n.saturating_mul(prompts.len()) > MAX_CHOICES {
            return bad(format!("more than {MAX_CHOICES} texts in a request"));
        }
        // The new name of the limit in conversations goes first. OpenAI's is 16 for a plain text.
        let max = whole("max_tokens", if chat { usize::MAX } else { 16 }, 1)?;
        let max = if chat { whole("max_completion_tokens", max, 1)? } else { max };
        Ok(Ask {
            chat,
            prompts,
            n,
            max,
            sampler: [
                number("temperature", 0.8, 100.0)?,
                number("top_p", 0.95, 1.0)?,
                number("min_p", 0.05, 1.0)?,
            ],
            top_k: whole("top_k", 40, 0)?,
            seed,
            stops,
            ignore_end: flag(given("ignore_eos"), "ignore_eos")?,
            stream: flag(given("stream"), "stream")?,
            usage: flag(given("stream_options").and_then(|o| o.get("include_usage")), "include_usage")?,
        })
    }

    fn fits(&self, tokens: usize) -> Result<(), Refusal> {
        if tokens < self.context {
            return Ok(());
        }
        let context = self.context;
        let why = format!("the prompt has {tokens} tokens or more and the context is {context}");
        Err(Refusal(400, why, Some("context_length_exceeded")))
    }

    /// Refuses a text that cannot fit before spending time on its tokens.
    fn measure(&self, text: &str) -> Result<(), Refusal> {
        self.fits(text.len() / self.longest)
    }

    fn conversation(&self, body: &Map<String, Json>) -> Result<Vec<u32>, Refusal> {
        let Some(template) = self.template else {
            return bad("the model has no chat template: use /v1/completions");
        };
        let messages = match body.get("messages") {
            Some(Json::Array(messages)) if !messages.is_empty() => messages,
            _ => return bad("messages must be a list with something in it"),
        };
        let messages = messages.iter().map(message).collect::<Result<Vec<_>, _>>()?;
        let vars = match body.get("chat_template_kwargs") {
            None | Some(Json::Null) => Map::new(),
            Some(Json::Object(vars)) => vars.clone(),
            Some(_) => return bad("chat_template_kwargs must be an object"),
        };
        let text = template.render(&Json::Array(messages), &vars, true);
        let text = text.map_err(|e| Refusal(400, e.to_string(), None))?;
        self.measure(&text)?;
        Ok(self.tokenizer.encode_chat(&text))
    }

    /// A text, a list of tokens, or a list of either.
    fn prompts(&self, prompt: Option<&Json>) -> Result<Vec<Vec<u32>>, Refusal> {
        let text = |s: &str| {
            self.measure(s)?;
            Ok(self.tokenizer.encode(s, true))
        };
        let tokens = |ids: &[Json]| {
            let id = |v: &Json| v.as_u64().filter(|&id| id < self.vocabulary as u64).map(|id| id as u32);
            let ids = ids.iter().map(id).collect::<Option<Vec<u32>>>();
            ids.ok_or_else(|| Refusal(400, "the prompt has something that is not a token".into(), None))
        };
        match prompt {
            Some(Json::String(s)) => Ok(vec![text(s)?]),
            Some(Json::Array(all)) if all.len() > MAX_CHOICES && !all[0].is_number() => {
                bad(format!("more than {MAX_CHOICES} texts in a request"))
            }
            Some(Json::Array(all)) => match all.first() {
                Some(Json::Number(_)) => Ok(vec![tokens(all)?]),
                Some(_) => {
                    let one = |p: &Json| match p {
                        Json::String(s) => text(s),
                        Json::Array(ids) => tokens(ids),
                        _ => bad("prompt must be a text or tokens"),
                    };
                    all.iter().map(one).collect()
                }
                None => bad("prompt is empty"),
            },
            _ => bad("prompt must be a text, tokens, or a list of them"),
        }
    }

    fn generate(&self, c: &mut Connection, r: &Request, headers: &[(&str, &str)], ask: Ask) -> io::Result<()> {
        let (sender, events) = channel();
        let mut choices = Choices(Vec::new());
        let read: usize = ask.prompts.iter().map(Vec::len).sum();
        let [temperature, top_p, min_p] = ask.sampler;
        for (p, prompt) in ask.prompts.iter().enumerate() {
            for k in 0..ask.n {
                let (index, quit) = (p * ask.n + k, Arc::new(AtomicBool::new(false)));
                let seed = ask.seed.wrapping_add(k as u64);
                let text = Text {
                    prompt: prompt.clone(),
                    max: ask.max,
                    sampler: Sampler::new(temperature, ask.top_k, top_p, min_p, seed),
                    ignore_end: ask.ignore_end,
                };
                choices.0.push(Choice {
                    stream: TextStream::new(ask.stops.clone()),
                    text: String::new(),
                    cached: 0,
                    tokens: 0,
                    finish: None,
                    quit: quit.clone(),
                });
                let client = Client { index, events: sender.clone(), quit };
                // It fails only when the program is ending, and then nothing comes back either.
                let _ = self.queue.send(Ticket { text, client });
            }
        }
        drop(sender);

        let number = self.answers.fetch_add(1, Relaxed);
        let (kind, object) = if ask.chat { ("chatcmpl", "chat.completion") } else { ("cmpl", "text_completion") };
        let id = format!("{kind}-{:x}-{number:x}", self.started);
        let created = now();
        let frame = |object: &str, choices: Json| {
            json!({"id": id, "object": object, "created": created, "model": self.options.name, "choices": choices})
        };
        let usage = |all: &[Choice]| {
            let written: usize = all.iter().map(|c| c.tokens).sum();
            let cached: usize = all.iter().step_by(ask.n).map(|c| c.cached).sum();
            json!({"prompt_tokens": read, "completion_tokens": written, "total_tokens": read + written,
                "prompt_tokens_details": {"cached_tokens": cached}})
        };

        let mut looked = Instant::now();
        // The next event, `None` when all the texts have ended.
        let mut next = |all: &[Choice], gone: &dyn Fn() -> bool| loop {
            if all.iter().all(|c| c.finish.is_some()) {
                return Ok(None);
            }
            let event = events.recv_timeout(LOOK);
            if looked.elapsed() >= LOOK {
                looked = Instant::now();
                if gone() {
                    return Err(io::Error::from(io::ErrorKind::BrokenPipe));
                }
            }
            match event {
                Ok(event) => return Ok(Some(event)),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => {
                    return Ok(Some((0, Event::Failed("the model stopped".into()))));
                }
            }
        };

        if !ask.stream {
            let mut failed = None;
            while let Some((index, event)) = next(&choices.0, &|| c.gone())? {
                if let Err(refusal) = choices.0[index].take(event, self.tokenizer) {
                    failed = Some(refusal);
                    break;
                }
            }
            if let Some(refusal) = failed {
                return self.refuse(c, &refusal, headers, r.keep);
            }
            let choice = |(i, c): (usize, &Choice)| {
                let mut out = json!({"index": i, "logprobs": null, "finish_reason": c.finish});
                if ask.chat {
                    out["message"] = json!({"role": "assistant", "content": c.text});
                } else {
                    out["text"] = json!(c.text);
                }
                out
            };
            let mut body = frame(object, choices.0.iter().enumerate().map(choice).collect());
            body["usage"] = usage(&choices.0);
            let headers = [headers, &[("Content-Type", "application/json")]].concat();
            return c.answer(200, &headers, body.to_string().as_bytes(), r.keep);
        }

        let headers = [headers, &[("Content-Type", "text/event-stream")]].concat();
        let mut out = c.start(r, &headers)?;
        let object = if ask.chat { "chat.completion.chunk" } else { object };
        let line = |choices: Json, count: Json| {
            let mut body = frame(object, choices);
            if ask.usage {
                body["usage"] = count;
            }
            format!("data: {body}\n\n")
        };
        let piece = |index: usize, text: Option<&str>, first: bool, finish: Option<&str>| {
            let mut one = json!({"index": index, "logprobs": null, "finish_reason": finish});
            if ask.chat {
                let mut delta = Map::new();
                if first {
                    delta.insert("role".into(), "assistant".into());
                }
                if let Some(text) = text {
                    delta.insert("content".into(), text.into());
                }
                one["delta"] = delta.into();
            } else {
                one["text"] = text.unwrap_or_default().into();
            }
            line(json!([one]), Json::Null)
        };
        if ask.chat {
            let all: String = (0..choices.0.len()).map(|i| piece(i, Some(""), true, None)).collect();
            out.send(&all)?;
        }
        while let Some((index, event)) = next(&choices.0, &|| out.gone())? {
            let choice = &mut choices.0[index];
            let before = choice.finish;
            let text = match choice.take(event, self.tokenizer) {
                Ok(text) => text,
                Err(refusal) => {
                    out.send(&format!("data: {}\n\n", refusal.json()))?;
                    return out.end();
                }
            };
            let mut lines = String::new();
            if !text.is_empty() {
                lines += &piece(index, Some(&text), false, None);
            }
            if before.is_none() && choice.finish.is_some() {
                lines += &piece(index, None, false, choice.finish);
            }
            out.send(&lines)?;
        }
        if ask.usage {
            out.send(&line(json!([]), usage(&choices.0)))?;
        }
        out.send("data: [DONE]\n\n")?;
        out.end()
    }
}

/// Whether a host, with a port or without, is this machine.
fn is_here(host: &str) -> bool {
    let name = match host.strip_prefix('[') {
        Some(rest) => rest.split(']').next().unwrap_or_default(),
        None => host.split(':').next().unwrap_or_default(),
    };
    name.eq_ignore_ascii_case("localhost") || name.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

/// Refuses what would change the answer and is not done here.
fn unsupported(body: &Map<String, Json>, chat: bool) -> Result<(), Refusal> {
    let given = |name: &str| body.get(name).filter(|v| !v.is_null());
    let empty = |v: &Json| match v {
        Json::Array(all) => all.is_empty(),
        Json::Object(all) => all.is_empty(),
        other => other.as_f64() == Some(0.0) || *other == false,
    };
    let names = ["logit_bias", "presence_penalty", "frequency_penalty", "functions", "echo", "suffix"];
    // `logprobs` is a number for a plain text, and 0 asks for the ones of the tokens chosen.
    let asked = given("logprobs").is_some_and(|v| *v != false).then_some("logprobs");
    let tools = given("tools").filter(|v| !empty(v) && given("tool_choice").is_none_or(|c| c != "none"));
    let format = given("response_format").filter(|f| f["type"] != "text");
    let best = given("best_of").filter(|_| !chat).filter(|v| v.as_u64() > given("n").map_or(Some(1), Json::as_u64));
    let found = names.into_iter().find(|n| given(n).is_some_and(|v| !empty(v))).or(asked);
    let found = found.or(tools.map(|_| "tools")).or(format.map(|_| "response_format"));
    match found.or(best.map(|_| "best_of")) {
        Some(name) => bad(format!("{name} is not supported")),
        None => Ok(()),
    }
}

/// A message as templates expect it: the parts of a text together, and the new name of the system.
fn message(m: &Json) -> Result<Json, Refusal> {
    let Some(fields) = m.as_object().filter(|m| m.get("role").is_some_and(Json::is_string)) else {
        return bad("every message must be an object with a role");
    };
    let mut fields = fields.clone();
    if fields["role"] == "developer" {
        fields["role"] = "system".into();
    }
    let content = match fields.get("content") {
        None | Some(Json::Null | Json::String(_)) => return Ok(fields.into()),
        Some(Json::Array(parts)) => {
            let text = |p: &Json| p["text"].as_str().filter(|_| p["type"] == "text").map(str::to_string);
            parts.iter().map(text).collect::<Option<String>>()
        }
        Some(_) => None,
    };
    match content {
        Some(text) => {
            fields["content"] = text.into();
            Ok(fields.into())
        }
        None => bad("the content of a message must be text: images and sound are not supported"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_of_this_machine() {
        for here in ["localhost", "LOCALHOST:8080", "127.0.0.1", "127.0.0.1:1", "[::1]:8080", "[::1]"] {
            assert!(is_here(here), "{here}");
        }
        for other in ["", "example.com", "localhost.example.com:80", "127.0.0.1.example.com", "10.0.0.1:80", "null"] {
            assert!(!is_here(other), "{other}");
        }
    }
}
