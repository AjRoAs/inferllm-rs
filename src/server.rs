//! An HTTP server with the part of OpenAI's API that generates text: `/v1/chat/completions` and
//! `/v1/completions`, whole or in streaming, and `/v1/models` and `/health`. OpenAI's
//! `/v1/responses` is in [`responses`], and Anthropic's `/v1/messages` in [`anthropic`]. The paths that only
//! llama.cpp's server has, such as `/completion`, are in [`llama`]; the models that it can load, in
//! [`manage`]; `/metrics`, in [`metrics`], and `/` is a page to talk with the model and to choose it.
//!
//! One thread runs the model, on a [`Batch`] of all the texts at once; each connection has another
//! one, which does the templates, the tokens and the JSON. What a request asks for and this server
//! does not do is an error, not an answer that looks right.
//!
//! Web pages can send requests to a program that only listens on this machine. Those from pages of
//! other places are refused, and so are those for another name than this machine's, which is how a
//! page of outside pretends to be local.

mod anthropic;
mod embed;
mod llama;
mod manage;
mod metrics;
mod parts;
mod responses;
mod formats;

pub use manage::{Loaded, Wish, from_hub};

use crate::batch::{self, Batch, Event, Extra, Pass, Request as Text, Working};
use crate::grammar::{Grammar, Trigger};
use crate::http::{Bad, Connection, Request};
use crate::sample::random_seed;
use crate::{Model, Passage, Pooling, Sampler, Source, Template, TextStream, TokenLogprob, Tokenizer};
use forja::DType;
use forja::io::Adapter;
use serde_json::{Map, Value as Json, json};
use std::collections::HashMap;
use std::io;
use std::net::{IpAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use parts::Piece;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::thread::{Scope, ScopedJoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Connections open at once; each one is a thread.
const MAX_CONNECTIONS: usize = 512;
/// Texts that one request can ask for.
const MAX_CHOICES: usize = 128;
const MAX_STOPS: usize = 16;
/// How long nobody has to ask for anything to write the conversations to the disk.
const QUIET: Duration = Duration::from_secs(2);
/// How often to look whether a client that waits is still there.
const LOOK: Duration = Duration::from_millis(250);
/// The page: its paths, their types and what they have.
const PAGE: [(&str, &str, &str); 4] = [
    ("/", "text/html; charset=utf-8", include_str!("server/page/index.html")),
    ("/app.js", "text/javascript; charset=utf-8", include_str!("server/page/app.js")),
    ("/style.css", "text/css; charset=utf-8", include_str!("server/page/style.css")),
    ("/icon.svg", "image/svg+xml", include_str!("../assets/icon.svg")),
];
/// The page runs nothing but its own file, and talks only with this server.
const POLICY: &str = "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data:; \
    base-uri 'none'; form-action 'none'; frame-ancestors 'none'";

#[derive(Clone, Debug, Default)]
pub struct Options {
    /// The options of [`forja::Setup::from_args`] for the models that do not say others.
    pub setup: Vec<String>,
    /// Where the models that clients can load are.
    pub models: Option<PathBuf>,
    /// Where the LoRA adapters that clients can load are. Without it, they cannot.
    pub loras: Option<PathBuf>,
    /// Of a user of Hugging Face, to download from the repositories that ask for permission.
    pub hub_token: Option<String>,
    /// Whether `/` is a page to talk with the model.
    pub page: bool,
    /// Texts generated at once; the others wait.
    pub parallel: usize,
    /// Whether a request loads the model that it names.
    pub autoload: bool,
    /// Models in memory at once, one if it is 0. To load one more, the one used longest ago goes.
    pub models_max: usize,
    /// Bytes of the memory of the host for the conversations that lose their place, among all the models: see
    /// [`Batch::park`].
    pub park: usize,
    /// The directory for the conversations to go on after the server starts again, and bytes of all its files: see
    /// [`Batch::disk`].
    pub disk: Option<PathBuf>,
    pub disk_most: u64,
    /// Tokens that [`Wish::draft`] guesses at each step at most, and how likely each one has to be.
    pub draft_tokens: usize,
    pub draft_least: f32,
    /// How the models that write by diffusion do it.
    pub diffusion: inferllm_core::diffusion::Options,
    /// The sizes of [`Batch::repeat`], for the texts of all the models without a small one.
    pub ngram: Option<(usize, usize)>,
    /// Tokens of a text, prompt included. Without it, all that the model takes.
    pub context: Option<usize>,
    /// How keys and values are stored.
    pub cache: Option<DType>,
    /// In how many layers of a model with experts, the first ones, they stay on the CPU. `None` for as few as possible.
    pub experts: Option<usize>,
    /// Whether the CPU computes its layers with long prompts too: see [`Source::keep_layers`](crate::Source::keep_layers).
    pub keep_layers: bool,
    /// See [`Source::copy_experts`](crate::Source::copy_experts).
    pub copy_experts: bool,
    /// What clients must send as `Authorization: Bearer`.
    pub key: Option<String>,
    /// Options of a request to generate, for those that do not give them: `temperature`, `n_predict`...
    pub defaults: Map<String, Json>,
}

/// What the thread of a model is told.
enum Order {
    Text(Box<(Text, Client)>),
    /// Adds an adapter with a name, and says how it went.
    Adapt(String, Box<Adapter>, Sender<Result<(), String>>),
    /// Frees the adapter of a place.
    Forget(usize),
    /// Texts to read whole, and where their vectors or scores go.
    Read(Vec<Passage>, embed::Wanted, Sender<Result<Vec<Vec<f32>>, String>>),
    Quit,
}

/// What the thread that loads models is told.
enum Change {
    /// With `true`, without cutting the answers of others: if it cannot be, nothing changes.
    Load(Box<Wish>, bool),
    /// All of them without one.
    Unload(Option<Arc<manage::Face>>),
}

/// A model and its thread.
type Seat<'s> = (Arc<manage::Face>, ScopedJoinHandle<'s, ()>);

/// Where the events of a text go.
struct Client {
    extra: Extra,
    index: usize,
    events: Sender<(usize, Event)>,
    /// Set when nobody wants more of it.
    quit: Arc<AtomicBool>,
}

/// Ends the program if its thread panics, because nobody would answer the connections.
struct End;

impl Drop for End {
    fn drop(&mut self) {
        if std::thread::panicking() {
            std::process::exit(101);
        }
    }
}

/// What lasts as long as the program, whatever models there are.
struct Host<'a> {
    options: &'a Options,
    /// Only this machine can connect.
    local: bool,
    started: u64,
    answers: AtomicU64,
    connections: AtomicUsize,
    metrics: Mutex<metrics::Metrics>,
    changes: Sender<Change>,
    /// Counts the requests, to know which model was used last.
    turns: AtomicU64,
    /// The model that the server started with.
    start: Option<Wish>,
    state: Mutex<manage::State>,
    downloads: Arc<Mutex<Vec<Arc<manage::Download>>>>,
    /// Asking for them takes seconds, so another thread does it the first time that they are needed.
    devices: Arc<OnceLock<Vec<manage::Known>>>,
}

/// The server with the model that a request found.
struct Server<'a> {
    face: &'a Arc<manage::Face>,
    /// What the answers call the model: an adapter has its name.
    name: &'a str,
    /// The place of that adapter.
    adapter: Option<usize>,
    tokenizer: &'a Tokenizer,
    template: Option<&'a Template>,
    options: &'a Options,
    vocabulary: usize,
    longest: usize,
    context: usize,
    started: u64,
    answers: &'a AtomicU64,
}

/// An error for the client: status, message and OpenAI's code.
struct Refusal(u16, String, Option<&'static str>);

impl Refusal {
    fn json(&self) -> Json {
        let kind = match self.0 {
            401 => "authentication_error",
            501 => "not_supported_error",
            500.. => "server_error",
            _ => "invalid_request_error",
        };
        json!({"error": {"message": self.1, "type": kind, "param": null, "code": self.2}})
    }

    /// As llama.cpp writes it in its own paths, with the status as code. OpenAI's code is a text.
    fn numbered(&self) -> Json {
        let mut body = self.json();
        body["error"]["code"] = self.0.into();
        body
    }
}

fn bad<T>(message: impl Into<String>) -> Result<T, Refusal> {
    Err(Refusal(400, message.into(), None))
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

/// Serves on `listener` until the program ends, first with the model `first`. Without a chat template,
/// conversations are refused. Fails if the defaults of `options` are not valid.
///
/// Each model runs on a thread of its own. If one panics the program ends.
pub fn serve(listener: &TcpListener, options: &Options, first: Option<Loaded>) -> io::Result<()> {
    let (changes, inbox) = channel();
    let host = Host {
        options,
        local: listener.local_addr()?.ip().is_loopback(),
        started: now(),
        answers: AtomicU64::new(0),
        connections: AtomicUsize::new(0),
        metrics: Mutex::default(),
        changes,
        turns: AtomicU64::new(0),
        start: first.as_ref().map(|l| l.face.wish.clone()),
        state: Mutex::new(manage::State { loaded: first.iter().map(|l| l.face.clone()).collect(), ..Default::default() }),
        downloads: Arc::default(),
        devices: Arc::default(),
    };
    if let Some(first) = &first {
        host.defaults_fit(&first.face).map_err(|why| io::Error::new(io::ErrorKind::InvalidInput, why))?;
    }
    std::thread::scope(|threads| {
        let host = &host;
        threads.spawn(move || {
            loop {
                let Ok((stream, _)) = listener.accept() else {
                    // Too many open files, most likely: some will close.
                    std::thread::sleep(Duration::from_millis(50));
                    continue;
                };
                host.connections.fetch_add(1, Relaxed);
                let talk = move || {
                    struct Count<'a>(&'a AtomicUsize);
                    impl Drop for Count<'_> {
                        fn drop(&mut self) {
                            self.0.fetch_sub(1, Relaxed);
                        }
                    }
                    let _count = Count(&host.connections);
                    host.talk(stream);
                };
                if std::thread::Builder::new().spawn_scoped(threads, talk).is_err() {
                    host.connections.fetch_sub(1, Relaxed);
                }
            }
        });
        let _end = End;
        host.work(threads, &inbox, first);
    });
    Ok(())
}

/// Runs a model until it is told to quit.
fn run(
    mut batch: Batch,
    inbox: &Receiver<Order>,
    face: &Arc<manage::Face>,
    metrics: &Mutex<metrics::Metrics>,
) {
    let mut clients: HashMap<u64, Client> = HashMap::new();
    'all: loop {
        *face.slots.lock().unwrap_or_else(PoisonError::into_inner) = batch.working();
        face.waiting.store(batch.waiting(), Relaxed);
        let first = if batch.is_idle() {
            let mut quiet = QUIET;
            loop {
                match inbox.recv_timeout(quiet) {
                    Ok(order) => break Some(order),
                    Err(RecvTimeoutError::Disconnected) => break 'all,
                    Err(RecvTimeoutError::Timeout) if batch.save() => quiet = Duration::from_millis(20),
                    // Nothing left to write.
                    Err(RecvTimeoutError::Timeout) => quiet = Duration::from_secs(3600),
                }
            }
        } else {
            None
        };
        for order in first.into_iter().chain(inbox.try_iter()) {
            let (text, client) = match order {
                Order::Text(ticket) => *ticket,
                Order::Adapt(name, adapter, answer) => {
                    let done = match face.adapter(&name) {
                        Some(_) => Err(format!("there is already an adapter {name:?}")),
                        None => batch.load_adapter(&adapter).map_err(|e| e.to_string()),
                    };
                    let _ = answer.send(done.map(|place| face.adapters().push((name, place))));
                    continue;
                }
                Order::Forget(place) => {
                    if let Err(e) = batch.unload_adapter(place) {
                        eprintln!("{}: {e}", face.name);
                    }
                    continue;
                }
                Order::Read(texts, wanted, answer) => {
                    let (start, tokens) = (Instant::now(), texts.iter().map(|t| t.tokens.len()));
                    let pass = Pass { read: tokens.clone().sum(), busy: 1, longest: tokens.max().unwrap_or(0), ..Pass::default() };
                    let done = forja::attempt(|| wanted.of(batch.model(), &texts)).and_then(|done| done).map_err(|e| e.to_string());
                    metrics.lock().unwrap_or_else(PoisonError::into_inner).add(pass, start.elapsed(), &[]);
                    let _ = answer.send(done);
                    continue;
                }
                Order::Quit => break 'all,
            };
            match batch.submit_with(text, client.extra) {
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
        let start = Instant::now();
        let events = batch.step();
        // Before its events, for those who ask when their text ends.
        let mut done = metrics.lock().unwrap_or_else(PoisonError::into_inner);
        done.add(batch.last(), start.elapsed(), &events);
        drop(done);
        for (id, event) in events {
            let last = !matches!(
                event,
                Event::Start { .. } | Event::Prompt(_) | Event::Logprob(_) | Event::Token(_)
            );
            if let Some(client) = clients.get(&id) {
                let _ = client.events.send((client.index, event));
            }
            if last {
                clients.remove(&id);
            }
        }
    }
    // They see that nobody will send more.
    drop(clients);
    while batch.save() {
        std::thread::sleep(Duration::from_millis(5));
    }
}

#[derive(Clone, Debug)]
struct ToolDef {
    name: String,
    parameters: Json,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum ToolChoice {
    None,
    Auto,
    Required,
    Named(String),
}

/// What a request to generate asks for.
struct Ask {
    extra: Extra,
    chat: bool,
    prompts: Vec<Vec<u32>>,
    /// Texts for each prompt.
    n: usize,
    max: usize,
    /// With the seed of the first text.
    sampler: Sampler,
    /// `Some(k)` when logprobs are requested (`k` top alternatives per token).
    logprobs: Option<usize>,
    grammar: Option<Grammar>,
    tools: Vec<ToolDef>,
    tool_choice: ToolChoice,
    seed: u64,
    stops: Vec<String>,
    ignore_end: bool,
    stream: bool,
    /// Whether a stream ends with the count of tokens.
    usage: bool,
    /// Of each adapter of the model.
    strengths: Vec<f32>,
    mark: Option<usize>,
    limits: Limits,
    /// What goes before the text of each prompt: the prompt itself, if it is asked for.
    echoes: Vec<String>,
    /// The tokens of control that are part of the text.
    shown: Vec<u32>,
}

/// When a text ends besides its tokens and its stops, as in llama.cpp. For who completes code.
#[derive(Clone, Copy, Default)]
struct Limits {
    /// Since the first token, but only after an end of line.
    time: Option<Duration>,
    /// Blanks at the start of each line but the first. The text ends before what comes after fewer.
    indent: usize,
}

/// One of the texts of an answer.
struct Choice {
    stream: TextStream,
    limits: Limits,
    shown: Vec<u32>,
    /// The blanks so far in a line that has nothing else.
    blanks: Option<usize>,
    text: String,
    cached: usize,
    ids: Vec<u32>,
    /// When its prompt started to be read, and when its first and its last tokens came.
    started: Option<Instant>,
    written: Option<(Instant, Instant)>,
    finish: Option<&'static str>,
    quit: Arc<AtomicBool>,
    logprobs: Vec<TokenLogprob>,
    offsets: Vec<usize>,
    pending_lp: Option<TokenLogprob>,
    last_lp: Option<(TokenLogprob, usize)>,
}

/// However an answer ends, its texts stop.
struct Choices(Vec<Choice>);

impl Drop for Choices {
    fn drop(&mut self) {
        self.0.iter().for_each(|c| c.quit.store(true, Relaxed));
    }
}

impl Choice {
    /// Where `new` has to be cut for the lines to have their blanks.
    fn outdented(&mut self, new: &str) -> Option<usize> {
        for (i, c) in new.char_indices() {
            self.blanks = match (self.blanks, c) {
                (Some(n), ' ' | '\t') => Some(n + 1),
                (Some(n), _) if n < self.limits.indent => return Some(i),
                (_, '\n') => Some(0),
                _ => None,
            };
        }
        None
    }

    /// What the event adds to the text.
    fn take(&mut self, event: Event, tokenizer: &Tokenizer) -> Result<String, Refusal> {
        self.last_lp = None;
        if self.finish.is_some() {
            // Came after the text was cut.
            return Ok(String::new());
        }
        let offset = self.text.len();
        let mut new = match event {
            Event::Start { cached } => {
                self.cached = cached;
                self.started = Some(Instant::now());
                String::new()
            }
            Event::Prompt(lps) => {
                self.logprobs.extend(lps);
                return Ok(String::new());
            }
            Event::Logprob(lp) => {
                self.pending_lp = Some(lp);
                return Ok(String::new());
            }
            Event::Token(id) => {
                self.ids.push(id);
                let now = Instant::now();
                self.written = Some((self.written.map_or(now, |(first, _)| first), now));
                let added = self.stream.push(&tokenizer.bytes(id, self.shown.contains(&id)));
                if let Some(lp) = self.pending_lp.take()
                    && (!self.stream.stopped() || !added.is_empty())
                {
                    self.logprobs.push(lp.clone());
                    self.offsets.push(offset);
                    self.last_lp = Some((lp, offset));
                }
                added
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
        let late = |c: &Choice| c.limits.time.zip(c.written).is_some_and(|(most, (first, last))| last - first > most);
        if let Some(end) = self.outdented(&new) {
            new.truncate(end);
            self.finish = Some("length");
            self.quit.store(true, Relaxed);
        } else if self.finish.is_none() && new.contains('\n') && late(self) {
            self.finish = Some("length");
            self.quit.store(true, Relaxed);
        }
        self.text += &new;
        new.shrink_to_fit();
        Ok(new)
    }
}

/// What comes from the thread of the model for a request.
struct Events {
    from: Receiver<(usize, Event)>,
    looked: Instant,
}

impl Events {
    /// The next event, `None` when all the texts have ended.
    fn next(&mut self, all: &[Choice], gone: &dyn Fn() -> bool) -> io::Result<Option<(usize, Event)>> {
        loop {
            if all.iter().all(|c| c.finish.is_some()) {
                return Ok(None);
            }
            let event = self.from.recv_timeout(LOOK);
            if self.looked.elapsed() >= LOOK {
                self.looked = Instant::now();
                if gone() {
                    return Err(io::Error::from(io::ErrorKind::BrokenPipe));
                }
            }
            match event {
                Ok(event) => return Ok(Some(event)),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => {
                    return Ok(Some((0, Event::Failed("the model was unloaded".into()))));
                }
            }
        }
    }
}

fn refuse(c: &mut Connection, r: &Refusal, headers: &[(&str, &str)], keep: bool) -> io::Result<()> {
    refuse_with(c, r.0, &r.json(), headers, keep)
}

fn refuse_with(c: &mut Connection, status: u16, body: &Json, headers: &[(&str, &str)], keep: bool) -> io::Result<()> {
    let mut headers = headers.to_vec();
    headers.push(("Content-Type", "application/json"));
    if status == 401 {
        headers.push(("WWW-Authenticate", "Bearer"));
    }
    c.answer(status, &headers, body.to_string().as_bytes(), keep)
}

impl Host<'_> {
    /// Loads and unloads models, each of which runs on a thread of its own.
    fn work<'s>(&'s self, threads: &'s Scope<'s, '_>, changes: &Receiver<Change>, first: Option<Loaded>) {
        let mut running: Vec<Seat> = first.into_iter().map(|loaded| self.seat(threads, loaded)).collect();
        for change in changes {
            let (wish, gentle) = match change {
                Change::Load(wish, gentle) => (*wish, gentle),
                Change::Unload(face) => {
                    let one = |seat: &Seat| face.as_ref().is_none_or(|face| Arc::ptr_eq(&seat.0, face));
                    while let Some(at) = running.iter().position(one) {
                        self.stop(running.remove(at));
                    }
                    continue;
                }
            };
            // The same file with other options takes the place of the one before.
            if let Some(at) = running.iter().position(|(face, _)| manage::same(&face.wish.path, &wish.path)) {
                self.stop(running.remove(at));
            }
            let max = self.options.models_max.max(1);
            while running.len() >= max && self.stop_least_used(&mut running, gentle) {}
            if running.len() >= max {
                self.state().loading = None;
                continue;
            }
            let loaded = loop {
                match self.options.load(&wish) {
                    Err(forja::Error::OutOfMemory(_)) if self.stop_least_used(&mut running, gentle) => {}
                    end => break end,
                }
            };
            let memory = matches!(loaded, Err(forja::Error::OutOfMemory(_)));
            if memory && !running.is_empty() {
                let mut state = self.state();
                (state.loading, state.tight) = (None, true);
                continue;
            }
            let loaded = loaded.map_err(|e| e.to_string()).and_then(|l| self.defaults_fit(&l.face).map(|_| l));
            match loaded {
                Ok(loaded) => {
                    eprintln!("{}: {}", loaded.face.name, loaded.describe());
                    let mut state = self.state();
                    if state.failed.as_ref().is_some_and(|(path, ..)| manage::same(path, &wish.path)) {
                        state.failed = None;
                    }
                    state.loading = None;
                    state.loaded.push(loaded.face.clone());
                    self.touch(&loaded.face);
                    drop(state);
                    running.push(self.seat(threads, loaded));
                }
                Err(why) => {
                    eprintln!("{}: {why}", wish.path.display());
                    let mut state = self.state();
                    (state.loading, state.failed) = (None, Some((wish.path, why, memory)));
                }
            }
        }
    }

    /// Starts the thread of a model.
    fn seat<'s>(&'s self, threads: &'s Scope<'s, '_>, loaded: Loaded) -> Seat<'s> {
        let face = loaded.face.clone();
        let run = move || {
            let _end = End;
            let Loaded { model, draft, face, setup, print, inbox } = loaded;
            let (parallel, cache) = (self.options.parallel, self.options.cache);
            // What there is for all the models that fit.
            let park = self.options.park / self.options.models_max.max(1);
            let batch = || {
                let batch = Batch::new(&model, &face.tokenizer, parallel, face.context, cache).park(park);
                let batch = match (&self.options.disk, print) {
                    (Some(dir), Some(print)) => batch.disk(dir, self.options.disk_most, print).unwrap_or_else(|e| {
                        eprintln!("{}: {e}; no conversations will be written", dir.display());
                        Batch::new(&model, &face.tokenizer, parallel, face.context, cache).park(park)
                    }),
                    _ => batch,
                };
                let batch = batch.diffusion(self.options.diffusion.clone()).expect("checked when they were read");
                match (&draft, self.options.ngram) {
                    (Some(draft), _) => batch.draft(draft, self.options.draft_tokens.max(1), self.options.draft_least),
                    (None, Some((n, most))) => batch.repeat(n, most),
                    (None, None) => batch,
                }
            };
            setup.run(|| forja::no_grad(|| run(batch(), &inbox, &face, &self.metrics)));
            drop((model, draft));
            manage::release(&setup);
        };
        (face, threads.spawn(run))
    }

    /// Unloads a model, and waits until its memory is free.
    fn stop(&self, (face, thread): Seat) {
        self.state().loaded.retain(|other| !Arc::ptr_eq(other, &face));
        let _ = face.orders.send(Order::Quit);
        let _ = thread.join();
    }

    /// Unloads the model that nobody has asked for the longest, better one that is not answering, or only one that is
    /// not if it is `gentle`. False if there is none.
    fn stop_least_used(&self, running: &mut Vec<Seat>, gentle: bool) -> bool {
        // Locked until it is out of the list, for no request to take it meanwhile.
        let mut state = self.state();
        let all = running.iter().enumerate().map(|(at, (face, _))| (!state.idle(face), face.used.load(Relaxed), at));
        let Some((.., at)) = all.filter(|(busy, ..)| !(gentle && *busy)).min() else { return false };
        let seat = running.remove(at);
        state.loaded.retain(|face| !Arc::ptr_eq(face, &seat.0));
        drop(state);
        self.stop(seat);
        true
    }

    /// Notes that somebody asks for a model.
    fn touch(&self, face: &manage::Face) {
        face.used.store(self.turns.fetch_add(1, Relaxed) + 1, Relaxed);
    }

    /// A default that is wrong would be an error in every request.
    fn defaults_fit(&self, face: &Arc<manage::Face>) -> Result<(), String> {
        let server = self.server(face, None);
        let native = server.native(&self.options.defaults, Vec::new()).map(|_| ());
        // A token that it can read.
        let token = u32::from(face.answers.is_some_and(|(_, start)| start == 0));
        let all = native.and_then(|_| server.ask(&server.body(format!("{{\"prompt\": [{token}]}}").as_bytes())?, false).map(|_| ()));
        all.map_err(|Refusal(_, why, _)| format!("the options by default: {why}"))
    }

    fn server<'a>(&'a self, face: &'a Arc<manage::Face>, adapter: Option<&'a (String, usize)>) -> Server<'a> {
        Server {
            face,
            name: adapter.map_or(&face.name, |(name, _)| name),
            adapter: adapter.map(|&(_, place)| place),
            tokenizer: &face.tokenizer,
            template: face.template.as_ref(),
            options: self.options,
            vocabulary: face.vocabulary,
            longest: face.longest,
            context: face.context,
            started: self.started,
            answers: &self.answers,
        }
    }

    fn talk(&self, stream: TcpStream) {
        let Ok(mut connection) = Connection::new(stream) else {
            return;
        };
        if self.connections.load(Relaxed) > MAX_CONNECTIONS {
            let _ = refuse(&mut connection, &Refusal(503, "too many connections".into(), None), &[], false);
            return connection.close();
        }
        loop {
            let request = match connection.read() {
                Ok(request) => request,
                Err(Bad::Gone) => return,
                Err(Bad::Status(status, why)) => {
                    let _ = refuse(&mut connection, &Refusal(status, why.into(), None), &[], false);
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
        let given = given.filter(|(kind, _)| kind.eq_ignore_ascii_case("bearer")).map(|(_, given)| given);
        let other = || r.header("x-api-key").filter(|_| !r.has("authorization"));
        // Takes the same time wherever the first difference is.
        given.or_else(other).is_some_and(|given| {
            let (given, key) = (given.trim().as_bytes(), key.as_bytes());
            given.len() == key.len() && given.iter().zip(key).fold(0, |all, (a, b)| all | (a ^ b)) == 0
        })
    }

    fn answer(&self, c: &mut Connection, r: &Request) -> io::Result<()> {
        if let Err(refusal) = self.check(r) {
            return refuse(c, &refusal, &[], r.keep);
        }
        // `check` has seen that the origin is a page of this machine.
        let mut headers = vec![("Cache-Control", "no-store")];
        if let Some(origin) = r.header("origin") {
            headers.extend([("Access-Control-Allow-Origin", origin), ("Vary", "Origin")]);
        }
        if r.method == "OPTIONS" {
            headers.push(("Access-Control-Allow-Methods", "GET, POST, OPTIONS"));
            headers.push(("Access-Control-Allow-Headers", "Authorization, Content-Type, X-Api-Key, Anthropic-Version, Anthropic-Beta"));
            return c.answer(204, &headers, b"", r.keep);
        }
        if let Some((_, kind, text)) = PAGE.iter().find(|(path, ..)| self.options.page && *path == r.path)
            && r.method == "GET"
        {
            headers.extend([("Content-Type", *kind), ("Content-Security-Policy", POLICY)]);
            headers.extend([("X-Content-Type-Options", "nosniff"), ("Referrer-Policy", "no-referrer")]);
            return c.answer(200, &headers, text.as_bytes(), r.keep);
        }
        let ok = |c: &mut Connection, body: Json| {
            let headers = [&headers[..], &[("Content-Type", "application/json")]].concat();
            c.answer(200, &headers, body.to_string().as_bytes(), r.keep)
        };
        // The other names that llama.cpp gives them.
        let path = match r.path.as_str() {
            "/v1/health" => "/health",
            "/chat/completions" => "/v1/chat/completions",
            "/completions" => "/completion",
            "/responses" => "/v1/responses",
            "/responses/input_tokens" => "/v1/responses/input_tokens",
            path => path,
        };
        let method = match path {
            "/health" | "/v1/models" => Some("GET"),
            "/v1/completions" | "/v1/chat/completions" => Some("POST"),
            path if anthropic::is(path) || responses::is(path) => Some("POST"),
            path => llama::method(path, &r.method).or(manage::method(path)),
        };
        let refusal = match path {
            _ if method.is_some_and(|m| r.method != m) => {
                Refusal(405, format!("{} takes {}", r.path, method.unwrap_or_default()), None)
            }
            "/health" => return ok(c, json!({"status": "ok"})),
            _ if !self.authorized(r) => {
                Refusal(401, "the API key is not the one of this server".into(), Some("invalid_api_key"))
            }
            "/v1/models" => {
                let mut data = Vec::new();
                for face in &self.state().loaded {
                    let model = json!({"id": face.name, "object": "model", "created": self.started,
                        "owned_by": "inferllm-rs", "meta": {"n_ctx": face.context, "n_vocab": face.vocabulary}});
                    let adapters = face.adapters();
                    let adapters = adapters.iter().map(|(name, _)| {
                        let mut adapter = model.clone();
                        (adapter["id"], adapter["parent"]) = (name.as_str().into(), face.name.as_str().into());
                        adapter
                    });
                    let adapters: Vec<Json> = adapters.collect();
                    data.push(model);
                    data.extend(adapters);
                }
                if self.options.autoload {
                    // If the directory cannot be read, those in memory still answer.
                    for (name, _) in self.loadable().unwrap_or_default() {
                        if !data.iter().any(|m| m["id"] == name) {
                            data.push(json!({"id": name, "object": "model", "created": self.started, "owned_by": "inferllm-rs"}));
                        }
                    }
                }
                return ok(c, json!({"object": "list", "data": data}));
            }
            "/metrics" => {
                let all: Vec<_> = self.state().loaded.iter().map(|face| face.busy()).collect();
                let (processing, waiting) = all.iter().fold((0, 0), |(a, b), (c, d)| (a + c, b + d));
                let text = self.metrics.lock().unwrap_or_else(PoisonError::into_inner).text(processing, waiting);
                headers.push(("Content-Type", "text/plain; version=0.0.4"));
                return c.answer(200, &headers, text.as_bytes(), r.keep);
            }
            _ if manage::method(path).is_some() => match self.manage(path, r) {
                Ok(body) => return ok(c, body),
                Err(refusal) => refusal,
            },
            // It changes the answers of everybody.
            "/lora-adapters" if r.method == "POST" && self.guarded().is_err() => {
                self.guarded().expect_err("just seen")
            }
            _ if method.is_some() => match self.choose(r, &|| c.gone()) {
                Ok(hold) => match self.server(&hold.0, hold.1.as_ref()).write(c, r, path, &headers) {
                    Ok(Reply::Sent(end)) => return end,
                    Ok(Reply::Whole(body)) => return ok(c, body),
                    Err(refusal) => refusal,
                },
                Err(refusal) => refusal,
            },
            other => Refusal(404, format!("there is no {other}"), None),
        };
        let body = match path {
            _ if anthropic::is(path) => refusal.anthropic(),
            _ if llama::method(path, &r.method).is_some() => refusal.numbered(),
            _ => refusal.json(),
        };
        refuse_with(c, refusal.0, &body, &headers, r.keep)
    }

    /// The model for a request. With room for only one, it is the one there is, whatever `model` says: many clients
    /// send any name. Not if they can be of adapters, whose texts are others.
    fn choose(&self, r: &Request, gone: &dyn Fn() -> bool) -> Result<manage::Hold, Refusal> {
        let several = self.options.models_max > 1 || self.options.autoload || self.options.loras.is_some();
        let named = if several { model_of(r) } else { None };
        let state = self.state();
        let adapter = named.as_ref().and_then(|name| state.loaded.iter().find_map(|face| Some((face, face.adapter(name)?))));
        if let Some((face, adapter)) = adapter {
            self.touch(face);
            let mut hold = manage::Hold::new(face);
            hold.1 = Some(adapter);
            return Ok(hold);
        }
        let found = match &named {
            Some(name) => state.loaded.iter().find(|face| face.is(name)),
            None => state.loaded.first().filter(|_| state.loaded.len() == 1),
        };
        if let Some(face) = found {
            self.touch(face);
            return Ok(manage::Hold::new(face));
        }
        // To look at a model does not load it.
        if let Some(name) = named.as_ref().filter(|_| self.options.autoload && r.method == "POST") {
            drop(state);
            return self.bring(name, gone);
        }
        let coming = state.loading.as_ref().is_some_and(|path| named.as_ref().is_none_or(|name| manage::called(path, name)));
        if coming && (named.is_some() || state.loaded.is_empty()) {
            return Err(Refusal(503, "the model is being loaded".into(), Some("model_not_loaded")));
        }
        if state.loaded.is_empty() {
            return Err(Refusal(503, "no model is loaded".into(), Some("model_not_loaded")));
        }
        let all = state.loaded.iter().map(|face| face.name.as_str()).collect::<Vec<_>>().join(", ");
        Err(match named {
            Some(name) => Refusal(404, format!("the model {name:?} is not loaded; there are: {all}"), Some("model_not_found")),
            None => Refusal(400, format!("model must say which one of the loaded: {all}"), None),
        })
    }
}

/// The model that a request names, in its body or as `?model=`.
fn model_of(r: &Request) -> Option<String> {
    let body = serde_json::from_slice::<Json>(&r.body).ok();
    if let Some(name) = body.as_ref().and_then(|body| body.get("model")?.as_str()) {
        return Some(name.to_string());
    }
    let value = r.query.split('&').find_map(|part| part.strip_prefix("model="))?;
    let (mut bytes, mut rest) = (Vec::new(), value.as_bytes());
    while let [first, after @ ..] = rest {
        let code = after.get(..2).filter(|_| *first == b'%').and_then(|hex| std::str::from_utf8(hex).ok());
        match code.and_then(|hex| u8::from_str_radix(hex, 16).ok()) {
            Some(byte) => {
                bytes.push(byte);
                rest = &after[2..];
            }
            None => {
                bytes.push(if *first == b'+' { b' ' } else { *first });
                rest = after;
            }
        }
    }
    Some(String::from_utf8_lossy(&bytes).into_owned())
}

/// What the model gave for a request.
enum Reply {
    /// To send.
    Whole(Json),
    /// Sent already.
    Sent(io::Result<()>),
}

impl Server<'_> {
    /// The strengths of the adapters that came with the model, and that of the one that the request names.
    fn adapted(&self, mut strengths: Vec<f32>) -> Vec<f32> {
        if let Some(place) = self.adapter {
            strengths.resize(place, 0.0);
            strengths.push(1.0);
        }
        strengths
    }

    /// Answers what needs a model.
    fn write(&self, c: &mut Connection, r: &Request, path: &str, headers: &[(&str, &str)]) -> Result<Reply, Refusal> {
        let chat = path == "/v1/chat/completions";
        let writes = chat || anthropic::is(path) || responses::is(path) || ["/v1/completions", "/completion", "/infill"].contains(&path);
        if let Some(why) = self.face.unable.as_ref().filter(|_| writes) {
            return Err(Refusal(501, why.clone(), None));
        }
        if anthropic::is(path) {
            return self.anthropic(c, r, path, headers);
        }
        if responses::is(path) {
            return self.responses(c, r, path, headers);
        }
        if chat || path == "/v1/completions" {
            let ask = self.ask(&self.body(&r.body)?, chat)?;
            return Ok(Reply::Sent(self.generate(c, r, headers, ask)));
        }
        if embed::is(path) {
            return self.read(path, &object(&r.body)?, &|| c.gone()).map(Reply::Whole);
        }
        Ok(match self.llama(path, r)? {
            llama::Reply::Whole(body) => Reply::Whole(body),
            llama::Reply::Text(native) => Reply::Sent(self.complete(c, r, headers, *native)),
        })
    }

    /// The body of a request to generate, with the defaults of the server for what it does not say.
    fn body(&self, body: &[u8]) -> Result<Map<String, Json>, Refusal> {
        Ok(self.with_defaults(object(body)?))
    }

    fn with_defaults(&self, mut body: Map<String, Json>) -> Map<String, Json> {
        for (name, value) in &self.options.defaults {
            let others: &[&str] = match name.as_str() {
                "n_predict" => &["max_tokens", "max_completion_tokens"],
                "repeat_penalty" => &["repetition_penalty"],
                "reasoning_budget_tokens" => &["thinking_budget_tokens"],
                _ => &[],
            };
            let given = |n: &str| body.get(n).is_some_and(|v| !v.is_null());
            // An empty list is none given, as in llama.cpp.
            let empty = name == "stop" && body.get("stop").is_some_and(|v| v.as_array().is_some_and(Vec::is_empty));
            if empty || (!given(name) && !others.iter().any(|n| given(n))) {
                body.insert(name.clone(), value.clone());
            }
        }
        body
    }

    /// Reads the body of a request to generate.
    fn ask(&self, body: &Map<String, Json>, chat: bool) -> Result<Ask, Refusal> {
        let given = |name: &str| body.get(name).filter(|v| !v.is_null());
        unsupported(body, chat)?;

        let whole = |name: &str, default: usize, least: u64| match given(name) {
            None => Ok(default),
            Some(v) => match v.as_u64() {
                Some(n) if n >= least => Ok(n.min(u32::MAX.into()) as usize),
                _ => bad(format!("{name} must be a whole number from {least} on")),
            },
        };
        let range = |name: &str, default: f32, lo: f64, hi: f64| match given(name) {
            None => Ok(default),
            Some(v) => match v.as_f64() {
                Some(n) if (lo..=hi).contains(&n) => Ok(n as f32),
                _ => bad(format!("{name} must be a number from {lo} to {hi}")),
            },
        };
        let stops = stops(given("stop"))?;
        let seed = match given("seed") {
            None => random_seed(),
            // llama.cpp's way to ask for any.
            Some(v) if v.as_i64() == Some(-1) => random_seed(),
            Some(v) => match v.as_i64().map(|n| n as u64).or(v.as_u64()) {
                Some(n) => n,
                None => return bad("seed must be a whole number"),
            },
        };

        let presence_penalty = range("presence_penalty", 0.0, -2.0, 2.0)?;
        let frequency_penalty = range("frequency_penalty", 0.0, -2.0, 2.0)?;
        let logit_bias = self.parse_logit_bias(given("logit_bias"))?;
        let logprobs = parse_logprobs(body, chat)?;

        let (raw_tools, tools, tool_choice) = if chat {
            parse_tools(body)?
        } else {
            if given("tools").is_some() || given("tool_choice").is_some() {
                return bad("tools are only supported on /v1/chat/completions");
            }
            (Vec::new(), Vec::new(), ToolChoice::None)
        };

        let explicit_grammar = parse_grammar(body, self.tokenizer)?;
        let grammar = match explicit_grammar {
            Some(g) => Some(g),
            None => tool_call_grammar(&tools, &tool_choice)?,
        };

        let prompts = if chat {
            vec![self.conversation(body, &raw_tools, &tool_choice)?]
        } else {
            self.prompts(given("prompt"))?
        };
        let (prompts, echoes) = if chat { (prompts, Vec::new()) } else { self.sides(body, prompts)? };
        for prompt in &prompts {
            if prompt.is_empty() {
                return bad("the prompt is empty");
            }
            self.reads(prompt)?;
        }
        let (mark, start) = if chat && self.face.linear {
            let mut body = body.clone();
            body.insert("add_generation_prompt".into(), false.into());
            let without = self.conversation(&body, &raw_tools, &tool_choice).ok();
            let mark = without.and_then(|without| batch::mark(&prompts[0], &without));
            // Where another conversation with the same system and tools will be other: nobody starts with this character.
            let messages = body["messages"].as_array().into_iter().flatten();
            let system = messages.take_while(|m| m["role"] == "system" || m["role"] == "developer").cloned();
            let other = system.chain([json!({"role": "user", "content": "\u{1}"})]).collect();
            body.insert("messages".into(), other);
            let other = self.conversation(&body, &raw_tools, &tool_choice).ok();
            (mark, other.and_then(|other| batch::mark(&prompts[0], &other)))
        } else {
            (None, None)
        };
        let n = whole("n", 1, 1)?;
        if n.saturating_mul(prompts.len()) > MAX_CHOICES {
            return bad(format!("more than {MAX_CHOICES} texts in a request"));
        }
        // The new name of the limit in conversations goes first. OpenAI's is 16 for a plain text.
        let max = whole("max_tokens", if chat { usize::MAX } else { 16 }, 1)?;
        let max = if chat { whole("max_completion_tokens", max, 1)? } else { max };
        // llama.cpp's name, which it reads before the others. -1 is no limit.
        let max = match given("n_predict") {
            Some(v) if v.as_i64() == Some(-1) => usize::MAX,
            _ => whole("n_predict", max, 1)?,
        };
        let [temperature, top_p, min_p] = [
            range("temperature", 0.8, 0.0, 100.0)?,
            range("top_p", 0.95, 0.0, 1.0)?,
            range("min_p", 0.05, 0.0, 1.0)?,
        ];
        let mut sampler = Sampler::new(temperature, whole("top_k", 40, 0)?, top_p, min_p, seed);
        sampler.presence_penalty = presence_penalty;
        sampler.frequency_penalty = frequency_penalty;
        sampler.logit_bias = logit_bias;
        sampler.top_logprobs = logprobs;
        sampler.prompt_logprobs = !echoes.is_empty();
        let tuned = llama::tune(body, &mut sampler, self.context, self.face)?;
        if flag(given("post_sampling_probs"), "post_sampling_probs")? && logprobs.is_some() {
            return bad("post_sampling_probs is only supported on /completion");
        }
        let called = tool_choice != ToolChoice::None;
        self.suits(&prompts, &sampler, grammar.is_some())?;
        Ok(Ask {
            chat,
            prompts,
            n,
            max,
            sampler,
            logprobs,
            grammar,
            tools,
            tool_choice,
            seed,
            stops,
            ignore_end: flag(given("ignore_eos"), "ignore_eos")?,
            stream: flag(given("stream"), "stream")?,
            usage: flag(given("stream_options").and_then(|o| o.get("include_usage")), "include_usage")?,
            strengths: self.adapted(tuned.strengths),
            mark,
            limits: tuned.limits,
            extra: Extra { reuse: tuned.reuse, start },
            echoes,
            shown: [preserved(body, self.tokenizer)?, if chat { self.signs(called) } else { Vec::new() }].concat(),
        })
    }

    /// The tokens of control that say where the thinking is and, if it can, what the model `calls`.
    fn signs(&self, calls: bool) -> Vec<u32> {
        let thinking = formats::THINKING.iter().flat_map(|(open, close)| [open.trim_end(), close]).chain(["<|channel>"]);
        let tools = formats::MARKS.into_iter().chain(formats::SIGNS).filter(|_| calls);
        let sections = formats::SECTIONS.iter().filter(|(_, _, kind)| calls || *kind != formats::Section::Calls);
        let sections = sections.flat_map(|(open, close, _)| [*open, *close]);
        let messages = formats::MESSAGES.into_iter().filter(|_| self.tokenizer.has_channels());
        one_token(thinking.chain(tools).chain(messages).chain(sections), self.tokenizer)
    }

    /// Where each token of `prompt` starts in `echo`. What the text does not have, a token or a space, is at the start.
    fn offsets(&self, prompt: &[u32], echo: &str) -> Vec<usize> {
        let mut end = 0;
        let starts: Vec<usize> = prompt.iter().map(|&id| {
            let start = end;
            end += self.tokenizer.bytes(id, true).len();
            start
        }).collect();
        starts.iter().map(|at| at.saturating_sub(end.saturating_sub(echo.len()))).collect()
    }

    /// The prompts with `suffix` after the place to write, and with `echo` the text of each one.
    fn sides(&self, body: &Map<String, Json>, prompts: Vec<Vec<u32>>) -> Result<(Vec<Vec<u32>>, Vec<String>), Refusal> {
        let mut echoes = Vec::new();
        if flag(body.get("echo"), "echo")? {
            if self.face.answers.is_some() {
                return bad("echo does not go with a model that answers with another text");
            }
            let given = |name: &str| body.get(name).is_some_and(|v| !v.is_null() && *v != "");
            if given("logprobs") && given("suffix") {
                return bad("echo with logprobs does not go with suffix");
            }
            // The texts as they came: their tokens may have others at the start.
            let texts: Vec<Option<&str>> = match &body["prompt"] {
                Json::Array(all) if !all[0].is_number() => all.iter().map(Json::as_str).collect(),
                one => vec![one.as_str()],
            };
            let text = |(text, ids): (&Option<&str>, &Vec<u32>)| text.map_or_else(|| self.tokenizer.decode(ids, true), str::to_string);
            echoes = texts.iter().zip(&prompts).map(text).collect();
        }
        let suffix = match body.get("suffix") {
            None | Some(Json::Null) => return Ok((prompts, echoes)),
            Some(Json::String(s)) if s.is_empty() => return Ok((prompts, echoes)),
            Some(Json::String(s)) => s,
            Some(_) => return bad("suffix must be a text"),
        };
        self.measure(suffix)?;
        let after = self.tokenizer.encode_raw(suffix, false);
        // The first token of the text goes before everything.
        let bos = self.tokenizer.bos.filter(|_| self.tokenizer.add_bos);
        let around = |ids: Vec<u32>| self.around(ids.strip_prefix(bos.as_slice()).unwrap_or(&ids), &after);
        Ok((prompts.into_iter().map(around).collect::<Result<_, _>>()?, echoes))
    }

    fn parse_logit_bias(&self, raw: Option<&Json>) -> Result<HashMap<u32, f32>, Refusal> {
        let Some(raw) = raw else {
            return Ok(HashMap::new());
        };
        let Some(map) = raw.as_object() else {
            return bad("logit_bias must be an object mapping token ids to biases");
        };
        let mut out = HashMap::with_capacity(map.len());
        for (k, v) in map {
            let Ok(id) = k.parse::<u32>() else {
                return bad(format!("logit_bias key {k:?} is not a token id"));
            };
            if id as usize >= self.vocabulary {
                return bad(format!("logit_bias token id {id} is out of vocabulary"));
            }
            let Some(bias) = v.as_f64().filter(|b| (-100.0..=100.0).contains(b)) else {
                return bad(format!("logit_bias for {k} must be a number from -100 to 100"));
            };
            out.insert(id, bias as f32);
        }
        Ok(out)
    }

    /// Whether the model can read `prompt` and write after it.
    fn reads(&self, prompt: &[u32]) -> Result<(), Refusal> {
        match self.face.answers {
            Some((most, _)) if prompt.len() > most => {
                let why = format!("the prompt has {} tokens, and the model reads {most}", prompt.len());
                Err(Refusal(400, why, Some("context_length_exceeded")))
            }
            Some((_, start)) if prompt.contains(&start) => bad(format!("token {start}, which starts what the model writes, cannot be in the prompt")),
            _ => self.fits(prompt.len()),
        }
    }

    /// Whether the model can write after all of `prompts` as it is asked to.
    fn suits(&self, prompts: &[Vec<u32>], sampler: &Sampler, grammar: bool) -> Result<(), Refusal> {
        let Some(how) = self.face.diffusion else { return Ok(()) };
        let checked = prompts.iter().try_for_each(|prompt| how.check(sampler, grammar, prompt));
        checked.map_err(|e| Refusal(400, e.to_string(), None))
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

    fn conversation(&self, body: &Map<String, Json>, tools: &[Json], choice: &ToolChoice) -> Result<Vec<u32>, Refusal> {
        let text = self.written(body, tools, choice)?;
        self.measure(&text)?;
        Ok(self.tokenizer.encode_chat(&text))
    }

    /// The text of a conversation.
    fn written(&self, body: &Map<String, Json>, tools: &[Json], choice: &ToolChoice) -> Result<String, Refusal> {
        let Some(template) = self.template else {
            return bad("the model has no chat template: use /v1/completions");
        };
        let messages = match body.get("messages") {
            Some(Json::Array(messages)) if !messages.is_empty() => messages,
            _ => return bad("messages must be a list with something in it"),
        };
        let messages = messages.iter().map(message).collect::<Result<Vec<_>, _>>()?;
        let mut vars = match body.get("chat_template_kwargs") {
            None | Some(Json::Null) => Map::new(),
            Some(Json::Object(vars)) => vars.clone(),
            Some(_) => return bad("chat_template_kwargs must be an object"),
        };
        if !tools.is_empty() && *choice != ToolChoice::None {
            vars.entry("tools".to_string()).or_insert_with(|| Json::Array(tools.to_vec()));
        }
        // The name that North's template gives it.
        if let Some(on) = vars.get("enable_thinking").filter(|on| on.is_boolean()).cloned() {
            vars.entry("reasoning").or_insert(on);
        }
        let answer = match body.get("add_generation_prompt") {
            None | Some(Json::Null) => true,
            given => flag(given, "add_generation_prompt")?,
        };
        // Most templates write the arguments of a call as JSON, and would write a text between quotes. The others
        // join them to a text, which fails with an object.
        let mut read = messages.clone();
        for call in read.iter_mut().filter_map(|m| m.get_mut("tool_calls")?.as_array_mut()).flatten() {
            let args = call.pointer_mut("/function/arguments");
            if let Some(args) = args
                && let Some(object) = args.as_str().and_then(|a| serde_json::from_str(a).ok()).filter(Json::is_object)
            {
                *args = object;
            }
        }
        let text = template.render(&Json::Array(read), &vars, answer);
        let text = text.or_else(|_| template.render(&Json::Array(messages), &vars, answer));
        text.map_err(|e| Refusal(400, e.to_string(), None))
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

    /// Puts the texts of a request in the queue.
    fn submit(&self, ask: &Ask) -> (Choices, Events) {
        let (sender, from) = channel();
        let mut choices = Choices(Vec::new());
        for (p, prompt) in ask.prompts.iter().enumerate() {
            let echo = ask.echoes.get(p).cloned().unwrap_or_default();
            let (mut logprobs, mut offsets) = (Vec::new(), Vec::new());
            if ask.sampler.prompt_logprobs && ask.logprobs.is_some() {
                // Nothing says how likely the first one was, which is null in JSON.
                logprobs.push(TokenLogprob { id: prompt[0], logprob: f32::NAN, top: Vec::new() });
                offsets = self.offsets(prompt, &echo);
            }
            for k in 0..ask.n {
                let (index, quit) = (p * ask.n + k, Arc::new(AtomicBool::new(false)));
                let text = Text {
                    prompt: prompt.clone(),
                    max: ask.max,
                    sampler: ask.sampler.clone().seeded(ask.seed.wrapping_add(k as u64)),
                    ignore_end: ask.ignore_end,
                    grammar: ask.grammar.clone(),
                    strengths: Some(ask.strengths.clone()),
                    mark: ask.mark,
                };
                choices.0.push(Choice {
                    stream: TextStream::new(ask.stops.clone()).alone(self.face.answers.is_some()),
                    limits: ask.limits,
                    shown: ask.shown.clone(),
                    blanks: None,
                    text: echo.clone(),
                    cached: 0,
                    ids: Vec::new(),
                    started: None,
                    written: None,
                    finish: None,
                    quit: quit.clone(),
                    logprobs: logprobs.clone(),
                    offsets: offsets.clone(),
                    pending_lp: None,
                    last_lp: None,
                });
                let client = Client { extra: ask.extra, index, events: sender.clone(), quit };
                // It fails if the model has been unloaded, and then `Events` says so.
                let _ = self.face.orders.send(Order::Text(Box::new((text, client))));
            }
        }
        (choices, Events { from, looked: Instant::now() })
    }

    fn generate(&self, c: &mut Connection, r: &Request, headers: &[(&str, &str)], ask: Ask) -> io::Result<()> {
        let (mut choices, mut events) = self.submit(&ask);
        let read: usize = ask.prompts.iter().map(Vec::len).sum();
        let number = self.answers.fetch_add(1, Relaxed);
        let (kind, object) = if ask.chat { ("chatcmpl", "chat.completion") } else { ("cmpl", "text_completion") };
        let id = format!("{kind}-{:x}-{number:x}", self.started);
        let created = now();
        let frame = |object: &str, choices: Json| {
            json!({"id": id, "object": object, "created": created, "model": self.name, "choices": choices})
        };
        let usage = |all: &[Choice]| {
            let written: usize = all.iter().map(|c| c.ids.len()).sum();
            let cached: usize = all.iter().step_by(ask.n).map(|c| c.cached).sum();
            json!({"prompt_tokens": read, "completion_tokens": written, "total_tokens": read + written,
                "prompt_tokens_details": {"cached_tokens": cached}})
        };

        let channels = self.tokenizer.has_channels();
        let tools_active = ask.chat && (channels || !ask.tools.is_empty() && ask.tool_choice != ToolChoice::None);

        if !ask.stream {
            let mut failed = None;
            while let Some((index, event)) = events.next(&choices.0, &|| c.gone())? {
                if let Err(refusal) = choices.0[index].take(event, self.tokenizer) {
                    failed = Some(refusal);
                    break;
                }
            }
            if let Some(refusal) = failed {
                return refuse(c, &refusal, headers, r.keep);
            }
            let choice = |(i, c): (usize, &Choice)| {
                let logprobs = match ask.logprobs {
                    None => Json::Null,
                    Some(_) if ask.chat => chat_logprobs(&c.logprobs, self.tokenizer),
                    Some(k) => completion_logprobs(&c.logprobs, &c.offsets, k, self.tokenizer),
                };
                if ask.chat {
                    let mut mixed = self.mixed_parts(&ask);
                    let pieces = if tools_active { mixed.take(&c.text, true) } else { Vec::new() };
                    if mixed.called() || channels {
                        let (mut content, mut thinking, mut tool_calls) = (String::new(), String::new(), Vec::new());
                        for piece in pieces {
                            match piece {
                                Piece::Text(text) => content += &text,
                                Piece::Call(name) => tool_calls.push(tool_call(&id, i, tool_calls.len(), &name)),
                                Piece::Arguments(all) => {
                                    if let Some(call) = tool_calls.last_mut() {
                                        call["function"]["arguments"] = all.into();
                                    }
                                }
                                Piece::Thinking(text) => thinking += &text,
                                Piece::End => {}
                            }
                        }
                        let called = mixed.called();
                        let mut msg = json!({
                            "role": "assistant",
                            "content": if called { Some(content.trim()).filter(|t| !t.is_empty()) } else { Some(&content[..]) },
                        });
                        if called {
                            msg["tool_calls"] = tool_calls.into();
                        }
                        if !thinking.is_empty() {
                            msg["reasoning_content"] = thinking.into();
                        }
                        return json!({
                            "index": i,
                            "message": msg,
                            "logprobs": logprobs,
                            "finish_reason": if called { Some("tool_calls") } else { c.finish },
                        });
                    }
                    json!({
                        "index": i,
                        "message": {"role": "assistant", "content": c.text},
                        "logprobs": logprobs,
                        "finish_reason": c.finish,
                    })
                } else {
                    json!({
                        "index": i,
                        "text": c.text,
                        "logprobs": logprobs,
                        "finish_reason": c.finish,
                    })
                }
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
        let piece = |index: usize,
                     text: Option<&str>,
                     first: bool,
                     finish: Option<&str>,
                     lp: Json| {
            let mut one = json!({"index": index, "logprobs": lp, "finish_reason": finish});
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
            let all: String = (0..choices.0.len())
                .map(|i| piece(i, Some(""), true, None, Json::Null))
                .collect();
            out.send(&all)?;
        }
        if !ask.echoes.is_empty() {
            let all: String = choices.0.iter().enumerate().map(|(i, c)| {
                let lp = ask.logprobs.map_or(Json::Null, |k| completion_logprobs(&c.logprobs, &c.offsets[..c.logprobs.len()], k, self.tokenizer));
                piece(i, Some(&c.text), true, None, lp)
            }).collect();
            out.send(&all)?;
        }
        // With how many logprobs and calls have been sent.
        let mut mixed: Vec<_> = choices.0.iter().filter(|_| tools_active).map(|_| (self.mixed_parts(&ask), 0, 0)).collect();
        while let Some((index, event)) = events.next(&choices.0, &|| out.gone())? {
            let choice = &mut choices.0[index];
            let (before, known) = (choice.finish, choice.logprobs.len());
            let text = match choice.take(event, self.tokenizer) {
                Ok(text) => text,
                Err(refusal) => {
                    out.send(&format!("data: {}\n\n", refusal.json()))?;
                    return out.end();
                }
            };
            if tools_active {
                let (mixed, told, calls) = &mut mixed[index];
                let end = before.is_none() && choice.finish.is_some();
                // Those of the tokens that wait go with the next piece.
                let mut left = || {
                    if *told == choice.logprobs.len() {
                        return Json::Null;
                    }
                    let from = std::mem::replace(told, choice.logprobs.len());
                    chat_logprobs(&choice.logprobs[from..], self.tokenizer)
                };
                let mut lines = String::new();
                for new in mixed.take(&choice.text, end) {
                    let call = match new {
                        Piece::Text(text) => {
                            lines += &piece(index, Some(&text), false, None, left());
                            continue;
                        }
                        Piece::Call(name) => {
                            *calls += 1;
                            let mut call = tool_call(&id, index, *calls - 1, &name);
                            call["index"] = (*calls - 1).into();
                            call
                        }
                        Piece::Arguments(new) => json!({"index": *calls - 1, "function": {"arguments": new}}),
                        Piece::Thinking(text) => {
                            let one = json!({"index": index, "delta": {"reasoning_content": text}, "logprobs": left(),
                                "finish_reason": null});
                            lines += &line(json!([one]), Json::Null);
                            continue;
                        }
                        Piece::End => continue,
                    };
                    let one = json!({"index": index, "delta": {"tool_calls": [call]}, "logprobs": left(),
                        "finish_reason": null});
                    lines += &line(json!([one]), Json::Null);
                }
                if end {
                    let rest = left();
                    if !rest.is_null() {
                        lines += &piece(index, Some(""), false, None, rest);
                    }
                    let finish = if mixed.called() { Some("tool_calls") } else { choice.finish };
                    lines += &piece(index, None, false, finish, Json::Null);
                }
                if !lines.is_empty() {
                    out.send(&lines)?;
                }
                continue;
            }
            let mut lines = String::new();
            let lp_json = match (&choice.logprobs[known..], ask.logprobs) {
                ([], _) | (_, None) => Json::Null,
                (new, Some(_)) if ask.chat => chat_logprobs(new, self.tokenizer),
                (new, Some(k)) => completion_logprobs(new, &choice.offsets[known..][..new.len()], k, self.tokenizer),
            };
            if !text.is_empty() || !lp_json.is_null() {
                lines += &piece(index, Some(&text), false, None, lp_json);
            }
            if before.is_none() && choice.finish.is_some() {
                lines += &piece(index, None, false, choice.finish, Json::Null);
            }
            if !lines.is_empty() {
                out.send(&lines)?;
            }
        }
        if ask.usage {
            out.send(&line(json!([]), usage(&choices.0)))?;
        }
        out.send("data: [DONE]\n\n")?;
        out.end()
    }
}

/// The object that a body must be.
fn object(body: &[u8]) -> Result<Map<String, Json>, Refusal> {
    match serde_json::from_slice(body) {
        Ok(Json::Object(body)) => Ok(body),
        Ok(_) => bad("the body is not an object"),
        Err(e) => bad(format!("the body is not JSON: {e}")),
    }
}

fn flag(v: Option<&Json>, name: &str) -> Result<bool, Refusal> {
    match v {
        None | Some(Json::Null) => Ok(false),
        Some(Json::Bool(b)) => Ok(*b),
        Some(_) => bad(format!("{name} must be true or false")),
    }
}

fn stops(v: Option<&Json>) -> Result<Vec<String>, Refusal> {
    match v {
        None => Ok(Vec::new()),
        Some(Json::String(s)) => Ok(vec![s.clone()]),
        Some(Json::Array(all)) => {
            let texts = all.iter().map(|s| s.as_str().map(str::to_string)).collect::<Option<Vec<_>>>();
            texts
                .filter(|t| t.len() <= MAX_STOPS)
                .ok_or_else(|| Refusal(400, format!("stop must be a text or a list of up to {MAX_STOPS}"), None))
        }
        Some(_) => bad("stop must be a text or a list of them"),
    }
}

fn chat_logprobs(lps: &[TokenLogprob], tokenizer: &Tokenizer) -> Json {
    let entry = |id: u32, logprob: f32| {
        let bytes = tokenizer.bytes(id, false);
        let token = String::from_utf8_lossy(&bytes).into_owned();
        json!({"token": token, "logprob": logprob, "bytes": bytes})
    };
    let content: Vec<Json> = lps
        .iter()
        .map(|lp| {
            let mut item = entry(lp.id, lp.logprob);
            let top: Vec<Json> = lp.top.iter().map(|&(id, p)| entry(id, p)).collect();
            item["top_logprobs"] = Json::Array(top);
            item
        })
        .collect();
    json!({"content": content})
}

fn completion_logprobs(
    lps: &[TokenLogprob],
    offsets: &[usize],
    top_k: usize,
    tokenizer: &Tokenizer,
) -> Json {
    let tok = |id: u32| String::from_utf8_lossy(&tokenizer.bytes(id, true)).into_owned();
    let tokens: Vec<Json> = lps.iter().map(|lp| Json::String(tok(lp.id))).collect();
    let token_logprobs: Vec<Json> = lps.iter().map(|lp| json!(lp.logprob)).collect();
    let top_logprobs: Vec<Json> = lps
        .iter()
        .map(|lp| {
            if top_k == 0 || lp.logprob.is_nan() {
                Json::Null
            } else {
                let mut m = Map::new();
                for &(id, p) in &lp.top {
                    m.entry(tok(id)).or_insert_with(|| json!(p));
                }
                Json::Object(m)
            }
        })
        .collect();
    let text_offset: Vec<Json> = offsets.iter().map(|&o| json!(o)).collect();
    json!({
        "tokens": tokens,
        "token_logprobs": token_logprobs,
        "top_logprobs": top_logprobs,
        "text_offset": text_offset,
    })
}

/// The call `n` of a choice, without its arguments.
fn tool_call(req_id: &str, choice_idx: usize, n: usize, name: &str) -> Json {
    json!({
        "id": format!("call_{req_id}_{choice_idx}_{n}"),
        "type": "function",
        "function": {"name": name, "arguments": ""},
    })
}

fn parse_logprobs(body: &Map<String, Json>, chat: bool) -> Result<Option<usize>, Refusal> {
    let given = |name: &str| body.get(name).filter(|v| !v.is_null());
    if chat {
        let enabled = match given("logprobs") {
            None => false,
            Some(Json::Bool(b)) => *b,
            Some(_) => return bad("logprobs must be true or false on /v1/chat/completions"),
        };
        let top = match given("top_logprobs") {
            None => None,
            Some(v) => match v.as_u64() {
                Some(n) if n <= 20 => Some(n as usize),
                _ => return bad("top_logprobs must be a whole number from 0 to 20"),
            },
        };
        if top.is_some() && !enabled {
            return bad("top_logprobs requires logprobs to be true");
        }
        Ok(enabled.then_some(top.unwrap_or(0)))
    } else {
        match given("logprobs") {
            None => Ok(None),
            Some(v) => match v.as_u64() {
                Some(n) if n <= 5 => Ok(Some(n as usize)),
                _ => bad("logprobs must be a whole number from 0 to 5 on /v1/completions"),
            },
        }
    }
}

fn parse_grammar(body: &Map<String, Json>, tokenizer: &Tokenizer) -> Result<Option<Grammar>, Refusal> {
    let given = |name: &str| body.get(name).filter(|v| !v.is_null());
    let gbnf = match given("grammar") {
        None => None,
        Some(Json::String(src)) if src.trim().is_empty() => None,
        Some(Json::String(src)) => Some(Grammar::gbnf_of(src, tokenizer).map_err(|e| Refusal(400, e.to_string(), None))?),
        Some(_) => return bad("grammar must be a GBNF string"),
    };
    // llama.cpp's own option, where an empty schema is any object.
    let schema = match given("json_schema") {
        None => None,
        Some(Json::Object(s)) if s.is_empty() => Some(Grammar::json_object()),
        Some(schema) => Some(Grammar::json_schema(schema).map_err(|e| Refusal(400, e.to_string(), None))?),
    };
    let fmt = match given("response_format") {
        None => None,
        Some(Json::Object(obj)) => match obj.get("type").and_then(Json::as_str) {
            Some("text") => None,
            Some("json_object") => Some(Grammar::json_object()),
            Some("json_schema") => {
                let Some(js) = obj.get("json_schema").and_then(Json::as_object) else {
                    return bad("response_format.json_schema must be an object");
                };
                let Some(schema) = js.get("schema") else {
                    return bad("response_format.json_schema.schema is required");
                };
                Some(Grammar::json_schema(schema).map_err(|e| Refusal(400, e.to_string(), None))?)
            }
            Some(other) => return bad(format!("response_format type {other:?} is not supported")),
            None => return bad("response_format must have a string type"),
        },
        Some(_) => return bad("response_format must be an object"),
    };
    let mut all = [gbnf, schema, fmt, parse_structured(body, tokenizer)?].into_iter().flatten();
    let one = all.next();
    match all.next() {
        Some(_) => bad("grammar, json_schema, response_format and structured_outputs cannot go together"),
        None => one.map(|grammar| triggered(grammar, body, tokenizer)).transpose(),
    }
}

/// llama.cpp's `preserved_tokens`: texts, of which those that are one token count. If it is of control, it is part of
/// the answer.
fn preserved(body: &Map<String, Json>, tokenizer: &Tokenizer) -> Result<Vec<u32>, Refusal> {
    let texts = match body.get("preserved_tokens") {
        None | Some(Json::Null) => return Ok(Vec::new()),
        Some(v) => v.as_array().and_then(|all| all.iter().map(Json::as_str).collect::<Option<Vec<_>>>()),
    };
    let Some(texts) = texts else { return bad("preserved_tokens must be a list of texts") };
    Ok(one_token(texts.into_iter(), tokenizer))
}

/// The tokens of those texts that are one.
fn one_token<'a>(texts: impl Iterator<Item = &'a str>, tokenizer: &Tokenizer) -> Vec<u32> {
    let one = |text: &str| match tokenizer.encode_raw(text, true)[..] {
        [id] => Some(id),
        _ => None,
    };
    texts.filter_map(one).collect()
}

/// The grammar as it waits with `grammar_lazy` for one of `grammar_triggers`, llama.cpp's options.
fn triggered(grammar: Grammar, body: &Map<String, Json>, tokenizer: &Tokenizer) -> Result<Grammar, Refusal> {
    let shown = preserved(body, tokenizer)?;
    let grammar = grammar.showing(tokenizer, &shown);
    if !flag(body.get("grammar_lazy"), "grammar_lazy")? {
        return Ok(grammar);
    }
    let Some(triggers) = body.get("grammar_triggers").and_then(Json::as_array) else {
        return bad("grammar_lazy needs grammar_triggers, a list");
    };
    let (mut texts, mut tokens) = (Vec::new(), Vec::new());
    for trigger in triggers {
        match (trigger["type"].as_u64(), trigger["value"].as_str(), trigger["token"].as_u64()) {
            (Some(0), _, Some(id)) => tokens.push(u32::try_from(id).unwrap_or(u32::MAX)),
            (Some(1), Some(word), _) => match tokenizer.encode_raw(word, true)[..] {
                // As in llama.cpp, because it may be of control and not be seen.
                [id] if !shown.contains(&id) => {
                    return bad(format!("the trigger {word:?} is one token: put it in preserved_tokens too"));
                }
                [id] => tokens.push(id),
                _ => texts.push(Trigger::Text(word.to_string())),
            },
            (Some(2), Some(src), _) => texts.push(Trigger::Regex(src.to_string())),
            (Some(3), Some(src), _) => texts.push(Trigger::WholeRegex(src.to_string())),
            _ => return bad("each of grammar_triggers must be {\"type\": 0, \"token\": number} or {\"type\": 1, 2 or 3, \"value\": text}"),
        }
    }
    grammar.lazy(tokenizer, &texts, &tokens).map_err(|e| Refusal(400, e.to_string(), None))
}

/// vLLM's option: `structured_outputs` with one of `choice`, `regex`, `json`, `grammar` and `json_object`.
fn parse_structured(body: &Map<String, Json>, tokenizer: &Tokenizer) -> Result<Option<Grammar>, Refusal> {
    // Those before vLLM 0.12. To leave them out without a word would give a free text.
    for old in ["guided_choice", "guided_regex", "guided_json", "guided_grammar"] {
        if body.get(old).is_some_and(|v| !v.is_null()) {
            return bad(format!("{old} is not supported: use structured_outputs with {:?}", &old["guided_".len()..]));
        }
    }
    let wanted = match body.get("structured_outputs") {
        None | Some(Json::Null) => return Ok(None),
        Some(Json::Object(wanted)) => wanted,
        Some(_) => return bad("structured_outputs must be an object"),
    };
    let mut wanted = wanted.iter().filter(|(_, v)| !v.is_null() && **v != false);
    let (Some((kind, value)), None) = (wanted.next(), wanted.next()) else {
        return bad("structured_outputs must have one of choice, regex, json, grammar and json_object, and no other option");
    };
    let grammar = match (kind.as_str(), value) {
        ("choice", Json::Array(all)) => match all.iter().map(Json::as_str).collect::<Option<Vec<_>>>() {
            Some(all) => Grammar::choice(&all),
            None => return bad("structured_outputs.choice must be a list of texts"),
        },
        ("regex", Json::String(src)) => Grammar::regex(src),
        ("grammar", Json::String(src)) => Grammar::gbnf_of(src, tokenizer),
        ("json", Json::String(src)) => match serde_json::from_str(src) {
            Ok(schema) => Grammar::json_schema(&schema),
            Err(e) => return bad(format!("structured_outputs.json: {e}")),
        },
        ("json", schema) => Grammar::json_schema(schema),
        ("json_object", Json::Bool(true)) => Ok(Grammar::json_object()),
        ("choice" | "regex" | "grammar" | "json_object", _) => return bad(format!("structured_outputs.{kind} has a value of another type")),
        _ => return bad(format!("structured_outputs.{kind} is not supported")),
    };
    grammar.map(Some).map_err(|e| Refusal(400, e.to_string(), None))
}

fn parse_tools(body: &Map<String, Json>) -> Result<(Vec<Json>, Vec<ToolDef>, ToolChoice), Refusal> {
    let given = |name: &str| body.get(name).filter(|v| !v.is_null());
    let raw = match given("tools") {
        None => Vec::new(),
        Some(Json::Array(arr)) => arr.clone(),
        Some(_) => return bad("tools must be a list"),
    };
    let mut defs = Vec::with_capacity(raw.len());
    for item in &raw {
        let Some(obj) = item.as_object() else {
            return bad("every tool must be an object");
        };
        if obj.get("type").and_then(Json::as_str) != Some("function") {
            return bad("every tool must have type \"function\"");
        }
        let Some(func) = obj.get("function").and_then(Json::as_object) else {
            return bad("every tool must have a function object");
        };
        let Some(name) = func.get("name").and_then(Json::as_str).filter(|s| !s.is_empty()) else {
            return bad("every tool function must have a non-empty name");
        };
        let parameters = match func.get("parameters") {
            None | Some(Json::Null) => json!({"type": "object"}),
            Some(p @ Json::Object(_)) => p.clone(),
            Some(_) => return bad("tool function parameters must be a JSON Schema object"),
        };
        defs.push(ToolDef {
            name: name.to_string(),
            parameters,
        });
    }
    let choice = match given("tool_choice") {
        None => {
            if defs.is_empty() {
                ToolChoice::None
            } else {
                ToolChoice::Auto
            }
        }
        Some(Json::String(s)) => match s.as_str() {
            "none" => ToolChoice::None,
            "auto" => {
                if defs.is_empty() {
                    ToolChoice::None
                } else {
                    ToolChoice::Auto
                }
            }
            "required" => {
                if defs.is_empty() {
                    return bad("tool_choice \"required\" needs at least one tool");
                }
                ToolChoice::Required
            }
            other => return bad(format!("tool_choice {other:?} is not supported")),
        },
        Some(Json::Object(obj)) => {
            if obj.get("type").and_then(Json::as_str) != Some("function") {
                return bad("tool_choice object must have type \"function\"");
            }
            let Some(name) = obj
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(Json::as_str)
                .filter(|s| !s.is_empty())
            else {
                return bad("tool_choice function must specify a name");
            };
            if !defs.iter().any(|t| t.name == name) {
                return bad(format!("tool_choice refers to unknown tool {name:?}"));
            }
            ToolChoice::Named(name.to_string())
        }
        Some(_) => return bad("tool_choice must be a string or function selector"),
    };
    Ok((raw, defs, choice))
}

fn tool_call_grammar(defs: &[ToolDef], choice: &ToolChoice) -> Result<Option<Grammar>, Refusal> {
    let one = |t: &ToolDef| {
        json!({
            "type": "object",
            "properties": {
                "name": {"const": t.name},
                "arguments": t.parameters,
            },
            "required": ["name", "arguments"],
            "additionalProperties": false,
        })
    };
    let schema = match choice {
        ToolChoice::None | ToolChoice::Auto => return Ok(None),
        ToolChoice::Named(name) => {
            let def = defs.iter().find(|t| &t.name == name).expect("validated");
            one(def)
        }
        ToolChoice::Required => {
            if defs.len() == 1 {
                one(&defs[0])
            } else {
                json!({"anyOf": defs.iter().map(one).collect::<Vec<_>>()})
            }
        }
    };
    Grammar::json_schema(&schema)
        .map(Some)
        .map_err(|e| Refusal(400, e.to_string(), None))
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
    // OpenAI has the last two only for a plain text.
    let names: &[&str] = if chat { &["functions", "echo", "suffix"] } else { &["functions"] };
    let best = given("best_of")
        .filter(|_| !chat)
        .filter(|v| v.as_u64() > given("n").map_or(Some(1), Json::as_u64));
    let found = names.iter().copied().find(|n| given(n).is_some_and(|v| !empty(v)));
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
