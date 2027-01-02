//! Several texts at once: sequences of different lengths that come and go between one step and the
//! next, each with a cache of its own.
//!
//! A step takes one token of every sequence that is writing and fills the rest of [`BATCH`] with
//! the prompts that are waiting to be read, or less of them if that would stop the others for long. Those that
//! write have their caches in a [`KvPool`], where a step of all takes as many operations as a step
//! of one. The caches stay after a text ends: a prompt that starts like something already read
//! continues from there. What another text takes the place of can wait in the memory of the host: see
//! [`Batch::park`]. And in files, for another day: see [`Batch::disk`].
//!
//! Texts with other strengths for the LoRA adapters of the model go through it in the same pass, where each row has its
//! own, or in one for each if the model has experts.

mod disk;
mod draft;
mod paint;
mod pace;

pub use disk::{directory, fingerprint};
pub use draft::{can_draft, goes_back};

use crate::diffusion::{self, Canvas, LENGTH, Options};
use forja::io::Adapter;
use forja::nn::KvPool;
use forja::{DType, Device, Error, Result};
use inferllm_base::Tokenizer;
use inferllm_grammar::{Grammar, GrammarState};
use inferllm_model::model::{BATCH, Next, Part, Piece};
use inferllm_model::{Model, Session};
use inferllm_sampling::{Sampler, TokenLogprob, compute_logprob};
use disk::Disk;
use draft::{Drafter, Guess};
use pace::Pace;
use paint::Painting;
use std::collections::VecDeque;
use std::hash::{BuildHasher, RandomState};
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Fewer common tokens than this are read again instead of copying a cache.
const WORTH: usize = 16;
/// A text that has no memory to read this many tokens at once fails.
const FEW: usize = 16;
/// Positions that a text gets in the pool from the start, if its limit is not lower.
const RESERVED: usize = 512;
/// Seconds that the texts that write can wait for a step that reads prompts too, or twice what theirs takes if it is more.
const WAIT: f64 = 0.25;
/// Tokens of prompts whose log-probabilities a step gives, at most: each one takes a row as long as the vocabulary.
const SCORED: usize = 128;

/// A text to continue.
pub struct Request {
    pub prompt: Vec<u32>,
    /// Tokens to generate at most. The context of the batch also ends the text.
    pub max: usize,
    pub sampler: Sampler,
    /// Goes on after the tokens that end a text.
    pub ignore_end: bool,
    /// Optional byte-level grammar constraining generated tokens.
    pub grammar: Option<Grammar>,
    /// The strength of each adapter of the model for this text. By default, those it was loaded with.
    pub strengths: Option<Vec<f32>>,
    /// Up to where another prompt will most likely be the same: see [`mark`]. A model that cannot go back to any
    /// position keeps its state there.
    pub mark: Option<usize>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    /// The prompt starts to be read; its first `cached` tokens already were.
    Start { cached: usize },
    /// Log-probabilities of the next tokens of the prompt, if [`Sampler::prompt_logprobs`] asks for them. The first
    /// token has none.
    Prompt(Vec<TokenLogprob>),
    /// Log-probabilities for the immediately following [`Event::Token`].
    Logprob(TokenLogprob),
    Token(u32),
    /// Nothing more comes after these three.
    End,
    /// [`Request::max`] tokens, or no more room.
    Length,
    Failed(String),
}

/// How far a text that has a slot is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Working {
    pub id: u64,
    /// Tokens of the prompt.
    pub prompt: usize,
    pub generated: usize,
    /// Tokens that it can still have.
    pub left: usize,
}

/// What a step ran through the model.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Pass {
    /// Tokens of prompts.
    pub read: usize,
    /// Texts that went on writing: those that had a token of their own already.
    pub writing: usize,
    /// Texts with a slot. Without any, nothing ran.
    pub busy: usize,
    /// Tokens of the longest of them.
    pub longest: usize,
    /// Tokens that were guessed, and how many were right.
    pub drafted: usize,
    pub accepted: usize,
}

/// What a [`Request`] can have beside the usual.
#[derive(Clone, Copy, Debug, Default)]
pub struct Extra {
    /// It does not read again its parts of at least this many tokens, and never of less than 16, that another text had
    /// further on, after something that this one leaves out or changes: llama.cpp's `n_cache_reuse`, which stops where
    /// something changes. The parts know what was there before and not what is there now, so the model can write other
    /// things than without this. Only this text and those that ask for the same go on from them. 0 is not to do it, and
    /// so is any for a model whose state cannot move.
    pub reuse: usize,
    /// Another position like [`Request::mark`], before it: where the texts that only start the same will be other.
    /// Not if it is less than 16.
    pub start: Option<usize>,
}

struct Job {
    id: u64,
    /// The prompt and what has been generated.
    tokens: Vec<u32>,
    /// Number of prompt tokens at the start of `tokens`.
    prompt_len: usize,
    /// How long `tokens` can get.
    limit: usize,
    sampler: Sampler,
    ignore_end: bool,
    /// [`Extra::start`] and [`Request::mark`], in order.
    marks: Vec<usize>,
    grammar: Option<GrammarState>,
    /// See [`Extra::reuse`]. 0 is not.
    reuse: usize,
    /// Parts already read, and the positions where they go when what is before them has been.
    later: VecDeque<(usize, Session)>,
    started: bool,
    /// How many tokens of the prompt have log-probabilities already, or need none.
    scored: usize,
    /// How many tokens it had when it was read again with nothing else on the device.
    alone: usize,
    strengths: Vec<f32>,
    /// The model with those strengths, if they are not the ones of the batch.
    model: Option<Arc<Model>>,
}

impl Job {
    /// The first mark from `at` on.
    fn mark(&self, at: usize) -> Option<usize> {
        self.marks.iter().copied().find(|&m| m >= at)
    }
}

/// Where the keys and values of a slot are.
enum Cache {
    /// While it reads.
    Own(Session),
    /// Its number in the pool, since it writes.
    Pooled(usize),
}

struct Slot {
    cache: Cache,
    /// The tokens behind the positions of `cache`. With a job, the first ones of its own.
    seen: Vec<u32>,
    /// From this position on, `cache` has read other things too: see [`Extra::reuse`].
    exact: usize,
    /// Of the adapters that `cache` was made with: it is of no use with others.
    strengths: Vec<f32>,
    job: Option<Job>,
    /// When it last had a job.
    used: u64,
}

/// How many tokens of prompts a step can have beside texts that write, for it to take `wait` seconds: `now`, and the last
/// one took `time` with `read` of them.
fn chunk(now: usize, read: usize, time: f64, wait: f64) -> usize {
    let fits = (read as f64 * wait / time) as usize;
    // Few tokens do not say how long many take.
    (if time > wait { fits } else { now.max(fits) }).clamp(FEW, BATCH)
}

/// How many parts can wait for something new before them: each one costs a step and a copy of the cache.
const GAPS: usize = 16;

/// The parts of `seen` that `text` has too, in the same order in both: the start that they share, and after it others of
/// at least `least` tokens, the first ones that there are. Where `text` only leaves things out, those of llama.cpp. In a
/// time that grows with both and not with their product, because clients write them.
fn pieces(seen: &[u32], text: &[u32], least: usize) -> Vec<Piece> {
    let start = common(seen, text);
    let mut all = Vec::from_iter((start > 0).then_some(Piece { from: 0, to: 0, len: start }));
    if seen.len().min(text.len()) < start + least {
        return all;
    }
    // Nobody can look for texts that give the same number without being the same.
    let base = RandomState::new().hash_one(0) % PRIME;
    let mut places: Vec<(u64, usize)> = numbers(&seen[start..], least, base).into_iter().zip(start..).collect();
    places.sort_unstable();
    let (mut from, mut to, mut gaps) = (start, start, 0);
    let wanted = numbers(&text[start..], least, base);
    while let Some(&number) = wanted.get(to - start) {
        let next = places.get(places.partition_point(|&p| p < (number, from)));
        let Some(&(_, at)) = next.filter(|p| p.0 == number && seen[p.1..][..least] == text[to..][..least]) else {
            to += 1;
            continue;
        };
        if all.last().map_or(0, |p| p.to + p.len) < to {
            gaps += 1;
            if gaps > GAPS {
                break;
            }
        }
        let len = common(&seen[at..], &text[to..]);
        all.push(Piece { from: at, to, len });
        (from, to) = (at + len, to + len);
    }
    all
}

const PRIME: u64 = (1 << 61) - 1;

/// A number for each `n` tokens in a row (Rabin and Karp).
fn numbers(tokens: &[u32], n: usize, base: u64) -> Vec<u64> {
    let times = |a: u64, b: u64| (u128::from(a) * u128::from(b) % u128::from(PRIME)) as u64;
    let first = (1..n).fold(1, |x, _| times(x, base));
    let mut number = 0;
    let mut all = Vec::with_capacity(tokens.len());
    for (i, &token) in tokens.iter().enumerate() {
        if i >= n {
            number = (number + PRIME - times(first, u64::from(tokens[i - n]) + 1)) % PRIME;
        }
        number = (times(number, base) + u64::from(token) + 1) % PRIME;
        if i + 1 >= n {
            all.push(number);
        }
    }
    all
}

impl Slot {
    /// Tokens that have not been through the model.
    fn left(&self) -> usize {
        self.job.as_ref().map_or(0, |j| j.tokens.len() - self.seen.len())
    }

    /// Whether it goes on writing: only the token that it drew last is left.
    fn writes(&self) -> bool {
        self.left() == 1 && !self.seen.is_empty()
    }

    /// Whether its cache can go back to `len` positions, of those it has.
    fn reaches(&self, len: usize) -> bool {
        match &self.cache {
            Cache::Own(session) => session.reachable(len) == len,
            Cache::Pooled(_) => true,
        }
    }

    /// Notes that `take` tokens of the job have been through the model.
    fn advance(&mut self, take: usize) {
        if let Some(job) = &self.job {
            self.seen.extend_from_slice(&job.tokens[self.seen.len()..][..take]);
        }
    }
}

/// What a slot had when another text took it, on the host.
struct Parked {
    session: Session,
    seen: Vec<u32>,
    exact: usize,
    strengths: Vec<f32>,
    used: u64,
    bytes: usize,
}

/// How many tokens two texts have in common from the start.
pub(crate) fn common(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(a, b)| a == b).count()
}

/// The [`Request::mark`] of a conversation, from its tokens and those that it has without the beginning of an answer.
/// What follows can change in the next turn: many templates take the thinking out of the answers of before.
pub fn mark(prompt: &[u32], without: &[u32]) -> Option<usize> {
    Some(common(prompt, without).min(prompt.len().saturating_sub(1))).filter(|&n| n > 0)
}

/// See the [module](self).
pub struct Batch<'a> {
    model: &'a Model,
    tokenizer: &'a Tokenizer,
    /// Decoded bytes for each token id, built lazily on the first grammar-constrained request.
    vocab: Option<Vec<Vec<u8>>>,
    pool: KvPool,
    /// A cache without anything.
    empty: Session,
    slots: Vec<Slot>,
    /// How many slots may work: fewer than there are after running out of memory.
    allowed: usize,
    /// Rows of a step at most: fewer than [`BATCH`] after running out of memory.
    rows: usize,
    /// Tokens of prompts in a step where other texts write, at most: see [`chunk`].
    reading: usize,
    waiting: VecDeque<Job>,
    /// The texts of a model that writes by diffusion. The first ones have the slots, and the others wait.
    paintings: Vec<Painting>,
    diffusion: Options,
    parked: Vec<Parked>,
    /// Bytes that `parked` may take.
    shelf: usize,
    disk: Option<Disk>,
    /// See [`Batch::draft`].
    drafter: Option<Drafter<'a>>,
    /// The model with the adapters of [`Batch::load_adapter`], if there was any.
    adapted: Option<Model>,
    /// See [`Batch::repeat`]. 0 is not.
    repeat: usize,
    pace: Pace,
    cache: Option<DType>,
    context: usize,
    clock: u64,
    last: Pass,
}

impl<'a> Batch<'a> {
    /// Up to `slots` texts at once, of up to `context` tokens each, with keys and values stored as
    /// `cache`. The memory of a cache is taken as its text grows.
    pub fn new(
        model: &'a Model,
        tokenizer: &'a Tokenizer,
        slots: usize,
        context: usize,
        cache: Option<DType>,
    ) -> Batch<'a> {
        assert!(slots > 0, "a batch without slots");
        let empty = model.session(cache);
        let slot = |_| Slot { cache: Cache::Own(empty.clone()), seen: Vec::new(), exact: usize::MAX, strengths: Vec::new(), job: None, used: 0 };
        Batch {
            model,
            tokenizer,
            vocab: None,
            pool: KvPool::new(),
            slots: (0..slots).map(slot).collect(),
            empty,
            allowed: slots,
            adapted: None,
            rows: BATCH,
            reading: BATCH,
            waiting: VecDeque::new(),
            paintings: Vec::new(),
            diffusion: Options::default(),
            parked: Vec::new(),
            shelf: 0,
            disk: None,
            drafter: None,
            repeat: 0,
            pace: Pace::default(),
            cache,
            context: context.min(model.config.context),
            clock: 0,
            last: Pass::default(),
        }
    }

    /// How a model that writes by [diffusion](crate::diffusion) does it. An error if the options say nothing that can be.
    pub fn diffusion(mut self, options: Options) -> Result<Batch<'a>> {
        options.check()?;
        self.diffusion = options;
        Ok(self)
    }

    /// The model that it runs.
    pub fn model(&self) -> &'a Model {
        self.model
    }

    /// Lets what was read for the texts that lose their slot wait in up to `bytes` of the memory of the host, to go on
    /// from there if they come back. The ones used longest ago leave first. Without it nothing waits.
    pub fn park(mut self, bytes: usize) -> Batch<'a> {
        self.shelf = bytes;
        self
    }

    /// Finds the texts of before in the files of `dir`, and writes there those that [`Batch::save`] is called for or that
    /// have no room on the host, up to `most` bytes of all the models. `model` says which files are its own: see
    /// [`fingerprint`].
    pub fn disk(mut self, dir: &Path, most: u64, model: u64) -> Result<Batch<'a>> {
        if self.model.answers().is_some() || self.model.config.diffusion.is_some() {
            // What it read of a text is of no use for another that starts the same.
            return Ok(self);
        }
        // Run once, the model says what its sessions have.
        let mut like = self.empty.clone();
        forja::attempt(|| forja::no_grad(|| self.model.forward(&[0; disk::PROBE], &mut like)))?;
        let host = Device::cpu();
        let mut disk = Disk::open(dir, most, model, like.to_devices(|_| &host))?;
        disk.adapters = self.model.adapters().count();
        self.disk = Some(disk);
        Ok(self)
    }

    /// The model with all the adapters that there are now.
    fn whole(&self) -> &Model {
        self.adapted.as_ref().unwrap_or(self.model)
    }

    /// Adds an adapter to the model, beside its weights, and returns its place in [`Request::strengths`]. It does nothing
    /// for the texts that do not give it a strength. [`Naming::open`](inferllm_model::Naming::open) reads it.
    ///
    /// An error, with everything as before, if it does not fit the model or if it changes what
    /// [`Model::with_strengths`] cannot.
    pub fn load_adapter(&mut self, adapter: &Adapter) -> Result<usize> {
        let model = forja::attempt(|| self.whole().with_adapter(adapter))??;
        self.adapted = Some(model);
        Ok(self.whole().adapters().count() - 1)
    }

    /// Frees an adapter of [`Batch::load_adapter`] when the texts that have it end. Nobody gets its place later.
    pub fn unload_adapter(&mut self, place: usize) -> Result<()> {
        if place < self.model.adapters().count() || !self.whole().adapters().nth(place).is_some_and(|a| a.1) {
            return Err(Error::Format(format!("there is no adapter {place} loaded after the model")));
        }
        self.adapted = Some(self.whole().without_adapter(place)?);
        Ok(())
    }

    /// Starts to write the next thing that has been read and is not in a file, if there is a directory for it. False if
    /// nothing is left: otherwise call it again after a while. For when nobody waits, because it copies the text from
    /// the device.
    pub fn save(&mut self) -> bool {
        let Some(disk) = &mut self.disk else { return false };
        if !disk.free() {
            return disk.is_writing();
        }
        let host = Device::cpu();
        // Others would take a file for what its text gives.
        for slot in self.slots.iter().filter(|s| s.job.is_none() && s.seen.len() <= s.exact) {
            let bytes = match &slot.cache {
                Cache::Own(session) => session.bytes(),
                Cache::Pooled(id) => self.pool.bytes(*id),
            };
            if disk.has(&slot.seen, &slot.strengths, bytes) {
                continue;
            }
            let copy = forja::attempt(|| match &slot.cache {
                Cache::Own(session) => session.to_devices(|_| &host),
                Cache::Pooled(id) => Session::of(self.pool.get_on(*id, slot.seen.len(), &host)),
            });
            if let Ok(session) = copy {
                disk.write(&session, &slot.seen, &slot.strengths);
                return true;
            }
        }
        let next = self.parked.iter().find(|p| p.seen.len() <= p.exact && !disk.has(&p.seen, &p.strengths, p.bytes));
        next.inspect(|p| disk.write(&p.session, &p.seen, &p.strengths)).is_some()
    }

    /// Has `model`, a small one that [`can_draft`], guess up to `most` tokens of each text at every step, for the
    /// large one to read together. It stops before a token whose probability is under `least`.
    ///
    /// How many of them, or none, is what has given the most tokens per second so far.
    pub fn draft(mut self, model: &'a Model, most: usize, least: f32) -> Batch<'a> {
        assert!(self.repeat == 0 && !self.linear() && model.session(None).can_rewind(), "a state that does not go back");
        self.drafter = Some(Drafter::new(model, self.slots.len(), self.cache, least));
        self.pace.most = most;
        self
    }

    /// Guesses that after the last `n` tokens of a text comes what came after them the last time that they were in it, up
    /// to `most` tokens: for texts that copy their prompt or themselves. In place of a small model, and as many as there.
    ///
    /// The model has to be one that [`goes_back`].
    pub fn repeat(mut self, n: usize, most: usize) -> Batch<'a> {
        assert!(n > 0 && self.drafter.is_none() && !self.linear(), "a state that does not go back, or two that guess");
        (self.repeat, self.pace.most) = (n, most);
        self
    }

    /// Guesses as many tokens as it can at every step, whether it is faster or not. For tests, which cannot depend on
    /// the clock.
    pub fn guess_always(mut self) -> Batch<'a> {
        self.pace.always = true;
        self
    }

    /// Tokens that a text can have, with its prompt.
    pub fn context(&self) -> usize {
        self.context
    }

    /// What each slot is doing.
    pub fn working(&self) -> Vec<Option<Working>> {
        let one = |j: &Job| Working {
            id: j.id,
            prompt: j.prompt_len,
            generated: j.tokens.len() - j.prompt_len,
            left: j.limit - j.tokens.len(),
        };
        let painting = |i: usize| self.paintings.get(i).map(Painting::working);
        self.slots.iter().enumerate().map(|(i, s)| s.job.as_ref().map(one).or_else(|| painting(i))).collect()
    }

    /// How many texts wait for a slot.
    pub fn waiting(&self) -> usize {
        self.waiting.len() + self.paintings.len().saturating_sub(self.slots.len())
    }

    /// What the last step ran, nothing if it failed.
    pub fn last(&self) -> Pass {
        self.last
    }

    /// Whether there is nothing to do.
    pub fn is_idle(&self) -> bool {
        self.waiting.is_empty() && self.paintings.is_empty() && self.slots.iter().all(|s| s.job.is_none())
    }

    /// Puts a text in the queue and returns its number, which comes with its events.
    pub fn submit(&mut self, r: Request) -> Result<u64> {
        self.submit_with(r, Extra::default())
    }

    /// [`Batch::submit`] with what most texts do not need.
    pub fn submit_with(&mut self, r: Request, extra: Extra) -> Result<u64> {
        self.model.writes()?;
        let scored = r.sampler.prompt_logprobs && r.sampler.top_logprobs.is_some();
        if scored {
            self.model.continues()?;
        }
        if r.prompt.is_empty() || r.max == 0 {
            return Err(Error::Format("nothing to read or to generate".into()));
        }
        let prompt = self.model.prompt(r.prompt)?;
        if prompt.len() >= self.context {
            let (len, context) = (prompt.len(), self.context);
            return Err(Error::Format(format!("the prompt has {len} tokens and the context {context}")));
        }
        if let Some(id) = prompt.iter().find(|&&id| id as usize >= self.model.vocabulary()) {
            return Err(Error::Format(format!("the model has no token {id}")));
        }
        let loaded: Vec<f32> = self.model.adapters().map(|(strength, _)| strength).collect();
        let mut strengths = r.strengths.unwrap_or_else(|| loaded.clone());
        // Without those that came later and it does not use: they say nothing of what it reads.
        while strengths.len() > loaded.len() && strengths.last() == Some(&0.0) {
            strengths.pop();
        }
        let jobs = self.waiting.iter().chain(self.slots.iter().filter_map(|s| s.job.as_ref()));
        let model = match { jobs }.find(|j| j.strengths == strengths) {
            Some(job) => job.model.clone(),
            None if strengths == loaded => None,
            None => Some(Arc::new(self.whole().with_strengths(&self.padded(&strengths))?)),
        };
        if let Some(how) = self.model.config.diffusion {
            diffusion::check(how, &r.sampler, r.grammar.is_some(), &prompt)?;
            // All of an answer is there from the start: without a limit it is not as long as the context.
            let max = if r.max == usize::MAX { LENGTH } else { r.max.min(self.context - prompt.len()) };
            let canvas = Canvas::new(self.model, &r.sampler, &prompt, max, &self.diffusion)?;
            self.clock += 1;
            self.paintings.push(Painting { id: self.clock, canvas, ignore_end: r.ignore_end, model, started: false });
            return Ok(self.clock);
        }
        let start = extra.start.filter(|&at| at >= WORTH);
        let mut marks: Vec<usize> = start.into_iter().chain(r.mark).collect();
        marks.sort_unstable();
        self.clock += 1;
        let prompt_len = prompt.len();
        self.waiting.push_back(Job {
            id: self.clock,
            limit: self.context.min(prompt_len.saturating_add(r.max)),
            prompt_len,
            tokens: prompt,
            scored: if scored { 1 } else { prompt_len },
            sampler: r.sampler,
            ignore_end: r.ignore_end,
            marks,
            grammar: r.grammar.map(|g| g.state()),
            reuse: if extra.reuse > 0 && self.model.can_pick() { extra.reuse.max(WORTH) } else { 0 },
            later: VecDeque::new(),
            started: false,
            alone: 0,
            strengths,
            model,
        });
        Ok(self.clock)
    }

    /// With a strength for every adapter that there is. Those that came with the model have to be there.
    fn padded(&self, strengths: &[f32]) -> Vec<f32> {
        let mut all = strengths.to_vec();
        if all.len() >= self.model.adapters().count() {
            all.resize(all.len().max(self.whole().adapters().count()), 0.0);
        }
        all
    }

    /// Stops a text. What was read stays in the cache.
    pub fn cancel(&mut self, id: u64) {
        self.waiting.retain(|j| j.id != id);
        self.paintings.retain(|p| p.id != id);
        for slot in &mut self.slots {
            slot.job.take_if(|j| j.id == id);
        }
    }

    /// Whether the model has linear attention or Mamba layers, whose state has no positions: it
    /// does not fit in a pool, so each sequence goes on with its own.
    fn linear(&self) -> bool {
        !self.empty.can_rewind()
    }

    /// Gives slots to the texts that wait, in order.
    fn admit(&mut self, events: &mut Vec<(u64, Event)>) {
        if let Some((session, seen, strengths)) = self.disk.as_mut().and_then(Disk::arrived) {
            self.clock += 1;
            let bytes = session.bytes();
            self.parked.push(Parked { session, seen, exact: usize::MAX, strengths, used: self.clock, bytes });
        }
        let mut next = 0;
        while next < self.waiting.len() {
            let working = self.slots.iter().filter(|s| s.job.is_some()).count();
            if working >= self.allowed {
                return;
            }
            let Job { tokens, strengths, scored, prompt_len, reuse, .. } = &self.waiting[next];
            // The last token always goes through the model: its logits are needed. And so are those before each token
            // without its log-probability.
            let usable = &tokens[..if scored < prompt_len { *scored } else { tokens.len() } - 1];
            let linear = self.linear();
            // What can be of use of a text, and what of all of it was read as here.
            let shared = |seen: &[u32], exact: usize| match common(seen, usable) {
                n if *reuse == 0 => n.min(exact),
                n => n,
            };
            let have = |s: &Slot| match (&s.cache, shared(&s.seen, s.exact)) {
                _ if s.strengths != *strengths => 0,
                // Linear attention goes back only to some positions.
                (Cache::Own(session), n) => session.reachable(n),
                (Cache::Pooled(_), n) => n,
            };
            let (source, kept) = (self.slots.iter().map(have).enumerate())
                .max_by_key(|&(i, n)| (n, self.slots[i].job.is_none(), std::cmp::Reverse(i)))
                .expect("there are slots");
            let have = |p: &Parked| match shared(&p.seen, p.exact) {
                n if p.strengths == *strengths => p.session.reachable(n),
                _ => 0,
            };
            let parked = self.parked.iter().map(have).enumerate().max_by_key(|&(_, n)| n);
            let parked = parked.filter(|&(_, n)| n > kept && n >= WORTH);
            let kept = parked.map_or(kept, |(_, n)| n);
            // Parts that are not at the start, if they save enough. The slots go before what is parked.
            let mut picked: Option<(Option<usize>, Option<usize>, Vec<Piece>)> = None;
            if *reuse > 0 {
                let slots = self.slots.iter().enumerate().map(|(i, s)| (Some(i), None, &s.seen, &s.strengths));
                let parked = self.parked.iter().enumerate().map(|(i, p)| (None, Some(i), &p.seen, &p.strengths));
                let total = |all: &[Piece]| all.iter().map(|p| p.len).sum::<usize>();
                for (slot, parked, seen, _) in slots.chain(parked).filter(|x| x.3 == strengths) {
                    let all = pieces(seen, usable, *reuse);
                    if total(&all) >= picked.as_ref().map_or(kept + reuse, |p| total(&p.2) + 1) {
                        picked = Some((slot, parked, all));
                    }
                }
            }
            let (source, parked, kept, picked) = match picked {
                Some((slot, parked, all)) => {
                    (slot.unwrap_or(source), parked.map(|i| (i, 0)), all.iter().map(|p| p.len).sum(), Some(all))
                }
                None => (source, parked, kept, None),
            };
            // Another text is reading the same beginning: wait for it instead of reading it twice.
            let reading = self.slots.iter().filter(|s| s.left() > 1);
            let alike = reading.filter_map(|s| s.job.as_ref()).filter(|j| j.strengths == *strengths);
            let exact = |j: &Job| self.slots.iter().find(|s| s.job.as_ref().is_some_and(|k| k.id == j.id)).map_or(0, |s| s.exact);
            let soon = alike.map(|j| match shared(&j.tokens, exact(j)) {
                n if linear => j.marks.iter().copied().rfind(|&m| m <= n).unwrap_or(0),
                n => n,
            });
            if soon.max().is_some_and(|n| n >= kept + WORTH) {
                next += 1;
                continue;
            }
            if self.disk.as_mut().is_some_and(|d| d.wait(usable, strengths, kept)) {
                next += 1;
                continue;
            }
            let from = &self.slots[source];
            // Going on in the same slot forgets the rest of what it holds: not for a short beginning.
            let goes_on = parked.is_none() && from.job.is_none() && 2 * kept >= from.seen.len();
            let target = if goes_on {
                source
            } else {
                let idle = (0..self.slots.len()).filter(|&i| self.slots[i].job.is_none());
                idle.min_by_key(|&i| self.slots[i].used).expect("fewer work than there are")
            };
            let mut job = self.waiting.remove(next).expect("in the queue");
            let parked = parked.map(|(i, _)| {
                self.clock += 1;
                self.parked[i].used = self.clock;
                (self.parked[i].session.clone(), self.parked[i].exact)
            });
            if !goes_on {
                self.leave(target);
            }
            let (kept, later) = self.begin(source, target, kept, parked, picked);
            job.later = later;
            let slot = &mut self.slots[target];
            slot.seen.extend_from_slice(&job.tokens[..kept]);
            slot.strengths.clone_from(&job.strengths);
            if !job.started {
                job.started = true;
                let cached = kept + job.later.iter().map(|(_, part)| part.pos()).sum::<usize>();
                events.push((job.id, Event::Start { cached }));
            }
            if let Cache::Own(session) = &mut slot.cache {
                // Without it the room for a long prompt doubles as it is read. Then it writes in the pool, if it can.
                let more = if linear { RESERVED.min(job.limit - job.tokens.len()) } else { 0 };
                session.reserve(job.tokens.len() + more);
            }
            slot.job = Some(job);
        }
        // What came from the disk may take more than there is for it.
        if self.waiting.is_empty() {
            self.shed(self.shelf);
        }
    }

    /// Leaves up to `most` bytes on the host, without those used longest ago. They go to the disk, if they are not there
    /// and it is free.
    fn shed(&mut self, most: usize) {
        while self.parked.iter().map(|p| p.bytes).sum::<usize>() > most {
            let oldest = (0..self.parked.len()).min_by_key(|&i| self.parked[i].used).expect("they take memory");
            let p = self.parked.swap_remove(oldest);
            if let Some(disk) = &mut self.disk
                && p.seen.len() <= p.exact
                && !disk.has(&p.seen, &p.strengths, p.bytes)
                && disk.free()
            {
                disk.write(&p.session, &p.seen, &p.strengths);
            }
        }
    }

    /// Parks what slot `at` has, if it fits and there is nothing else with all of it.
    fn leave(&mut self, at: usize) {
        let slot = &self.slots[at];
        let len = slot.seen.len();
        if self.shelf == 0 || len < WORTH {
            return;
        }
        // As much of `b` was read as its text says as of `a`.
        let covers = |b: usize, a: usize| b >= a.min(len);
        let whole = |s: &Slot| {
            s.strengths == slot.strengths && s.seen.starts_with(&slot.seen) && s.reaches(len) && covers(s.exact, slot.exact)
        };
        if self.slots.iter().enumerate().any(|(i, s)| i != at && whole(s)) {
            return;
        }
        let alike = |p: &Parked| p.strengths == slot.strengths;
        let whole = |p: &&mut Parked| {
            alike(p) && p.seen.starts_with(&slot.seen) && p.session.reachable(len) == len && covers(p.exact, slot.exact)
        };
        if let Some(same) = self.parked.iter_mut().find(whole) {
            same.used = same.used.max(slot.used);
            return;
        }
        let bytes = match &slot.cache {
            Cache::Own(session) => session.bytes(),
            Cache::Pooled(id) => self.pool.bytes(*id),
        };
        if bytes > self.shelf {
            return;
        }
        // Of no use beside this one.
        let within = |p: &Parked| slot.seen.starts_with(&p.seen) && slot.exact >= p.exact.min(p.seen.len());
        self.parked.retain(|p| !(alike(p) && within(p) && slot.reaches(p.seen.len())));
        self.shed(self.shelf - bytes);
        let slot = &self.slots[at];
        let host = Device::cpu();
        let copy = forja::attempt(|| match &slot.cache {
            Cache::Own(session) => session.to_devices(|_| &host),
            Cache::Pooled(id) => Session::of(self.pool.get_on(*id, len, &host)),
        });
        if let Ok(session) = copy {
            let (seen, strengths) = (slot.seen.clone(), slot.strengths.clone());
            self.parked.push(Parked { session, seen, exact: slot.exact, strengths, used: slot.used, bytes });
        }
    }

    /// Leaves in slot `target` a cache with the first `kept` positions of `source`, or of `parked` if there is one, and
    /// no tokens noted, or only the parts of it that `picked` says. `parked` has its [`Parked::exact`]. Returns how many
    /// there are, none if they are too few to copy or do not fit in memory, and the parts for [`Job::later`].
    fn begin(
        &mut self,
        source: usize,
        target: usize,
        kept: usize,
        parked: Option<(Session, usize)>,
        picked: Option<Vec<Piece>>,
    ) -> (usize, VecDeque<(usize, Session)>) {
        let mut exact = parked.as_ref().map_or(self.slots[source].exact, |p| p.1);
        if let Some(all) = &picked {
            // What is new after a start that is exact is so too.
            let start = all.first().filter(|p| p.to == 0 && p.from == 0).map_or(0, |p| p.len);
            if exact >= start {
                exact = all.get(usize::from(start > 0)).map_or(start, |p| p.to);
            }
        }
        let kept = if parked.is_some() || source == target || kept >= WORTH { kept } else { 0 };
        let mut later = VecDeque::new();
        let copy = || match (&self.slots[source].cache, parked) {
            _ if kept == 0 => self.empty.clone(),
            (cache, parked) if let Some(all) = &picked => {
                let end = all.last().map_or(0, |p| p.from + p.len);
                let whole = match (cache, parked) {
                    (_, Some((session, _))) => self.model.take_in(&session),
                    (Cache::Own(session), None) => session.clone(),
                    (Cache::Pooled(id), None) => Session::of(self.pool.get(*id, end)),
                };
                // Those with nothing new between them go together.
                for run in all.chunk_by(|a, b| a.to + a.len == b.to) {
                    later.push_back((run[0].to, self.model.pick(&whole, run)));
                }
                match later.pop_front_if(|(to, _)| *to == 0) {
                    Some((_, start)) => start,
                    None => self.empty.clone(),
                }
            }
            (_, Some((mut session, _))) => {
                session.truncate(kept);
                self.model.take_in(&session)
            }
            (Cache::Own(session), None) => {
                let mut session = session.clone();
                session.truncate(kept);
                session
            }
            (Cache::Pooled(id), None) => Session::of(self.pool.get(*id, kept)),
        };
        let copy = forja::attempt(copy);
        if copy.is_err() {
            later.clear();
        }
        let kept = match &copy {
            Ok(session) if picked.is_some() => session.pos(),
            Ok(_) => kept,
            Err(_) => 0,
        };
        let new = Cache::Own(copy.unwrap_or_else(|_| self.empty.clone()));
        let slot = &mut self.slots[target];
        slot.seen.clear();
        // What is after it is read as it is.
        slot.exact = if kept <= exact && later.is_empty() { usize::MAX } else { exact };
        if let Cache::Pooled(id) = std::mem::replace(&mut slot.cache, new) {
            self.pool.remove(id);
        }
        (kept, later)
    }

    /// Puts the parts of [`Job::later`] that go after what has been read by now.
    fn join(&mut self) {
        for slot in &mut self.slots {
            let (Cache::Own(session), Some(job)) = (&mut slot.cache, &mut slot.job) else { continue };
            let Some((_, part)) = job.later.front().filter(|(to, _)| *to == slot.seen.len()) else { continue };
            let len = part.pos();
            session.join(part);
            session.reserve(job.tokens.len());
            job.later.pop_front();
            slot.advance(len);
        }
    }

    /// Runs the model once and returns what came out, by the number of each text. Call it inside
    /// [`forja::no_grad`].
    pub fn step(&mut self) -> Vec<(u64, Event)> {
        if !self.paintings.is_empty() {
            return self.paint();
        }
        let mut events = Vec::new();
        self.last = Pass::default();
        self.admit(&mut events);
        if let Err(e) = forja::attempt(|| self.join()) {
            self.recover(e, &vec![0; self.slots.len()], &mut events);
            return events;
        }

        // Those with one token go first, then the prompts, the oldest first.
        let mut order: Vec<usize> = (0..self.slots.len()).filter(|&i| self.slots[i].left() > 0).collect();
        if order.is_empty() {
            if self.disk.as_ref().is_some_and(Disk::is_reading) {
                // All wait for a file.
                std::thread::sleep(Duration::from_millis(1));
            }
            return events;
        }
        order.sort_by_key(|&i| {
            let slot = &self.slots[i];
            (slot.left() > 1, slot.job.as_ref().map(|j| j.id))
        });
        let mut room = self.rows.max(self.slots.len());
        let mut scores = SCORED;
        let mut takes = vec![0; self.slots.len()];
        // How many tokens each text that writes can have guessed. The one that comes after all of them is not a guess.
        let guesser = self.drafter.as_ref().is_some_and(|d| !d.paused);
        let mut again = vec![Vec::new(); self.slots.len()];
        let mut rooms = Vec::new();
        for (slot, again) in self.slots.iter().zip(&mut again).filter(|x| x.0.writes()) {
            let Some(job) = &slot.job else { continue };
            let room = (job.limit - job.tokens.len() - 1).min(self.pace.most);
            if self.repeat > 0 {
                *again = draft::repeated(&job.tokens, self.repeat, room);
            }
            rooms.push(if guesser { room } else { again.len() });
        }
        let most = self.pace.next(&rooms);
        let follows = guesser && self.pace.follows();
        let mut guesses = Vec::new();
        let mut reading = if rooms.is_empty() { room } else { self.reading };
        for i in order {
            let slot = &self.slots[i];
            if let Some(job) = slot.job.as_ref().filter(|_| guesser) {
                let writes = slot.writes();
                let most = if writes { most.min(job.limit - job.tokens.len() - 1).min(room.saturating_sub(1)) } else { 0 };
                if most > 0 || !writes && follows {
                    guesses.push((i, most));
                    room -= most;
                }
            }
            again[i].truncate(most.min(room.saturating_sub(1)));
            room -= again[i].len();
            takes[i] = slot.left().min(room);
            if !slot.writes() {
                takes[i] = takes[i].min(reading);
            }
            if let (Cache::Own(session), Some(job)) = (&slot.cache, &slot.job) {
                let stop = session.stop(job.mark(slot.seen.len() + 1), job.tokens.len());
                takes[i] = takes[i].min(job.later.front().map_or(stop, |part| stop.min(part.0)) - slot.seen.len());
            }
            if slot.job.as_ref().is_some_and(|j| j.scored < j.prompt_len) {
                takes[i] = takes[i].min(scores);
                scores -= takes[i];
            }
            if !slot.writes() {
                reading -= takes[i];
            }
            room -= takes[i];
        }
        let mut pass = Pass::default();
        for (slot, &take) in self.slots.iter().zip(&takes) {
            let Some(job) = &slot.job else { continue };
            pass.read += take.min(job.prompt_len.saturating_sub(slot.seen.len()));
            pass.writing += usize::from(take > 0 && slot.seen.len() >= job.prompt_len);
            pass.busy += 1;
            pass.longest = pass.longest.max(slot.seen.len() + take);
        }
        let start = Instant::now();
        let done = forja::attempt(|| {
            let mut guessed = self.guess(&guesses);
            // For the small model one that it gave up is a wrong one too: it took its time.
            let tried: Vec<usize> = (0..takes.len())
                .map(|i| guessed[i].as_ref().and_then(|_| guesses.iter().find(|g| g.0 == i)).map_or(again[i].len(), |g| g.1))
                .collect();
            let guessed: Vec<Vec<u32>> = guessed.iter_mut().zip(again).map(|(g, again)| g.take().unwrap_or(again)).collect();
            let start = Instant::now();
            let (ready, logits) = self.run(&takes, &guessed);
            (guessed, tried, start.elapsed().as_secs_f64(), ready, logits)
        });
        let (guessed, tried, time, ready, logits) = match done {
            Ok(done) => done,
            Err(e) => {
                self.recover(e, &takes, &mut events);
                return events;
            }
        };

        let needs_vocab = ready
            .iter()
            .any(|&(i, ..)| self.slots[i].job.as_ref().is_some_and(|j| j.grammar.is_some()));
        if needs_vocab && self.vocab.is_none() {
            let n = self.model.vocabulary();
            let vocab = (0..n as u32)
                .map(|id| {
                    if (id as usize) < self.tokenizer.vocab_size() {
                        self.tokenizer.bytes(id, false)
                    } else {
                        Vec::new()
                    }
                })
                .collect();
            self.vocab = Some(vocab);
        }

        // Prompts take their own time.
        let alone = (takes.iter().sum::<usize>() == rooms.len()).then(|| (rooms.len() + guessed.iter().map(Vec::len).sum::<usize>(), time));
        let total = start.elapsed().as_secs_f64();
        if pass.read > 0 {
            self.reading = chunk(self.reading, pass.read, total, WAIT.max(2.0 * self.pace.step(rooms.len())));
        }
        let mut right = vec![0; self.slots.len()];
        let (mut rows, slots) = (logits.chunks_exact(self.model.vocabulary()), self.slots.len());
        for (i, read, count) in ready {
            let slot = &mut self.slots[i];
            if let Some(job) = slot.job.as_mut().filter(|_| read > 0) {
                // A step cut short may have some read again.
                let first = slot.seen.len() - takes[i] + 1;
                let after = rows.by_ref().take(read).zip(first..).filter(|x| x.1 >= job.scored);
                let k = job.sampler.top_logprobs.unwrap_or(0);
                let all: Vec<_> = after.map(|(row, at)| compute_logprob(row, job.tokens[at], k)).collect();
                job.scored += all.len();
                if !all.is_empty() {
                    events.push((job.id, Event::Prompt(all)));
                }
            }
            pass.drafted += count.saturating_sub(1);
            // After the token that was there, and after each guess while they are right.
            for (row, guess) in rows.by_ref().take(count).collect::<Vec<_>>().into_iter().zip(0..) {
                let job = slot.job.as_mut().expect("it has run");
                let mask = job.grammar.as_mut().filter(|st| !st.is_waiting()).map(|st| {
                    let vocab = self.vocab.as_ref().expect("built above");
                    st.allowed_tokens(vocab, |id| !job.ignore_end && self.tokenizer.is_end(id))
                });
                let (id, logprob) = job.sampler.sample_with(row, &job.tokens, job.prompt_len, mask);
                let last = if mask.is_some_and(|mask| !mask[id as usize]) {
                    Some(Event::Failed(job.grammar.as_ref().expect("it gave the mask").stuck().into()))
                } else if self.tokenizer.is_end(id) && !job.ignore_end {
                    Some(Event::End)
                } else {
                    if let Some(st) = &mut job.grammar {
                        let bytes = &self.vocab.as_ref().expect("built above")[id as usize];
                        st.accept(id, bytes);
                    }
                    job.tokens.push(id);
                    if let Some(lp) = logprob {
                        events.push((job.id, Event::Logprob(lp)));
                    }
                    events.push((job.id, Event::Token(id)));
                    if job.grammar.as_ref().is_some_and(GrammarState::is_over) {
                        Some(Event::End)
                    } else {
                        (job.tokens.len() >= job.limit).then_some(Event::Length)
                    }
                };
                if let Some(last) = last {
                    events.push((job.id, last));
                    slot.job = None;
                    self.clock += 1;
                    slot.used = self.clock;
                    // Somebody left: the others may fit again.
                    self.allowed = slots;
                    self.rows = BATCH;
                    self.drafter.iter_mut().for_each(|d| d.paused = false);
                    break;
                }
                if guessed[i].get(guess) != Some(&id) {
                    break;
                }
                slot.seen.push(id);
                right[i] += 1;
            }
            if let (Cache::Pooled(id), 2..) = (&slot.cache, count) {
                self.pool.truncate(*id, slot.seen.len());
            }
        }
        pass.accepted = right.iter().sum();
        let guesses: Vec<(usize, usize)> = tried.into_iter().zip(right).filter(|g| g.0 > 0).collect();
        self.pace.learn(alone, self.drafter.as_mut().and_then(|d| d.each.take()), total, &guesses);
        self.last = pass;
        events
    }

    /// What the draft model says that comes next in each slot, up to as many tokens as `most` says of some of them.
    fn guess(&mut self, most: &[(usize, usize)]) -> Vec<Option<Vec<u32>>> {
        let Some(drafter) = self.drafter.as_mut().filter(|_| !most.is_empty()) else {
            return vec![None; self.slots.len()];
        };
        let texts = most.iter().filter_map(|&(slot, most)| {
            let job = self.slots[slot].job.as_ref()?;
            Some(Guess { slot, tokens: &job.tokens, most, endless: job.ignore_end })
        });
        drafter.guess(&texts.collect::<Vec<_>>(), self.tokenizer, self.model.vocabulary())
    }

    /// Runs the next `takes[i]` tokens of each slot `i`, with a pass for each model there is if they cannot share it, and what is `guessed` that
    /// comes after its last one. Returns the slots that have logits, with how many rows are of what they read and how many
    /// of what comes after it, and those of each of them one after another.
    fn run(&mut self, takes: &[usize], guessed: &[Vec<u32>]) -> (Vec<(usize, usize, usize)>, Vec<f32>) {
        let mut passes: Vec<(Option<Arc<Model>>, Vec<usize>)> = Vec::new();
        for (i, slot) in self.slots.iter().enumerate() {
            let Some(job) = slot.job.as_ref().filter(|_| takes[i] > 0) else { continue };
            match passes.iter_mut().find(|(_, of)| self.slots[of[0]].strengths == slot.strengths) {
                Some((_, of)) => of.push(i),
                None => passes.push((job.model.clone(), vec![i])),
            }
        }
        // Without the adapters that are not there any more, which the models of their texts still have.
        let there = |(i, &strength): (usize, &f32)| strength == 0.0 || i < self.model.adapters().count() || self.whole().adapters().nth(i).is_some_and(|a| a.1);
        let known = |(_, of): &(_, Vec<usize>)| self.slots[of[0]].strengths.iter().enumerate().all(there);
        if passes.len() > 1 && self.whole().mixes() && passes.iter().all(known) {
            return self.pass(None, takes, guessed);
        }
        let (mut ready, mut logits) = (Vec::new(), Vec::new());
        for (model, of) in passes {
            let takes: Vec<usize> = (0..takes.len()).map(|i| if of.contains(&i) { takes[i] } else { 0 }).collect();
            let (some, more) = self.pass(Some(model.as_deref().unwrap_or(self.model)), &takes, guessed);
            ready.extend(some);
            logits.extend(more);
        }
        (ready, logits)
    }

    /// [`Batch::run`] of the slots that go through the same model, or `None` if each has its strengths.
    fn pass(&mut self, model: Option<&Model>, takes: &[usize], guessed: &[Vec<u32>]) -> (Vec<(usize, usize, usize)>, Vec<f32>) {
        let (mut ids, mut tokens, mut ready) = (Vec::new(), Vec::new(), Vec::new());
        // How many are of each slot in this step, and how many of them have logits, in the order that they go.
        let mut rows = Vec::new();
        let linear = self.linear();
        for (i, slot) in self.slots.iter_mut().enumerate() {
            if takes[i] == 0 || linear || slot.left() != 1 || slot.seen.is_empty() {
                continue;
            }
            if let Cache::Own(session) = &slot.cache {
                // Growing moves every text, and a text often ends before its limit.
                self.pool.reserve(slot.job.as_ref().map_or(0, |j| j.limit.min(RESERVED)));
                slot.cache = Cache::Pooled(self.pool.insert(session.caches()));
            }
            if let (Cache::Pooled(id), Some(job)) = (&slot.cache, &slot.job) {
                tokens.push(job.tokens[slot.seen.len()]);
                tokens.extend_from_slice(&guessed[i]);
                ids.resize(tokens.len(), *id);
                rows.push((1 + guessed[i].len(), 1 + guessed[i].len(), i));
                ready.push((i, 0, 1 + guessed[i].len()));
            }
        }
        let all: Vec<_> = self.slots.iter().map(|s| self.padded(&s.strengths)).collect();
        let mut parts = Vec::new();
        for (i, slot) in self.slots.iter_mut().enumerate() {
            let last = usize::from(takes[i] == slot.left());
            if let (Cache::Own(session), Some(job), 1..) = (&mut slot.cache, &slot.job, takes[i]) {
                let tokens = &job.tokens[slot.seen.len()..][..takes[i]];
                let read = if job.scored < job.prompt_len { takes[i] - last } else { 0 };
                rows.push((takes[i], read + last, i));
                parts.push(Part { tokens, session, logits: read + last });
                if read + last > 0 {
                    ready.push((i, read, last));
                }
            }
        }
        let mixed = model.is_none().then(|| {
            let texts: Vec<_> = rows.iter().map(|&(rows, logits, slot)| (rows, logits, all[slot].clone())).collect();
            let whole = self.adapted.as_ref().unwrap_or(self.model);
            whole.with_strengths_of(&texts).expect("each of its texts has a model")
        });
        let model = model.or(mixed.as_ref()).expect("one of the two");
        let next = Next { pool: &mut self.pool, ids: &ids, tokens: &tokens };
        let logits = model.forward_batch((!ids.is_empty()).then_some(next), &mut parts);
        let logits = logits.map(|t| t.to_vec()).unwrap_or_default();
        for (slot, &take) in self.slots.iter_mut().zip(takes) {
            slot.advance(take);
            if let (Cache::Own(session), Some(job), 1..) = (&mut slot.cache, &slot.job, take) {
                session.keep(job.mark(slot.seen.len()));
            }
        }
        (ready, logits)
    }

    /// After a step of `takes` cut short, which leaves caches half written. Without memory, those that nobody uses go
    /// first, after the copies of experts and what the draft model has, and then the newest text goes back to the queue until another one ends; what they had waits on the host,
    /// if it may: see [`Batch::park`]. The others go on from where they were. A text that does not fit alone, not even
    /// with nothing else on the device, fails, and so do all of them if the device has another problem.
    fn recover(&mut self, e: Error, takes: &[usize], events: &mut Vec<(u64, Event)>) {
        let working: Vec<usize> = (0..self.slots.len()).filter(|&i| self.slots[i].job.is_some()).collect();
        if !matches!(e, Error::OutOfMemory { .. }) {
            self.wipe();
            return self.fail(e, events);
        }
        // They take memory, and can be read.
        self.slots.iter_mut().filter_map(|s| s.job.as_mut()).for_each(|job| job.later.clear());
        for (slot, _) in self.slots.iter_mut().zip(takes).filter(|(_, take)| **take > 0) {
            // Of a text that was in a pass before the one cut short, the logits have been lost.
            let most = slot.job.as_ref().map_or(0, |j| if j.scored < j.prompt_len { j.scored } else { j.tokens.len() } - 1);
            let len = slot.seen.len().min(most);
            let len = match &mut slot.cache {
                Cache::Own(session) => session.undo(len),
                Cache::Pooled(id) => {
                    self.pool.truncate(*id, len);
                    len
                }
            };
            slot.seen.truncate(len);
        }
        // The CPU can compute the experts that the GPU has copies of.
        if self.model.fewer_copies() {
            return;
        }
        // What the draft model has read can be read again soon, and the texts do without it.
        if let Some(drafter) = self.drafter.as_mut().filter(|d| !d.paused) {
            drafter.forget();
            drafter.paused = true;
            return;
        }
        let idle = |i: &usize| self.slots[*i].job.is_none() && !self.slots[*i].seen.is_empty();
        let mut leaving: Vec<usize> = (0..self.slots.len()).filter(idle).collect();
        if leaving.is_empty() {
            if working.len() == 1 {
                let (job, take) = (self.slots[working[0]].job.as_mut().expect("it works"), takes[working[0]]);
                let len = job.tokens.len();
                if take > FEW {
                    // The fewer it reads at once, the less it takes.
                    self.rows = take / 2;
                } else if len > job.alone + job.alone / 4 {
                    // Its cache and the pool can have more room than they need.
                    job.alone = len;
                    self.wipe();
                } else {
                    self.wipe();
                    self.fail(e, events);
                }
                return;
            }
            self.allowed = working.len() - 1;
            leaving.extend(working.into_iter().max_by_key(|&i| self.slots[i].job.as_ref().map(|j| j.id)));
        }
        for i in leaving {
            if let Some(job) = self.slots[i].job.take() {
                self.waiting.push_back(job);
                self.clock += 1;
                self.slots[i].used = self.clock;
            }
            self.leave(i);
            self.slots[i].seen.clear();
            if let Cache::Pooled(id) = std::mem::replace(&mut self.slots[i].cache, Cache::Own(self.empty.clone())) {
                self.pool.remove(id);
            }
        }
        // The queue is in order of arrival.
        self.waiting.make_contiguous().sort_by_key(|j| j.id);
        // If there is no memory for the copies either, it stays as it is.
        let _ = forja::attempt(|| self.pool.trim());
    }

    /// Forgets what the slots have read, and gives the memory back.
    fn wipe(&mut self) {
        self.pool.clear();
        self.drafter.iter_mut().for_each(Drafter::forget);
        for slot in &mut self.slots {
            slot.cache = Cache::Own(self.empty.clone());
            slot.seen.clear();
        }
    }

    /// Ends all the texts that have a slot.
    fn fail(&mut self, e: Error, events: &mut Vec<(u64, Event)>) {
        let jobs = self.slots.iter_mut().filter_map(|s| s.job.take());
        events.extend(jobs.map(|job| (job.id, Event::Failed(e.to_string()))));
        self.allowed = self.slots.len();
        self.rows = BATCH;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use inferllm_model::Source;

    /// The parts are those of comparing every token with every other, and up to something new those of the loop of
    /// llama.cpp.
    #[test]
    fn parts_of_another_text() {
        let mut x = 1u64;
        let mut any = |most: u64| {
            x = x.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(0x1405_7b7e_f767_814f);
            (x >> 33) % most
        };
        let mut several = 0;
        for _ in 0..3000 {
            let kinds = 1 + any(3);
            let [seen, text] = [0, 1].map(|_| (0..any(40)).map(|_| any(kinds) as u32).collect::<Vec<_>>());
            let least = 1 + any(5) as usize;
            let start = common(&seen, &text);
            let mut all = Vec::from_iter((start > 0).then_some(Piece { from: 0, to: 0, len: start }));
            let mut want = all.clone();
            let (mut from, mut to) = (start, start);
            while from < seen.len() && to < text.len() {
                let n = common(&seen[from..], &text[to..]);
                if n >= least {
                    want.push(Piece { from, to, len: n });
                    (from, to) = (from + n, to + n);
                } else {
                    from += 1;
                }
            }
            let got = pieces(&seen, &text, least);
            assert!(got.starts_with(&want), "{got:?} {want:?} {seen:?} {text:?} {least}");
            let (mut from, mut to) = (start, start);
            while to < text.len() {
                match (from..seen.len()).find(|&at| common(&seen[at..], &text[to..]) >= least) {
                    Some(at) => {
                        let len = common(&seen[at..], &text[to..]);
                        all.push(Piece { from: at, to, len });
                        (from, to) = (at + len, to + len);
                    }
                    None => to += 1,
                }
            }
            several += usize::from(want.len() > 2 && all.len() > want.len());
            assert_eq!(got, all, "{seen:?} {text:?} {least}");
        }
        assert!(several > 100, "{several}");
        // A step for each token would take longer than reading them.
        let changed: Vec<u32> = (0..2000).map(|t| if t % 40 == 0 { 5000 } else { t }).collect();
        assert_eq!(pieces(&Vec::from_iter(0..2000), &changed, 16).len(), GAPS);
    }

    /// Whatever a token takes, the steps get close to the time that there is, and no step alone changes much.
    #[test]
    fn prompts_beside_others_take_their_time() {
        for (fixed, each) in [(0.0, 0.0001), (0.02, 0.001), (0.1, 0.002), (0.0, 0.01), (0.2, 0.02), (1.0, 0.1)] {
            let time = |read: usize| fixed + each * read as f64;
            let mut now = BATCH;
            for step in 0..40 {
                // Now and then a prompt ends before.
                let read = if step % 7 == 6 { now.min(5) } else { now };
                now = chunk(now, read, time(read), WAIT);
                assert!((FEW..=BATCH).contains(&now));
            }
            let took = time(now);
            assert!(now == FEW || took <= 1.3 * WAIT, "{fixed} {each}: {now} tokens in {took}");
            assert!(now == BATCH || took >= 0.7 * WAIT, "{fixed} {each}: {now} tokens in {took}");
        }
    }

    /// The memory ends while a part waits for what goes before it: then it is read.
    #[test]
    fn parts_after_a_step_cut_short() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/small-qwen3");
        let source = Source::open(dir, &forja::Setup::from_args(&mut vec!["--device=cpu".to_string()]).unwrap()).unwrap();
        let (model, tokenizer) = (source.load().unwrap(), source.tokenizer().unwrap());
        let mut batch = Batch::new(&model, &tokenizer, 1, 4096, None);
        let (page, new) = (Vec::from_iter(1..=80), vec![100; 5]);
        let ask = |prompt| Request {
            prompt, max: 8, sampler: Sampler::greedy(), ignore_end: true, grammar: None, strengths: None, mark: None,
        };
        batch.submit(ask([&[90, 91][..], &page].concat())).unwrap();
        while !batch.is_idle() {
            forja::no_grad(|| batch.step());
        }
        batch.submit_with(ask([&new[..], &page, &new].concat()), Extra { reuse: 16, start: None }).unwrap();
        batch.admit(&mut Vec::new());
        assert_eq!(batch.slots[0].job.as_ref().unwrap().later.len(), 1);
        let mut events = Vec::new();
        batch.recover(Error::OutOfMemory("a test".into()), &[5], &mut events);
        assert!(events.is_empty());
        let (mut read, mut wrote) = (0, 0);
        while !batch.is_idle() {
            let events = forja::no_grad(|| batch.step());
            wrote += events.iter().filter(|e| matches!(e.1, Event::Token(_))).count();
            read += batch.last().read;
        }
        assert_eq!((read, wrote), (90, 8));
    }

    /// A text with parts of another one, with the caches in slots, in the pool and on the host.
    #[test]
    fn parts_are_not_read_again() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/small-qwen3");
        let source = Source::open(dir, &forja::Setup::from_args(&mut vec!["--device=cpu".to_string()]).unwrap()).unwrap();
        let (model, tokenizer) = (source.load().unwrap(), source.tokenizer().unwrap());
        let text = |n: usize, seed: usize| (0..n).map(|t| ((t * t * 7 + t * seed + seed) % model.vocabulary()) as u32).collect::<Vec<u32>>();
        let (start, old, page, end) = (text(30, 1), text(25, 2), text(60, 3), text(5, 4));
        let (first, second) = ([&start[..], &old, &page].concat(), [&start[..], &page, &end].concat());
        let run = |batch: &mut Batch, prompt: &[u32], least: usize| {
            let (prompt, sampler) = (prompt.to_vec(), Sampler::greedy());
            let ask = Request { prompt, max: 8, sampler, ignore_end: true, grammar: None, strengths: None, mark: None };
            batch.submit_with(ask, Extra { reuse: least, start: None }).unwrap();
            let (mut had, mut tokens) = (0, Vec::new());
            while !batch.is_idle() {
                for (_, event) in forja::no_grad(|| batch.step()) {
                    match event {
                        Event::Start { cached } => had = cached,
                        Event::Token(token) => tokens.push(token),
                        Event::Failed(why) => panic!("{why}"),
                        _ => {}
                    }
                }
            }
            (had, tokens)
        };
        let exact = run(&mut Batch::new(&model, &tokenizer, 1, 4096, None), &second, 0).1;
        for (slots, shelf) in [(1, 0), (2, 0), (1, usize::MAX)] {
            let mut batch = Batch::new(&model, &tokenizer, slots, 4096, None).park(shelf);
            let mut ask = |prompt: &[u32], least: usize| run(&mut batch, prompt, least);
            assert_eq!(ask(&first, 0).0, 0);
            // The parts are too short.
            let other = [&start[..], &page[..40], &end].concat();
            assert_eq!(ask(&other, 41).0, 30);
            assert_eq!(ask(&first, 0).0, if slots == 1 && shelf == 0 { 30 } else { first.len() - 1 });
            assert_eq!(ask(&second, 20).0, 90, "{slots} slots, {shelf}");
            // Who asks for the same can go on from there, and who does not gets only what was read as in its text.
            assert_eq!(ask(&second, 20).0, 94);
            let same = if slots == 1 && shelf == 0 { 30 } else { 70 };
            assert_eq!(ask(&second, 0), (same, exact.clone()), "{slots} slots, {shelf}");
            // Something new instead of what goes, longer and shorter, at the start and twice.
            let news = [text(33, 5), text(3, 6)];
            for (i, new) in news.iter().enumerate() {
                let parts = [&start[..], new, &page, new, &end].concat();
                ask(&[&start[..], &old, &page, &old, &end].concat(), 0);
                assert_eq!(ask(&parts, 20).0, 90, "{i}, {slots} slots, {shelf}");
                assert_eq!(ask(&parts, 0).0, 30 + new.len(), "{i}, {slots} slots, {shelf}");
            }
            // Nothing in common at the start.
            ask(&first, 0);
            assert_eq!(ask(&[&[9, 8, 7][..], &first, &end].concat(), 20).0, first.len(), "{slots} slots, {shelf}");
        }
    }

    /// The memory ends every few steps, when the caches already have the tokens of the step: the texts are the same, and
    /// with room on the host only those of the step are read again, or those since a point if the state is linear.
    #[test]
    fn texts_go_on_after_a_step_cut_short() {
        for name in ["small-qwen3moe", "small-qwen35", "small-mamba", "small-mamba2", "small-granitehybrid-experts", "small-falcon-h1"] {
            let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data").join(name);
            let source = Source::open(dir, &forja::Setup::from_args(&mut vec!["--device=cpu".to_string()]).unwrap()).unwrap();
            let (model, tokenizer) = (source.load().unwrap(), source.tokenizer().unwrap());
            let text = |i: usize| (0..60 + i).map(|t| ((t * t * 7 + t * i + i) % model.vocabulary()) as u32).collect();
            let run = |shelf: usize, every: usize, most: usize| {
                let mut batch = Batch::new(&model, &tokenizer, 3, 4096, None).park(shelf);
                if most > 0 {
                    batch = batch.draft(&model, most, 0.0);
                }
                let (mut texts, mut read, mut steps, mut again) = (vec![Vec::new(); 5], 0, 0, 0);
                for i in 0..5 {
                    let sampler = Sampler::greedy();
                    let ask = Request { prompt: text(i), max: 12, sampler, ignore_end: true, grammar: None, strengths: None, mark: Some(50) };
                    assert_eq!(batch.submit(ask).unwrap(), i as u64 + 1);
                }
                while !batch.is_idle() {
                    let events = forja::no_grad(|| batch.step());
                    read += batch.last().read;
                    for (id, event) in events {
                        match event {
                            Event::Token(token) => texts[id as usize - 1].push(token),
                            Event::Failed(why) => panic!("{name}: {why}"),
                            _ => {}
                        }
                    }
                    steps += 1;
                    assert!(steps < 500, "{name}: it does not end");
                    if every > 0 && steps % every == 0 && batch.slots.iter().filter(|s| s.job.is_some()).count() > 1 {
                        let before: usize = batch.slots.iter().filter(|s| s.job.is_some()).map(|s| s.seen.len()).sum();
                        let takes: Vec<usize> = batch.slots.iter().map(|s| s.left().min(1)).collect();
                        forja::no_grad(|| batch.run(&takes, &vec![Vec::new(); 3]));
                        batch.recover(Error::OutOfMemory("a test".into()), &takes, &mut Vec::new());
                        let have = batch.slots.iter().map(|s| s.seen.len()).chain(batch.parked.iter().map(|p| p.seen.len()));
                        again += before.saturating_sub(have.sum());
                    }
                }
                (texts, read, again)
            };
            let (want, total, _) = run(0, 0, 0);
            assert!(want.iter().all(|t| t.len() == 12), "{name}");
            for every in [3, 4, 7] {
                let [(lost, more, _), (kept, less, again)] = [0, usize::MAX].map(|shelf| run(shelf, every, 0));
                assert!(lost == want && kept == want, "{name}, every {every} steps");
                assert!(more > total && less < more, "{name}, every {every} steps: {total}, {more}, {less}");
                if model.session(None).can_rewind() {
                    assert!(run(usize::MAX, every, 3).0 == want, "{name}, every {every} steps with a draft");
                    assert_eq!((less, again), (total, 0), "{name}, every {every} steps");
                }
            }
        }
    }

    /// The log-probabilities of the prompts are those of the whole text read at once, once each and in order, with
    /// prompts of several steps, others beside them, what the caches have and steps cut short.
    #[test]
    fn prompts_have_logprobs() {
        for name in ["small-qwen3moe", "small-qwen35", "small-mamba", "small-mamba2", "small-granitehybrid-experts", "small-falcon-h1"] {
            let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data").join(name);
            let source = Source::open(dir, &forja::Setup::from_args(&mut vec!["--device=cpu".to_string()]).unwrap()).unwrap();
            let (model, tokenizer) = (source.load().unwrap(), source.tokenizer().unwrap());
            let long: Vec<u32> = (0..300).map(|t| ((t * t * 7 + t) % model.vocabulary()) as u32).collect();
            let texts = [&long[..], &long[..SCORED + 1], &long[..SCORED], &long[..2], &long[..1], &long[..40]];
            for every in [0, 2, 3] {
                let mut batch = Batch::new(&model, &tokenizer, 3, 4096, None).park(usize::MAX);
                for (i, text) in texts.iter().enumerate() {
                    let mut sampler = Sampler::greedy();
                    // The last one does not ask for them.
                    (sampler.top_logprobs, sampler.prompt_logprobs) = (Some(3), i != 5);
                    let ask = Request { prompt: text.to_vec(), max: 4, sampler, ignore_end: true, grammar: None, strengths: None, mark: None };
                    batch.submit(ask).unwrap();
                }
                let (mut got, mut written, mut steps) = (vec![Vec::new(); 6], [0; 6], 0);
                while !batch.is_idle() {
                    for (id, event) in forja::no_grad(|| batch.step()) {
                        let i = id as usize - 1;
                        match event {
                            Event::Prompt(all) => {
                                assert!(all.len() <= SCORED && written[i] == 0);
                                got[i].extend(all);
                            }
                            Event::Token(_) => written[i] += 1,
                            Event::Failed(why) => panic!("{name}: {why}"),
                            _ => {}
                        }
                    }
                    steps += 1;
                    assert!(steps < 500, "{name}: it does not end");
                    if every > 0 && steps % every == 0 && batch.slots.iter().filter(|s| s.job.is_some()).count() > 1 {
                        let takes: Vec<usize> = batch.slots.iter().map(|s| s.left().min(1)).collect();
                        forja::no_grad(|| batch.run(&takes, &vec![Vec::new(); 3]));
                        batch.recover(Error::OutOfMemory("a test".into()), &takes, &mut Vec::new());
                    }
                }
                assert_eq!(written, [4; 6]);
                assert!(got[5].is_empty());
                for (text, got) in texts.iter().zip(&got).take(5) {
                    assert_eq!(got.len(), text.len() - 1, "{name}, every {every} steps");
                    let logits = forja::no_grad(|| model.logits(text, 0, text.len())).to_vec();
                    for (at, (got, row)) in got.iter().zip(logits.chunks(model.vocabulary())).enumerate() {
                        let want = compute_logprob(row, text[at + 1], 3);
                        assert!(got.id == want.id && (got.logprob - want.logprob).abs() < 1e-4, "{name}, {at}: {got:?}, {want:?}");
                        assert!(got.top.iter().zip(&want.top).all(|(a, b)| (a.1 - b.1).abs() < 1e-4), "{name}, {at}");
                    }
                }
            }
        }
    }
}
