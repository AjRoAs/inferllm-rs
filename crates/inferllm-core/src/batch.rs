//! Several texts at once: sequences of different lengths that come and go between one step and the
//! next, each with a cache of its own.
//!
//! A step takes one token of every sequence that is writing and fills the rest of [`BATCH`] with
//! the prompts that are waiting to be read, so a long prompt does not stop the others. Those that
//! write have their caches in a [`KvPool`], where a step of all takes as many operations as a step
//! of one. The caches stay after a text ends: a prompt that starts like something already read
//! continues from there. What another text takes the place of can wait in the memory of the host: see
//! [`Batch::park`]. And in files, for another day: see [`Batch::disk`].
//!
//! Texts with other strengths for the LoRA adapters of the model go through it in a pass of their own.

mod disk;
mod draft;

pub use disk::{directory, fingerprint};
pub use draft::can_draft;

use crate::grammar::{Grammar, GrammarState};
use crate::model::{BATCH, Next, Part};
use crate::sample::compute_logprob;
use crate::{Model, Sampler, Session, TokenLogprob, Tokenizer};
use forja::nn::KvPool;
use forja::{DType, Device, Error, Result};
use disk::Disk;
use draft::{Drafter, Guess};
use std::collections::VecDeque;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

/// Fewer common tokens than this are read again instead of copying a cache.
const WORTH: usize = 16;
/// A text that has no memory to read this many tokens at once fails.
const FEW: usize = 16;
/// Positions that a text gets in the pool from the start, if its limit is not lower.
const RESERVED: usize = 512;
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
    /// Tokens that the draft model guessed, and how many were right.
    pub drafted: usize,
    pub accepted: usize,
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
    mark: Option<usize>,
    grammar: Option<GrammarState>,
    started: bool,
    /// How many tokens of the prompt have log-probabilities already, or need none.
    scored: usize,
    /// How many tokens it had when it was read again with nothing else on the device.
    alone: usize,
    strengths: Vec<f32>,
    /// The model with those strengths, if they are not the ones of the batch.
    model: Option<Arc<Model>>,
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
    /// Of the adapters that `cache` was made with: it is of no use with others.
    strengths: Vec<f32>,
    job: Option<Job>,
    /// When it last had a job.
    used: u64,
}

impl Slot {
    /// Tokens that have not been through the model.
    fn left(&self) -> usize {
        self.job.as_ref().map_or(0, |j| j.tokens.len() - self.seen.len())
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
    waiting: VecDeque<Job>,
    parked: Vec<Parked>,
    /// Bytes that `parked` may take.
    shelf: usize,
    disk: Option<Disk>,
    /// See [`Batch::draft`].
    drafter: Option<Drafter<'a>>,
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
        let slot = |_| Slot { cache: Cache::Own(empty.clone()), seen: Vec::new(), strengths: Vec::new(), job: None, used: 0 };
        Batch {
            model,
            tokenizer,
            vocab: None,
            pool: KvPool::new(),
            slots: (0..slots).map(slot).collect(),
            empty,
            allowed: slots,
            rows: BATCH,
            waiting: VecDeque::new(),
            parked: Vec::new(),
            shelf: 0,
            disk: None,
            drafter: None,
            cache,
            context: context.min(model.config.context),
            clock: 0,
            last: Pass::default(),
        }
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
        // Run once, the model says what its sessions have.
        let mut like = self.empty.clone();
        forja::attempt(|| forja::no_grad(|| self.model.forward(&[0; disk::PROBE], &mut like)))?;
        let host = Device::cpu();
        self.disk = Some(Disk::open(dir, most, model, like.to_devices(|_| &host))?);
        Ok(self)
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
        for slot in self.slots.iter().filter(|s| s.job.is_none()) {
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
        let next = self.parked.iter().find(|p| !disk.has(&p.seen, &p.strengths, p.bytes));
        next.inspect(|p| disk.write(&p.session, &p.seen, &p.strengths)).is_some()
    }

    /// Has `model`, a small one that [`can_draft`], guess up to `most` tokens of each text at every step, for the
    /// large one to read together. It stops before a token whose probability is under `least`.
    pub fn draft(mut self, model: &'a Model, most: usize, least: f32) -> Batch<'a> {
        assert!(!self.linear() && model.session(None).can_rewind(), "a state that does not go back");
        self.drafter = Some(Drafter::new(model, self.slots.len(), self.cache, most, least));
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
        self.slots.iter().map(|s| s.job.as_ref().map(one)).collect()
    }

    /// How many texts wait for a slot.
    pub fn waiting(&self) -> usize {
        self.waiting.len()
    }

    /// What the last step ran, nothing if it failed.
    pub fn last(&self) -> Pass {
        self.last
    }

    /// Whether there is nothing to do.
    pub fn is_idle(&self) -> bool {
        self.waiting.is_empty() && self.slots.iter().all(|s| s.job.is_none())
    }

    /// Puts a text in the queue and returns its number, which comes with its events.
    pub fn submit(&mut self, r: Request) -> Result<u64> {
        if r.prompt.is_empty() || r.max == 0 {
            return Err(Error::Format("nothing to read or to generate".into()));
        }
        if r.prompt.len() >= self.context {
            let (len, context) = (r.prompt.len(), self.context);
            return Err(Error::Format(format!("the prompt has {len} tokens and the context {context}")));
        }
        if let Some(id) = r.prompt.iter().find(|&&id| id as usize >= self.model.vocabulary()) {
            return Err(Error::Format(format!("the model has no token {id}")));
        }
        let loaded: Vec<f32> = self.model.adapters().map(|(strength, _)| strength).collect();
        let strengths = r.strengths.unwrap_or_else(|| loaded.clone());
        let jobs = self.waiting.iter().chain(self.slots.iter().filter_map(|s| s.job.as_ref()));
        let model = match { jobs }.find(|j| j.strengths == strengths) {
            Some(job) => job.model.clone(),
            None if strengths == loaded => None,
            None => Some(Arc::new(self.model.with_strengths(&strengths)?)),
        };
        self.clock += 1;
        let prompt_len = r.prompt.len();
        self.waiting.push_back(Job {
            id: self.clock,
            limit: self.context.min(prompt_len.saturating_add(r.max)),
            prompt_len,
            tokens: r.prompt,
            scored: if r.sampler.prompt_logprobs && r.sampler.top_logprobs.is_some() { 1 } else { prompt_len },
            sampler: r.sampler,
            ignore_end: r.ignore_end,
            mark: r.mark,
            grammar: r.grammar.map(|g| g.state()),
            started: false,
            alone: 0,
            strengths,
            model,
        });
        Ok(self.clock)
    }

    /// Stops a text. What was read stays in the cache.
    pub fn cancel(&mut self, id: u64) {
        self.waiting.retain(|j| j.id != id);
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
            self.parked.push(Parked { session, seen, strengths, used: self.clock, bytes });
        }
        let mut next = 0;
        while next < self.waiting.len() {
            let working = self.slots.iter().filter(|s| s.job.is_some()).count();
            if working >= self.allowed {
                return;
            }
            let Job { tokens, strengths, scored, prompt_len, .. } = &self.waiting[next];
            // The last token always goes through the model: its logits are needed. And so are those before each token
            // without its log-probability.
            let usable = &tokens[..if scored < prompt_len { *scored } else { tokens.len() } - 1];
            let linear = self.linear();
            let have = |s: &Slot| match (&s.cache, common(&s.seen, usable)) {
                _ if s.strengths != *strengths => 0,
                // Linear attention goes back only to some positions.
                (Cache::Own(session), n) => session.reachable(n),
                (Cache::Pooled(_), n) => n,
            };
            let (source, kept) = (self.slots.iter().map(have).enumerate())
                .max_by_key(|&(i, n)| (n, self.slots[i].job.is_none(), std::cmp::Reverse(i)))
                .expect("there are slots");
            let have = |p: &Parked| match common(&p.seen, usable) {
                n if p.strengths == *strengths => p.session.reachable(n),
                _ => 0,
            };
            let parked = self.parked.iter().map(have).enumerate().max_by_key(|&(_, n)| n);
            let parked = parked.filter(|&(_, n)| n > kept && n >= WORTH);
            let kept = parked.map_or(kept, |(_, n)| n);
            // Another text is reading the same beginning: wait for it instead of reading it twice.
            let reading = self.slots.iter().filter(|s| s.left() > 1);
            let alike = reading.filter_map(|s| s.job.as_ref()).filter(|j| j.strengths == *strengths);
            let soon = alike.map(|j| match common(&j.tokens, usable) {
                n if linear => j.mark.filter(|&m| m <= n).unwrap_or(0),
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
                self.parked[i].session.clone()
            });
            if !goes_on {
                self.leave(target);
            }
            let kept = self.begin(source, target, kept, parked);
            let slot = &mut self.slots[target];
            slot.seen.extend_from_slice(&job.tokens[..kept]);
            slot.strengths.clone_from(&job.strengths);
            if !job.started {
                job.started = true;
                events.push((job.id, Event::Start { cached: kept }));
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
        let whole = |s: &Slot| s.strengths == slot.strengths && s.seen.starts_with(&slot.seen) && s.reaches(len);
        if self.slots.iter().enumerate().any(|(i, s)| i != at && whole(s)) {
            return;
        }
        let alike = |p: &Parked| p.strengths == slot.strengths;
        let whole = |p: &&mut Parked| alike(p) && p.seen.starts_with(&slot.seen) && p.session.reachable(len) == len;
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
        self.parked.retain(|p| !(alike(p) && slot.seen.starts_with(&p.seen) && slot.reaches(p.seen.len())));
        self.shed(self.shelf - bytes);
        let slot = &self.slots[at];
        let host = Device::cpu();
        let copy = forja::attempt(|| match &slot.cache {
            Cache::Own(session) => session.to_devices(|_| &host),
            Cache::Pooled(id) => Session::of(self.pool.get_on(*id, len, &host)),
        });
        if let Ok(session) = copy {
            let (seen, strengths) = (slot.seen.clone(), slot.strengths.clone());
            self.parked.push(Parked { session, seen, strengths, used: slot.used, bytes });
        }
    }

    /// Leaves in slot `target` a cache with the first `kept` positions of `source`, or of `parked` if there is one, and
    /// no tokens noted. Returns how many there are: none if they are too few to copy or do not fit in memory.
    fn begin(&mut self, source: usize, target: usize, kept: usize, parked: Option<Session>) -> usize {
        let kept = if parked.is_some() || source == target || kept >= WORTH { kept } else { 0 };
        let copy = || match (&self.slots[source].cache, parked) {
            _ if kept == 0 => self.empty.clone(),
            (_, Some(mut session)) => {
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
        let kept = if copy.is_ok() { kept } else { 0 };
        let new = Cache::Own(copy.unwrap_or_else(|_| self.empty.clone()));
        let slot = &mut self.slots[target];
        slot.seen.clear();
        if let Cache::Pooled(id) = std::mem::replace(&mut slot.cache, new) {
            self.pool.remove(id);
        }
        kept
    }

    /// Runs the model once and returns what came out, by the number of each text. Call it inside
    /// [`forja::no_grad`].
    pub fn step(&mut self) -> Vec<(u64, Event)> {
        let mut events = Vec::new();
        self.last = Pass::default();
        self.admit(&mut events);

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
        let most = self.drafter.as_ref().filter(|d| !d.paused).map_or(0, |d| d.most);
        let mut guesses = Vec::new();
        for i in order {
            let slot = &self.slots[i];
            if let Some(job) = slot.job.as_ref().filter(|_| most > 0) {
                // The one that comes after all of them is not a guess.
                let most = most.min(job.limit - job.tokens.len() - 1).min(room.saturating_sub(1));
                let writes = slot.left() == 1 && !slot.seen.is_empty();
                if !writes || most > 0 {
                    let most = if writes { most } else { 0 };
                    guesses.push((i, most));
                    room -= most;
                }
            }
            takes[i] = slot.left().min(room);
            if let (Cache::Own(session), Some(job)) = (&slot.cache, &slot.job) {
                takes[i] = takes[i].min(session.stop(job.mark, job.tokens.len()) - slot.seen.len());
            }
            if slot.job.as_ref().is_some_and(|j| j.scored < j.prompt_len) {
                takes[i] = takes[i].min(scores);
                scores -= takes[i];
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
        let done = forja::attempt(|| {
            let guessed = self.guess(&guesses);
            let (ready, logits) = self.run(&takes, &guessed);
            (guessed, ready, logits)
        });
        let (guessed, ready, logits) = match done {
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
                pass.accepted += 1;
            }
            if let (Cache::Pooled(id), 2..) = (&slot.cache, count) {
                self.pool.truncate(*id, slot.seen.len());
            }
        }
        self.last = pass;
        events
    }

    /// What the draft model says that comes next in each slot, up to as many tokens as `most` says of some of them.
    fn guess(&mut self, most: &[(usize, usize)]) -> Vec<Vec<u32>> {
        let Some(drafter) = self.drafter.as_mut().filter(|_| !most.is_empty()) else {
            return vec![Vec::new(); self.slots.len()];
        };
        let texts = most.iter().filter_map(|&(slot, most)| {
            let job = self.slots[slot].job.as_ref()?;
            Some(Guess { slot, tokens: &job.tokens, most, endless: job.ignore_end })
        });
        drafter.guess(&texts.collect::<Vec<_>>(), self.tokenizer, self.model.vocabulary())
    }

    /// Runs the next `takes[i]` tokens of each slot `i`, with a pass for each model there is, and what is `guessed` that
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
        let (mut ready, mut logits) = (Vec::new(), Vec::new());
        for (model, of) in passes {
            let takes: Vec<usize> = (0..takes.len()).map(|i| if of.contains(&i) { takes[i] } else { 0 }).collect();
            let (some, more) = self.pass(model.as_deref().unwrap_or(self.model), &takes, guessed);
            ready.extend(some);
            logits.extend(more);
        }
        (ready, logits)
    }

    /// [`Batch::run`] of the slots that go through the same model.
    fn pass(&mut self, model: &Model, takes: &[usize], guessed: &[Vec<u32>]) -> (Vec<(usize, usize, usize)>, Vec<f32>) {
        let (mut ids, mut tokens, mut ready) = (Vec::new(), Vec::new(), Vec::new());
        let linear = self.linear();
        for (i, slot) in self.slots.iter_mut().enumerate() {
            if takes[i] == 0 || linear || slot.left() != 1 || slot.seen.is_empty() {
                continue;
            }
            if let Cache::Own(session) = &slot.cache {
                // Growing moves every text, and a text often ends before its limit.
                self.pool.reserve(slot.job.as_ref().map_or(0, |j| j.limit.min(RESERVED)));
                slot.cache = Cache::Pooled(self.pool.insert(&session.caches));
            }
            if let (Cache::Pooled(id), Some(job)) = (&slot.cache, &slot.job) {
                tokens.push(job.tokens[slot.seen.len()]);
                tokens.extend_from_slice(&guessed[i]);
                ids.resize(tokens.len(), *id);
                ready.push((i, 0, 1 + guessed[i].len()));
            }
        }
        let mut parts = Vec::new();
        for (i, slot) in self.slots.iter_mut().enumerate() {
            let last = usize::from(takes[i] == slot.left());
            if let (Cache::Own(session), Some(job), 1..) = (&mut slot.cache, &slot.job, takes[i]) {
                let tokens = &job.tokens[slot.seen.len()..][..takes[i]];
                let read = if job.scored < job.prompt_len { takes[i] - last } else { 0 };
                parts.push(Part { tokens, session, logits: read + last });
                if read + last > 0 {
                    ready.push((i, read, last));
                }
            }
        }
        let next = Next { pool: &mut self.pool, ids: &ids, tokens: &tokens };
        let logits = model.forward_batch((!ids.is_empty()).then_some(next), &mut parts);
        let logits = logits.map(|t| t.to_vec()).unwrap_or_default();
        for (slot, &take) in self.slots.iter_mut().zip(takes) {
            slot.advance(take);
            if let (Cache::Own(session), Some(job), 1..) = (&mut slot.cache, &slot.job, take) {
                session.keep(job.mark);
            }
        }
        (ready, logits)
    }

    /// After a step of `takes` cut short, which leaves caches half written. Without memory, those that nobody uses go
    /// first, after what the draft model has, and then the newest text goes back to the queue until another one ends; what they had waits on the host,
    /// if it may: see [`Batch::park`]. The others go on from where they were. A text that does not fit alone, not even
    /// with nothing else on the device, fails, and so do all of them if the device has another problem.
    fn recover(&mut self, e: Error, takes: &[usize], events: &mut Vec<(u64, Event)>) {
        let working: Vec<usize> = (0..self.slots.len()).filter(|&i| self.slots[i].job.is_some()).collect();
        if !matches!(e, Error::OutOfMemory { .. }) {
            self.wipe();
            return self.fail(e, events);
        }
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
    use crate::Source;

    /// The memory ends every few steps, when the caches already have the tokens of the step: the texts are the same, and
    /// with room on the host only those of the step are read again, or those since a point if the state is linear.
    #[test]
    fn texts_go_on_after_a_step_cut_short() {
        for name in ["small-qwen3moe", "small-qwen35", "small-mamba"] {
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
        for name in ["small-qwen3moe", "small-qwen35", "small-mamba"] {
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
