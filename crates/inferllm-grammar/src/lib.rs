//! Constrained decoding over byte-level grammars: GBNF, JSON objects, JSON Schema, regular expressions and lists of
//! texts.
//!
//! A [`Grammar`] compiles to right-recursive rules over byte sets (`[u64; 4]`) and nonterminals.
//! [`GrammarState`] tracks the active call stacks byte by byte. Stacks that share what is under their
//! top are kept once ([`Stacks`]), because an ambiguous grammar has many. It keeps every set of stacks it has
//! been in, where each byte leads from there and the token mask: a text goes through few different
//! ones, and going through the vocabulary again would take longer than the model.

use forja::{Error, Result};
use inferllm_base::Tokenizer;
use serde_json::{Map, Value as Json};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

mod regex;
mod search;

/// The last character of Unicode.
const LAST_CHAR: u32 = 0x10ffff;
/// Elements that repetitions can add, because a few characters can ask for many.
const MAX_SIZE: usize = 100_000;
/// Groups of GBNF one inside another, as in llama.cpp.
const MAX_GROUPS: usize = 256;
/// Sets of stacks and unions of two that one byte can make before the grammar is refused.
const MAX_MADE: usize = 20_000;
/// Positions of the longest stack before the grammar is refused: [`Stacks`] goes down them by recursion.
const MAX_LONGEST: usize = 1000;
/// Rules open at once, which is how deep a text can nest.
const MAX_DEPTH: usize = 128;
/// Bytes that a [`GrammarState`] keeps, more or less, before it starts again from where it is.
const MAX_KEPT: usize = 16 << 20;

/// Bytes that a character can have after its first one.
const TAIL: usize = 3;

/// 256-bit set of allowed byte values.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ByteSet([u64; 4]);

impl ByteSet {
    pub const fn empty() -> ByteSet {
        ByteSet([0; 4])
    }

    pub const fn singleton(b: u8) -> ByteSet {
        let mut s = [0u64; 4];
        s[(b >> 6) as usize] |= 1u64 << (b & 63);
        ByteSet(s)
    }

    pub fn insert(&mut self, b: u8) {
        self.0[(b >> 6) as usize] |= 1u64 << (b & 63);
    }

    pub fn insert_range(&mut self, lo: u8, hi: u8) {
        for b in lo..=hi {
            self.insert(b);
        }
    }

    pub fn contains(&self, b: u8) -> bool {
        (self.0[(b >> 6) as usize] >> (b & 63)) & 1 != 0
    }

    pub fn union_with(&mut self, other: ByteSet) {
        for i in 0..4 {
            self.0[i] |= other.0[i];
        }
    }

    pub fn invert(&self) -> ByteSet {
        ByteSet([!self.0[0], !self.0[1], !self.0[2], !self.0[3]])
    }

    pub fn is_empty(&self) -> bool {
        self.0 == [0; 4]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Elem {
    Byte(ByteSet),
    /// A whole token, one of [`Tokens::sets`].
    Token(usize),
    Rule(usize),
}

/// Tokens from the first to the last of each pair, both included. The pairs are in order and apart.
type Ids = Vec<(u32, u32)>;

fn joined(mut all: Ids) -> Ids {
    all.sort_unstable();
    let mut out = Ids::new();
    for (from, to) in all {
        match out.last_mut() {
            Some(last) if from <= last.1.saturating_add(1) => last.1 = last.1.max(to),
            _ => out.push((from, to)),
        }
    }
    out
}

fn within(ids: &Ids, id: u32) -> bool {
    ids.get(ids.partition_point(|x| x.1 < id)).is_some_and(|x| x.0 <= id)
}

/// Bytes that a character lacks after `bytes`, if it lacked `left` before. `None` if they are not text.
fn cut(left: usize, bytes: &[u8]) -> Option<usize> {
    let next = |left: usize, &b: &u8| match (left, b) {
        (1.., 0x80..=0xbf) => Some(left - 1),
        (0, 0..=0x7f) => Some(0),
        (0, 0xc0..=0xdf) => Some(1),
        (0, 0xe0..=0xef) => Some(2),
        (0, 0xf0..) => Some(3),
        _ => None,
    };
    // One without bytes is of control, and goes between two characters.
    if bytes.is_empty() && left > 0 { None } else { bytes.iter().try_fold(left, next) }
}

/// A set of tokens that can come next.
struct Whole {
    set: usize,
    /// What the character that a token of the same set left half done lacks: see [`cut`].
    left: usize,
    /// The stacks for after it.
    behind: Set,
}

/// What a grammar says of the tokens by themselves, and not of their text.
#[derive(Debug, Default)]
struct Tokens {
    /// Those of each `<...>`, or all the others if it goes after `!`.
    sets: Vec<(bool, Ids)>,
    /// For each one, the rule that ends a character that a token left half done: as many bytes as it can lack.
    tails: Vec<usize>,
    /// All that are named: their text is of no use for the characters.
    named: Ids,
    /// Those that end a text, which is not for a rule to say, and those without a text or with a zero.
    never: Ids,
}

impl Tokens {
    fn has(&self, set: usize, id: u32) -> bool {
        let (not, ids) = &self.sets[set];
        within(ids, id) != *not && !within(&self.never, id)
    }

    /// Which of the first `count` tokens are in some of `sets`. Going through all of them for each set would be slow,
    /// and a grammar can have thousands.
    fn any(&self, sets: impl Iterator<Item = usize>, count: usize) -> Vec<bool> {
        // How many more there are at each token than at the one before: of the sets that have it, and of those that
        // have all but it.
        let (mut with, mut without, mut others) = (vec![0i32; count + 1], vec![0i32; count + 1], 0);
        for (not, ids) in sets.map(|set| &self.sets[set]) {
            others += i32::from(*not);
            let change = if *not { &mut without } else { &mut with };
            for &(from, to) in ids {
                change[count.min(from as usize)] += 1;
                change[count.min(to as usize + 1)] -= 1;
            }
        }
        let (mut a, mut b) = (0, 0);
        let one = |id| {
            a += with[id];
            b += without[id];
            (a > 0 || b < others) && !within(&self.never, id as u32)
        };
        (0..count).map(one).collect()
    }
}

type Alt = Vec<Elem>;
type Rule = Vec<Alt>;

/// A compiled byte-level context-free grammar with `rules[0]` as its root.
#[derive(Clone, Debug)]
pub struct Grammar {
    shape: Arc<Shape>,
    lazy: Option<Arc<Lazy>>,
    /// The text of the tokens of control that also count as their characters.
    shown: Arc<BTreeMap<u32, Vec<u8>>>,
}

/// What the text has to have before the grammar counts: see [`Grammar::lazy`].
#[derive(Debug)]
struct Lazy {
    /// The first one that the text has counts.
    looks: Vec<Look>,
    /// The bytes of the longest word, if all are words.
    longest: Option<usize>,
    tokens: Vec<u32>,
    /// The text of all the tokens of control.
    control: BTreeMap<u32, Vec<u8>>,
}

/// A text that makes a [lazy grammar](Grammar::lazy) start to count.
#[derive(Clone, Debug)]
pub enum Trigger {
    Text(String),
    /// A regular expression somewhere in the text. The grammar counts from its first group that is not empty on, or
    /// from the start of the match if there is none. It takes the same as [`Grammar::regex`], with `^` and `$` anywhere,
    /// up to some size.
    Regex(String),
    /// One that has to match all the text so far.
    WholeRegex(String),
}

#[derive(Debug)]
enum Look {
    Word(Vec<u8>),
    Regex(search::Search),
}

/// The end of a text without a trigger, where one can have started. All of it, with regular expressions.
#[derive(Clone, Debug, Default)]
struct Waiting {
    text: Vec<u8>,
    /// How far each regular expression is, and how much of the text they have read: whole characters.
    searches: Vec<search::Searching>,
    read: usize,
    /// Each token and where it starts.
    tokens: Vec<(u32, usize)>,
}

/// The rules, and what is known of them before any text.
#[derive(Debug)]
struct Shape {
    rules: Vec<Rule>,
    tokens: Tokens,
    /// Which ones take the empty text.
    empty: Vec<bool>,
    /// The number of the cycle that each one that the root reaches is in, alone or with others: it goes after those
    /// that can start with it.
    group: Vec<usize>,
    members: Vec<Vec<usize>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct Pos {
    rule: usize,
    alt: usize,
    elem: usize,
}

/// A set of call stacks, by its number in [`Stacks`].
type Set = usize;
/// Without stacks, and with only the empty one.
const NONE: Set = 0;
const DONE: Set = 1;

/// The stacks by what they have on top: where a rule goes on, never at its end, and the set of those that are under it.
/// Equal sets have the same number.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Node {
    /// The empty stack is one of them.
    done: bool,
    tops: Arc<[(Pos, Set)]>,
    /// Positions of the shortest one and of the longest one.
    depth: (usize, usize),
}

#[derive(Clone, Debug)]
struct Stacks {
    nodes: Vec<Node>,
    ids: HashMap<Node, Set>,
    unions: HashMap<(Set, Set), Set>,
    /// Bytes, more or less.
    kept: usize,
    /// Past this many sets and unions, those that come out are not right.
    most: usize,
}

impl Stacks {
    fn new() -> Stacks {
        let mut new = Stacks { nodes: Vec::new(), ids: HashMap::new(), unions: HashMap::new(), kept: 0, most: 0 };
        new.set(false, Vec::new());
        new.set(true, Vec::new());
        new
    }

    /// The set with these tops, in order and each once.
    fn set(&mut self, done: bool, tops: Vec<(Pos, Set)>) -> Set {
        let depths = || tops.iter().map(|&(_, under)| self.nodes[under].depth);
        let least = if done { 0 } else { depths().map(|d| d.0 + 1).min().unwrap_or(0) };
        let depth = (least, depths().map(|d| d.1 + 1).max().unwrap_or(0));
        let node = Node { done, tops: tops.into(), depth };
        if let Some(&id) = self.ids.get(&node) {
            return id;
        }
        self.kept += 150 + size_of::<(Pos, Set)>() * node.tops.len();
        self.ids.insert(node.clone(), self.nodes.len());
        self.nodes.push(node);
        self.nodes.len() - 1
    }

    fn made(&self) -> usize {
        self.nodes.len() + self.unions.len()
    }

    fn union(&mut self, a: Set, b: Set) -> Set {
        let (a, b) = (a.min(b), a.max(b));
        if a == b || a == NONE || self.made() > self.most {
            return b;
        }
        if let Some(&all) = self.unions.get(&(a, b)) {
            return all;
        }
        let (Node { done, tops: x, .. }, Node { done: other, tops: y, .. }) = (self.nodes[a].clone(), self.nodes[b].clone());
        let mut tops = Vec::with_capacity(x.len() + y.len());
        let (mut x, mut y) = (x.iter().copied().peekable(), y.iter().copied().peekable());
        loop {
            tops.push(match (x.peek(), y.peek()) {
                (Some(&(p, under)), Some(&(q, more))) if p == q => {
                    x.next();
                    y.next();
                    (p, self.union(under, more))
                }
                (Some((p, _)), Some((q, _))) if p > q => y.next().expect("just seen"),
                (Some(_), _) => x.next().expect("just seen"),
                (None, Some(_)) => y.next().expect("just seen"),
                (None, None) => break,
            });
        }
        let all = self.set(done || other, tops);
        self.unions.insert((a, b), all);
        self.kept += 50;
        all
    }

    /// Those of `under` with `top` on them, or none if all go over [`MAX_DEPTH`].
    fn push(&mut self, top: Pos, under: Set) -> Set {
        if under == NONE || self.nodes[under].depth.0 >= MAX_DEPTH {
            return NONE;
        }
        if self.nodes[under].depth.1 >= MAX_LONGEST {
            self.most = 0;
        }
        self.set(false, vec![(top, under)])
    }

    /// Takes `set` from another [`Stacks`].
    fn copy(&mut self, from: &Stacks, set: Set, known: &mut HashMap<Set, Set>) -> Set {
        if let Some(&here) = known.get(&set) {
            return here;
        }
        let node = &from.nodes[set];
        let tops = node.tops.iter().map(|&(top, under)| (top, self.copy(from, under, known))).collect();
        let here = self.set(node.done, tops);
        known.insert(set, here);
        here
    }
}

/// Incremental parsing state for a [`Grammar`].
#[derive(Clone, Debug)]
pub struct GrammarState {
    grammar: Grammar,
    /// Those it has been in. The first one has no stacks: nothing can follow.
    states: Vec<State>,
    ids: HashMap<Set, usize>,
    stacks: Stacks,
    /// Some set was too large to know what can come next.
    lost: bool,
    /// Bytes in `states`, more or less.
    kept: usize,
    now: usize,
    /// Until there is a trigger.
    waiting: Option<Waiting>,
}

#[derive(Clone, Debug)]
struct State {
    /// The empty stack, if the text can end here, and those with an [`Elem::Byte`] or an [`Elem::Token`] on top.
    stacks: Set,
    first: ByteSet,
    /// Where each byte leads, or 0 if it is not known yet.
    next: Box<[u32; 256]>,
    mask: Option<Vec<bool>>,
}

/// Why a text ends when what it has can neither go on nor finish.
const NO_TOKEN: &str = "grammar: no token of the model can come next";

const NOT_AFTER: &str = "grammar: the model wrote a trigger with something that the grammar does not take";

const TOO_AMBIGUOUS: &str = "grammar: too ambiguous: the same text can be read in too many ways";

fn err(msg: impl Into<String>) -> Error {
    Error::Format(format!("grammar: {}", msg.into()))
}

impl Shape {
    fn new(rules: Vec<Rule>, tokens: Tokens) -> Shape {
        // Which rules take the empty text: those with an alternative where all of them do.
        let alts: Vec<(usize, &Alt)> = rules.iter().enumerate().flat_map(|(id, rule)| rule.iter().map(move |alt| (id, alt))).collect();
        let (mut empty, mut users) = (vec![false; rules.len()], vec![Vec::new(); rules.len()]);
        let mut missing: Vec<usize> = alts.iter().map(|(_, alt)| alt.len()).collect();
        for (i, (_, alt)) in alts.iter().enumerate() {
            for elem in *alt {
                if let Elem::Rule(target) = elem {
                    users[*target].push(i);
                }
            }
        }
        let mut work: Vec<usize> = (0..alts.len()).filter(|&i| missing[i] == 0).collect();
        while let Some(i) = work.pop() {
            if !std::mem::replace(&mut empty[alts[i].0], true) {
                for &user in &users[alts[i].0] {
                    missing[user] -= 1;
                    work.extend((missing[user] == 0).then_some(user));
                }
            }
        }
        // What each rule can start with.
        let (mut starts, mut from) = (vec![Vec::new(); rules.len()], vec![Vec::new(); rules.len()]);
        for (id, alt) in alts {
            for elem in alt {
                let Elem::Rule(target) = *elem else { break };
                starts[id].push(target);
                from[target].push(id);
                if !empty[target] {
                    break;
                }
            }
        }
        // Kosaraju's components, without recursion because grammars come from outside.
        let mut reached = vec![false; rules.len()];
        let mut work = vec![0];
        while let Some(id) = work.pop() {
            if !std::mem::replace(&mut reached[id], true) {
                work.extend(rules[id].iter().flatten().filter_map(|e| if let Elem::Rule(target) = e { Some(*target) } else { None }));
            }
        }
        let (mut seen, mut order) = (vec![false; rules.len()], Vec::new());
        for first in (0..rules.len()).filter(|&id| reached[id]) {
            let mut work = vec![(first, false)];
            while let Some((id, done)) = work.pop() {
                if done {
                    order.push(id);
                } else if !std::mem::replace(&mut seen[id], true) {
                    work.push((id, true));
                    work.extend(starts[id].iter().map(|&target| (target, false)));
                }
            }
        }
        let (mut group, mut members) = (vec![usize::MAX; rules.len()], Vec::new());
        for first in order.into_iter().rev() {
            let mut together = Vec::new();
            let mut work = vec![first];
            while let Some(id) = work.pop() {
                if reached[id] && group[id] == usize::MAX {
                    group[id] = members.len();
                    together.push(id);
                    work.extend(&from[id]);
                }
            }
            if !together.is_empty() {
                members.push(together);
            }
        }
        Shape { rules, tokens, empty, group, members }
    }

    /// The rules of a cycle that starts again before reading anything and has more to read behind, which would never
    /// end. Without anything behind, one more turn adds no text. Only those that the root reaches count.
    fn left_recursion(&self) -> Option<&[usize]> {
        let again = |rule: usize, alt: &Alt| {
            for elem in alt.iter().take(alt.len().saturating_sub(1)) {
                let Elem::Rule(target) = *elem else { return false };
                if self.group[target] == self.group[rule] {
                    return true;
                }
                if !self.empty[target] {
                    return false;
                }
            }
            false
        };
        self.members.iter().find(|all| all.iter().any(|&rule| self.rules[rule].iter().any(|alt| again(rule, alt)))).map(Vec::as_slice)
    }
}

impl Grammar {
    /// Parses a GBNF grammar (llama.cpp syntax) with `root` as the starting rule. Tokens in it are an error: see
    /// [`Self::gbnf_of`].
    pub fn gbnf(src: &str) -> Result<Grammar> {
        GbnfParser::new(src, None).parse()
    }

    /// The same for the model of `tokenizer`, whose tokens can be in it: `<think>`, `<[10,20-29]>`, and `!` before
    /// them for any other.
    pub fn gbnf_of(src: &str, tokenizer: &Tokenizer) -> Result<Grammar> {
        GbnfParser::new(src, Some(tokenizer)).parse()
    }

    /// One of these texts, whole.
    pub fn choice(texts: &[&str]) -> Result<Grammar> {
        let mut b = Builder::new();
        let root = b.reserve("root");
        let alts = texts.iter().map(|text| b.literal(text)).collect();
        b.set(root, alts);
        b.finish().possible()
    }

    /// The texts that match a regular expression from start to end. See the module `regex` for what it takes.
    pub fn regex(src: &str) -> Result<Grammar> {
        regex::parse(src)
    }

    /// A grammar matching any JSON object (`{ ... }`).
    pub fn json_object() -> Grammar {
        let mut b = Builder::new();
        let root = b.reserve("root");
        let obj = b.json_object_rule();
        b.set(root, vec![vec![Elem::Rule(obj)]]);
        b.finish()
    }

    /// A grammar matching any JSON value.
    pub fn json_value() -> Grammar {
        let mut b = Builder::new();
        let root = b.reserve("root");
        let val = b.json_value_rule();
        b.set(root, vec![vec![Elem::Rule(val)]]);
        b.finish()
    }

    /// Compiles a JSON Schema subset (`object`, `array`, `string`, `integer`, `number`, `boolean`,
    /// `null`, `enum`, `const`, `anyOf`, `oneOf`, `$ref`, `required`, `properties`,
    /// `additionalProperties`) into a byte-level grammar.
    pub fn json_schema(schema: &Json) -> Result<Grammar> {
        let mut b = Builder::new();
        let root = b.reserve("root");
        let mut refs = HashMap::new();
        let body = b.compile_schema(schema, schema, &mut refs)?;
        b.set(root, vec![vec![Elem::Rule(body)]]);
        b.finish().possible()
    }

    /// The same, or an error if it takes no text at all.
    fn possible(self) -> Result<Grammar> {
        let state = self.state();
        if state.lost {
            return Err(Error::Format(TOO_AMBIGUOUS.into()));
        }
        if state.is_dead() {
            return Err(err("no text matches it"));
        }
        Ok(self)
    }

    /// The same, but any text is good until one of `triggers` or of `tokens` comes. The grammar counts from the start of
    /// it on, so its rules have to take it too.
    pub fn lazy(mut self, tokenizer: &Tokenizer, triggers: &[Trigger], tokens: &[u32]) -> Result<Grammar> {
        if triggers.is_empty() && tokens.is_empty() {
            return Err(err("it waits for a trigger and there is none"));
        }
        let mut looks = Vec::new();
        for trigger in triggers {
            looks.push(match trigger {
                Trigger::Text(text) | Trigger::Regex(text) | Trigger::WholeRegex(text) if text.is_empty() => {
                    return Err(err("an empty trigger"));
                }
                Trigger::Text(text) => Look::Word(text.clone().into_bytes()),
                Trigger::Regex(src) => Look::Regex(search::Search::new(src, false)?),
                Trigger::WholeRegex(src) => Look::Regex(search::Search::new(src, true)?),
            });
        }
        // Each character goes through all of them.
        let sizes = looks.iter().map(|look| if let Look::Regex(search) = look { search.size() } else { 0 });
        if sizes.sum::<usize>() > search::MAX_SIZE {
            return Err(err("the regular expressions of the triggers are too large together"));
        }
        let count = tokenizer.vocab_size() as u32;
        if let Some(id) = tokens.iter().find(|&&id| id >= count || tokenizer.is_end(id)) {
            return Err(err(format!("the token {id} cannot be a trigger: the model does not have it, or it ends the text")));
        }
        let control = |id| Some((id, tokenizer.bytes(id, true))).filter(|x| !x.1.is_empty() && tokenizer.bytes(id, false).is_empty());
        let words: Option<Vec<usize>> = looks.iter().map(|look| if let Look::Word(w) = look { Some(w.len()) } else { None }).collect();
        self.lazy = Some(Arc::new(Lazy {
            longest: words.map(|all| all.into_iter().max().unwrap_or(1)),
            looks,
            tokens: tokens.to_vec(),
            control: (0..count).filter_map(control).collect(),
        }));
        Ok(self)
    }

    /// Whether it waits for a trigger.
    pub fn is_lazy(&self) -> bool {
        self.lazy.is_some()
    }

    /// The same, where the characters of the rules can also be those of these tokens, if they are of control.
    pub fn showing(mut self, tokenizer: &Tokenizer, tokens: &[u32]) -> Grammar {
        let control = tokens.iter().filter(|&&id| tokenizer.bytes(id, false).is_empty());
        self.shown = Arc::new(control.map(|&id| (id, tokenizer.bytes(id, true))).collect());
        self
    }

    /// Initial state at the beginning of generation.
    pub fn state(&self) -> GrammarState {
        let mut state = GrammarState {
            grammar: self.clone(),
            states: Vec::new(),
            ids: HashMap::new(),
            stacks: Stacks::new(),
            lost: false,
            kept: 0,
            now: 0,
            waiting: self.lazy.as_ref().map(|lazy| Waiting { searches: lazy.searches().map(search::Search::start).collect(), ..Waiting::default() }),
        };
        state.keep(NONE);
        let first = (0..self.shape.rules[0].len()).map(|alt| (Pos { rule: 0, alt, elem: 0 }, DONE)).collect();
        let first = state.expand(first);
        state.now = state.keep(first);
        state
    }
}

impl Lazy {
    fn searches(&self) -> impl Iterator<Item = &search::Search> {
        self.looks.iter().filter_map(|look| if let Look::Regex(search) = look { Some(search) } else { None })
    }
}

impl Waiting {
    /// Where the grammar starts to count, if what is new in the text has a trigger.
    fn look(&mut self, lazy: &Lazy) -> Option<usize> {
        if lazy.longest.is_none() {
            // A character that is not whole waits for the rest.
            while let Some(rest) = self.text.get(self.read..).filter(|rest| !rest.is_empty()) {
                let next = match std::str::from_utf8(&rest[..rest.len().min(4)]) {
                    Ok(text) => text.chars().next().map(|c| (c, c.len_utf8())),
                    Err(e) if e.valid_up_to() > 0 => {
                        String::from_utf8_lossy(&rest[..e.valid_up_to()]).chars().next().map(|c| (c, c.len_utf8()))
                    }
                    Err(e) => e.error_len().map(|len| ('\u{fffd}', len)),
                };
                let Some((c, len)) = next else { break };
                lazy.searches().zip(&mut self.searches).for_each(|(search, now)| search.read(now, c, len));
                self.read += len;
            }
        }
        let mut searches = self.searches.iter();
        lazy.looks.iter().find_map(|look| match look {
            Look::Word(word) => self.text.windows(word.len()).position(|w| w == word),
            Look::Regex(search) => search.found(searches.next()?),
        })
    }
}

impl GrammarState {
    /// Whether no trigger has come, and any token can: see [`Grammar::lazy`].
    pub fn is_waiting(&self) -> bool {
        self.waiting.is_some()
    }

    /// Whether the current prefix is a complete, valid sentence of the grammar.
    pub fn can_finish(&self) -> bool {
        self.stacks.nodes[self.states[self.now].stacks].done
    }

    /// Whether no continuation is possible.
    pub fn is_dead(&self) -> bool {
        self.now == 0
    }

    /// Whether the text is complete and nothing can follow it.
    pub fn is_over(&self) -> bool {
        !self.is_waiting() && self.can_finish() && self.stacks.nodes[self.states[self.now].stacks].tops.is_empty()
    }

    /// Why no token can come next, when [`Self::allowed_tokens`] has none.
    pub fn stuck(&self) -> &'static str {
        match self.grammar.lazy {
            _ if self.lost => TOO_AMBIGUOUS,
            Some(_) if self.is_dead() => NOT_AFTER,
            _ => NO_TOKEN,
        }
    }

    /// Bitset of every byte accepted as the next byte. A whole token can be accepted by its number too.
    pub fn first_bytes(&self) -> ByteSet {
        self.states[self.now].first
    }

    /// Advances the state by a token, which stands for `bytes`.
    pub fn accept(&mut self, id: u32, bytes: &[u8]) {
        let (lazy, shown) = (self.grammar.lazy.clone(), self.grammar.shown.clone());
        let Some((lazy, mut had)) = lazy.zip(self.waiting.take()) else {
            return self.read(id, shown.get(&id).map_or(bytes, Vec::as_slice));
        };
        let bytes = lazy.control.get(&id).map_or(bytes, Vec::as_slice);
        if lazy.tokens.contains(&id) {
            return self.read(id, bytes);
        }
        had.tokens.push((id, had.text.len()));
        had.text.extend_from_slice(bytes);
        if let Some(start) = had.look(&lazy) {
            let ends = had.tokens.iter().skip(1).map(|x| x.1).chain([had.text.len()]);
            for (&(id, from), to) in had.tokens.iter().zip(ends).filter(|x| x.1 > start) {
                self.read(id, &had.text[from.max(start)..to]);
            }
            return;
        }
        // Only the start of a word can be of use.
        let Some(longest) = lazy.longest else {
            self.waiting = Some(had);
            return;
        };
        let old = (had.text.len() + 1).saturating_sub(longest);
        let gone = had.tokens.partition_point(|x| x.1 <= old).saturating_sub(1);
        let from = had.tokens[gone].1;
        had.tokens.drain(..gone);
        had.tokens.iter_mut().for_each(|x| x.1 -= from);
        had.text.drain(..from);
        self.waiting = Some(had);
    }

    fn read(&mut self, id: u32, bytes: &[u8]) {
        let shape = self.grammar.shape.clone();
        let mut to = if bytes.is_empty() || within(&shape.tokens.named, id) { 0 } else { self.now };
        for &b in bytes {
            to = self.step(to, b);
        }
        let mut all = self.states[to].stacks;
        for Whole { set, left, behind } in self.whole() {
            if let Some(left) = cut(left, bytes).filter(|_| shape.tokens.has(set, id)) {
                let after = self.expand(vec![(Pos { rule: shape.tokens.tails[set], alt: 0, elem: TAIL - left }, behind)]);
                self.stacks.most = self.stacks.made() + MAX_MADE;
                all = self.stacks.union(all, after);
                self.lost |= self.stacks.made() > self.stacks.most;
            }
        }
        self.now = if self.lost { 0 } else { self.keep(all) };
        self.trim();
    }

    /// The tokens that can come next by themselves.
    fn whole(&mut self) -> Vec<Whole> {
        let shape = self.grammar.shape.clone();
        if shape.tokens.sets.is_empty() {
            return Vec::new();
        }
        let tops = self.stacks.nodes[self.states[self.now].stacks].tops.clone();
        let mut all = Vec::new();
        for &(top, under) in tops.iter() {
            let alt = &shape.rules[top.rule][top.alt];
            let next = Pos { elem: top.elem + 1, ..top };
            let one = if let Elem::Token(set) = alt[top.elem] {
                let behind = if next.elem == alt.len() { under } else { self.stacks.push(next, under) };
                Whole { set, left: 0, behind }
            } else if let Ok(set) = shape.tokens.tails.binary_search(&top.rule) {
                Whole { set, left: TAIL - top.elem, behind: under }
            } else {
                continue;
            };
            let end = Pos { rule: shape.tokens.tails[one.set], alt: 0, elem: TAIL };
            if one.behind != NONE && self.expand(vec![(end, one.behind)]) != NONE {
                all.push(one);
            }
        }
        all
    }

    /// Advances the state by a sequence of bytes in place, as if they were of no token that the grammar names.
    pub fn advance(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.now = self.step(self.now, b);
            self.trim();
        }
    }

    /// Which tokens can come next. End tokens can iff [`Self::can_finish`]. Not for while it [waits](Self::is_waiting). Call it always with the
    /// same vocabulary: the masks are kept. None can if it is not possible to know: see [`Self::stuck`].
    pub fn allowed_tokens(&mut self, vocab: &[Vec<u8>], is_end: impl Fn(u32) -> bool) -> &[bool] {
        if self.states[self.now].mask.is_none() {
            let finish = self.can_finish();
            let (shape, shown) = (self.grammar.shape.clone(), self.grammar.shown.clone());
            let whole = self.whole();
            let mut by_id = vec![false; if whole.is_empty() { 0 } else { vocab.len() }];
            for left in 0..=TAIL {
                let sets: Vec<usize> = whole.iter().filter(|x| x.left == left).map(|x| x.set).collect();
                if !sets.is_empty() {
                    let some = shape.tokens.any(sets.into_iter(), vocab.len());
                    by_id.iter_mut().zip(some).zip(vocab).for_each(|((all, one), bytes)| *all |= one && cut(left, bytes).is_some());
                }
            }
            let mut mask = Vec::with_capacity(vocab.len());
            for (id, bytes) in vocab.iter().enumerate() {
                self.trim();
                let id = id as u32;
                mask.push(if is_end(id) {
                    finish
                } else if by_id.get(id as usize) == Some(&true) {
                    true
                } else if within(&shape.tokens.named, id) {
                    false
                } else {
                    let bytes = shown.get(&id).unwrap_or(bytes);
                    let mut at = if bytes.is_empty() { 0 } else { self.now };
                    for &b in bytes {
                        at = self.step(at, b);
                    }
                    at != 0
                });
            }
            if self.lost {
                mask.fill(false);
            }
            self.kept += mask.len();
            self.states[self.now].mask = Some(mask);
        }
        self.states[self.now].mask.as_deref().expect("just made")
    }

    /// Where `byte` leads from the state `from`.
    fn step(&mut self, from: usize, byte: u8) -> usize {
        let State { stacks, first, next, .. } = &self.states[from];
        if !first.contains(byte) {
            return 0;
        }
        if next[byte as usize] != 0 {
            return next[byte as usize] as usize;
        }
        let tops = self.stacks.nodes[*stacks].tops.clone();
        let of = |&(top, under): &(Pos, Set)| match self.grammar.shape.rules[top.rule][top.alt][top.elem] {
            Elem::Byte(set) if set.contains(byte) => Some((Pos { elem: top.elem + 1, ..top }, under)),
            _ => None,
        };
        let work = tops.iter().filter_map(of).collect();
        let set = self.expand(work);
        let to = self.keep(set);
        self.states[from].next[byte as usize] = to as u32;
        to
    }

    /// The stacks with a byte on top, or empty, that come from being at each position with each set under it: what
    /// ends is closed, and what comes next is opened. A rule opens once, with all that can follow it.
    fn expand(&mut self, mut work: Vec<(Pos, Set)>) -> Set {
        let shape = self.grammar.shape.clone();
        let stacks = &mut self.stacks;
        stacks.most = stacks.made() + MAX_MADE;
        let (mut done, mut out) = (false, BTreeMap::new());
        // What follows the rules of each group to open. In a cycle nothing is behind, so all of it is under each rule.
        let mut opened: BTreeMap<usize, Set> = BTreeMap::new();
        // Goes from a position through what can be empty. True if it gets to the end of the rule.
        let mut read = |stacks: &mut Stacks, opened: &mut BTreeMap<usize, Set>, mut pos: Pos, under: Set| {
            let alt = &shape.rules[pos.rule][pos.alt];
            while let Some(elem) = alt.get(pos.elem) {
                match elem {
                    Elem::Byte(_) | Elem::Token(_) => {
                        if *elem != Elem::Byte(ByteSet::empty()) {
                            let all = out.entry(pos).or_insert(NONE);
                            *all = stacks.union(*all, under);
                        }
                        return false;
                    }
                    Elem::Rule(target) => {
                        pos.elem += 1;
                        let group = shape.group[*target];
                        // A rule with nothing left after this one is done: without closing it here, the characters of
                        // a string would pile up.
                        let behind = if pos.elem == alt.len() { under } else { stacks.push(pos, under) };
                        let all = opened.entry(group).or_insert(NONE);
                        *all = stacks.union(*all, behind);
                        if !shape.empty[*target] {
                            return false;
                        }
                    }
                }
            }
            true
        };
        let mut seen = HashSet::new();
        while let Some((pos, under)) = work.pop() {
            if stacks.made() > stacks.most {
                break;
            }
            if seen.insert((pos, under)) && read(stacks, &mut opened, pos, under) {
                done |= stacks.nodes[under].done;
                work.extend(stacks.nodes[under].tops.iter());
            }
        }
        while let Some((group, under)) = opened.pop_first() {
            for &rule in &shape.members[group] {
                for alt in 0..shape.rules[rule].len() {
                    // Who opened it has gone on already if it is empty.
                    read(stacks, &mut opened, Pos { rule, alt, elem: 0 }, under);
                }
            }
            // They open each other with the same behind.
            opened.remove(&group);
        }
        if stacks.made() > stacks.most {
            self.lost = true;
            return NONE;
        }
        stacks.set(done, out.into_iter().filter(|&(_, under)| under != NONE).collect())
    }

    /// The number of the state with these stacks.
    fn keep(&mut self, stacks: Set) -> usize {
        if let Some(&id) = self.ids.get(&stacks) {
            return id;
        }
        let mut first = ByteSet::empty();
        for (top, _) in self.stacks.nodes[stacks].tops.iter() {
            if let Elem::Byte(set) = self.grammar.shape.rules[top.rule][top.alt][top.elem] {
                first.union_with(set);
            }
        }
        self.kept += 1200;
        self.ids.insert(stacks, self.states.len());
        self.states.push(State { stacks, first, next: Box::new([0; 256]), mask: None });
        self.states.len() - 1
    }

    /// Forgets the other states if they take too much. Numbers from before are not valid after it.
    fn trim(&mut self) {
        if self.kept + self.stacks.kept > MAX_KEPT {
            let old = std::mem::replace(&mut self.stacks, Stacks::new());
            let now = self.stacks.copy(&old, self.states[self.now].stacks, &mut HashMap::new());
            self.states.clear();
            self.ids.clear();
            self.kept = 0;
            self.keep(NONE);
            self.now = self.keep(now);
        }
    }
}

// ---------------------------------------------------------------------------
// Grammar builder + JSON / JSON Schema compiler
// ---------------------------------------------------------------------------

struct Builder {
    rules: Vec<Rule>,
    names: HashMap<String, usize>,
    next_id: usize,
    /// Those of [`MAX_SIZE`].
    size: usize,
    tokens: Tokens,
}

impl Builder {
    fn new() -> Builder {
        Builder {
            rules: Vec::new(),
            names: HashMap::new(),
            next_id: 0,
            size: 0,
            tokens: Tokens::default(),
        }
    }

    fn reserve(&mut self, name: &str) -> usize {
        if let Some(&id) = self.names.get(name) {
            return id;
        }
        let id = self.rules.len();
        self.rules.push(Vec::new());
        self.names.insert(name.to_string(), id);
        id
    }

    fn fresh(&mut self, prefix: &str) -> usize {
        self.next_id += 1;
        let name = format!("__{prefix}_{}", self.next_id);
        self.reserve(&name)
    }

    fn set(&mut self, id: usize, rule: Rule) {
        self.rules[id] = rule;
    }

    fn finish(mut self) -> Grammar {
        self.tokens.named = joined(self.tokens.named);
        Grammar { shape: Arc::new(Shape::new(self.rules, self.tokens)), lazy: None, shown: Arc::default() }
    }

    fn literal(&self, s: &str) -> Alt {
        s.as_bytes().iter().map(|&b| Elem::Byte(ByteSet::singleton(b))).collect()
    }

    fn grow(&mut self, by: usize) -> Result<()> {
        self.size += by;
        if self.size > MAX_SIZE { Err(err("too large")) } else { Ok(()) }
    }

    /// `one` from `min` to `max` times, or without end.
    fn repeat(&mut self, mut one: Alt, min: usize, max: Option<usize>) -> Result<Alt> {
        if one.is_empty() || max == Some(0) {
            return Ok(Vec::new());
        }
        // The copies share a rule, so that repetitions of repetitions do not multiply.
        if one.len() > 1 && max.unwrap_or(min + 1) > 1 {
            let id = self.fresh("rep");
            self.set(id, vec![one]);
            one = vec![Elem::Rule(id)];
        }
        self.grow(min.max(max.unwrap_or(0)))?;
        let mut out = one.repeat(min);
        match max {
            None => {
                let more = self.fresh("star");
                one.push(Elem::Rule(more));
                self.set(more, vec![one, Vec::new()]);
                out.push(Elem::Rule(more));
            }
            Some(max) => {
                let mut rest = None;
                for _ in min..max {
                    let id = self.fresh("opt");
                    self.set(id, vec![one.iter().copied().chain(rest).collect(), Vec::new()]);
                    rest = Some(Elem::Rule(id));
                }
                out.extend(rest);
            }
        }
        Ok(out)
    }

    /// One character of these ranges, in UTF-8.
    fn chars(&mut self, ranges: &[(u32, u32)]) -> Alt {
        let (mut ascii, mut alts) = (ByteSet::empty(), Vec::new());
        let mut work = ranges.to_vec();
        while let Some((lo, hi)) = work.pop() {
            // Apart, those of each length, and without the surrogates, which are not characters.
            let ends = [0x7f, 0x7ff, 0xd7ff, 0xdfff, 0xffff];
            if let Some(end) = ends.into_iter().find(|&end| lo <= end && end < hi) {
                work.extend([(lo, end), (end + 1, hi)]);
                continue;
            }
            // Below the first byte that changes, all of them.
            let low = [0x3f, 0xfff, 0x3ffff].into_iter().find(|low| lo > 0x7f && lo & !low != hi & !low && (lo & low != 0 || hi & low != *low));
            if let Some(low) = low {
                let middle = if lo & low != 0 { lo | low } else { (hi & !low) - 1 };
                work.extend([(lo, middle), (middle + 1, hi)]);
                continue;
            }
            // Only surrogates have no character here.
            let (Some(from), Some(to)) = (char::from_u32(lo), char::from_u32(hi)) else { continue };
            let (mut a, mut b) = ([0; 4], [0; 4]);
            let (from, to) = (from.encode_utf8(&mut a).as_bytes(), to.encode_utf8(&mut b).as_bytes());
            if let (&[from], &[to]) = (from, to) {
                ascii.insert_range(from, to);
                continue;
            }
            let of = |(&from, &to): (&u8, &u8)| {
                let mut set = ByteSet::empty();
                set.insert_range(from, to);
                Elem::Byte(set)
            };
            alts.push(from.iter().zip(to).map(of).collect());
        }
        if !ascii.is_empty() {
            alts.push(vec![Elem::Byte(ascii)]);
        }
        if alts.len() == 1 {
            return alts.remove(0);
        }
        let id = self.fresh("chars");
        self.set(id, alts);
        vec![Elem::Rule(id)]
    }

    fn ws_rule(&mut self) -> usize {
        if let Some(&id) = self.names.get("__ws") {
            return id;
        }
        let id = self.reserve("__ws");
        // Optional single space, matching llama.cpp's structured JSON grammar so models cannot
        // get trapped emitting unbounded whitespace.
        self.set(id, vec![vec![Elem::Byte(ByteSet::singleton(b' '))], vec![]]);
        id
    }

    fn digit_set() -> ByteSet {
        let mut s = ByteSet::empty();
        s.insert_range(b'0', b'9');
        s
    }

    fn hex_set() -> ByteSet {
        let mut s = Self::digit_set();
        s.insert_range(b'a', b'f');
        s.insert_range(b'A', b'F');
        s
    }

    fn json_string_rule(&mut self) -> usize {
        if let Some(&id) = self.names.get("__json_string") {
            return id;
        }
        let id = self.reserve("__json_string");
        let chars = self.reserve("__json_chars");
        let char_rule = self.reserve("__json_char");

        let mut plain = ByteSet::empty();
        plain.insert_range(0x20, 0x7E);
        // Remove '"' and '\\'
        let mut excluded = ByteSet::empty();
        excluded.insert(b'"');
        excluded.insert(b'\\');
        let mut ascii = ByteSet::empty();
        for b in 0x20u8..=0x7E {
            if !excluded.contains(b) {
                ascii.insert(b);
            }
        }
        let mut esc = ByteSet::empty();
        for b in *b"\"\\/bfnrt" {
            esc.insert(b);
        }
        let hex = Self::hex_set();
        // Multi-byte UTF-8 sequences (valid UTF-8 outside ASCII).
        let mut c2 = ByteSet::empty();
        c2.insert_range(0xC2, 0xDF);
        let mut c3 = ByteSet::empty();
        c3.insert_range(0xE0, 0xEF);
        let mut c4 = ByteSet::empty();
        c4.insert_range(0xF0, 0xF4);
        let mut cont = ByteSet::empty();
        cont.insert_range(0x80, 0xBF);

        self.set(
            char_rule,
            vec![
                vec![Elem::Byte(ascii)],
                vec![Elem::Byte(ByteSet::singleton(b'\\')), Elem::Byte(esc)],
                vec![
                    Elem::Byte(ByteSet::singleton(b'\\')),
                    Elem::Byte(ByteSet::singleton(b'u')),
                    Elem::Byte(hex),
                    Elem::Byte(hex),
                    Elem::Byte(hex),
                    Elem::Byte(hex),
                ],
                vec![Elem::Byte(c2), Elem::Byte(cont)],
                vec![Elem::Byte(c3), Elem::Byte(cont), Elem::Byte(cont)],
                vec![Elem::Byte(c4), Elem::Byte(cont), Elem::Byte(cont), Elem::Byte(cont)],
            ],
        );
        self.set(chars, vec![vec![Elem::Rule(char_rule), Elem::Rule(chars)], vec![]]);
        self.set(
            id,
            vec![vec![
                Elem::Byte(ByteSet::singleton(b'"')),
                Elem::Rule(chars),
                Elem::Byte(ByteSet::singleton(b'"')),
            ]],
        );
        id
    }

    fn json_integer_rule(&mut self) -> usize {
        if let Some(&id) = self.names.get("__json_int") {
            return id;
        }
        let id = self.reserve("__json_int");
        let digits = self.reserve("__digits");
        let d = Self::digit_set();
        let mut nz = ByteSet::empty();
        nz.insert_range(b'1', b'9');
        self.set(digits, vec![vec![Elem::Byte(d), Elem::Rule(digits)], vec![]]);
        let uint = self.reserve("__json_uint");
        self.set(
            uint,
            vec![
                vec![Elem::Byte(ByteSet::singleton(b'0'))],
                vec![Elem::Byte(nz), Elem::Rule(digits)],
            ],
        );
        self.set(
            id,
            vec![
                vec![Elem::Rule(uint)],
                vec![Elem::Byte(ByteSet::singleton(b'-')), Elem::Rule(uint)],
            ],
        );
        id
    }

    fn json_number_rule(&mut self) -> usize {
        if let Some(&id) = self.names.get("__json_num") {
            return id;
        }
        let id = self.reserve("__json_num");
        let int = self.json_integer_rule();
        let digits = self.names["__digits"];
        let d = Self::digit_set();
        let frac = self.reserve("__json_frac");
        self.set(
            frac,
            vec![
                vec![Elem::Byte(ByteSet::singleton(b'.')), Elem::Byte(d), Elem::Rule(digits)],
                vec![],
            ],
        );
        let mut ee = ByteSet::empty();
        ee.insert(b'e');
        ee.insert(b'E');
        let mut sign = ByteSet::empty();
        sign.insert(b'+');
        sign.insert(b'-');
        let exp = self.reserve("__json_exp");
        self.set(
            exp,
            vec![
                vec![Elem::Byte(ee), Elem::Byte(sign), Elem::Byte(d), Elem::Rule(digits)],
                vec![Elem::Byte(ee), Elem::Byte(d), Elem::Rule(digits)],
                vec![],
            ],
        );
        self.set(id, vec![vec![Elem::Rule(int), Elem::Rule(frac), Elem::Rule(exp)]]);
        id
    }

    fn json_bool_rule(&mut self) -> usize {
        if let Some(&id) = self.names.get("__json_bool") {
            return id;
        }
        let id = self.reserve("__json_bool");
        let t = self.literal("true");
        let f = self.literal("false");
        self.set(id, vec![t, f]);
        id
    }

    fn json_null_rule(&mut self) -> usize {
        if let Some(&id) = self.names.get("__json_null") {
            return id;
        }
        let id = self.reserve("__json_null");
        let n = self.literal("null");
        self.set(id, vec![n]);
        id
    }

    fn json_value_rule(&mut self) -> usize {
        if let Some(&id) = self.names.get("__json_val") {
            return id;
        }
        let id = self.reserve("__json_val");
        let obj = self.json_object_rule();
        let arr = self.json_array_rule(id);
        let s = self.json_string_rule();
        let n = self.json_number_rule();
        let b = self.json_bool_rule();
        let null = self.json_null_rule();
        self.set(
            id,
            vec![
                vec![Elem::Rule(obj)],
                vec![Elem::Rule(arr)],
                vec![Elem::Rule(s)],
                vec![Elem::Rule(n)],
                vec![Elem::Rule(b)],
                vec![Elem::Rule(null)],
            ],
        );
        id
    }

    fn json_array_rule(&mut self, item: usize) -> usize {
        let id = self.fresh("arr");
        let tail = self.fresh("arr_tail");
        let ws = self.ws_rule();
        self.set(
            tail,
            vec![
                vec![
                    Elem::Rule(ws),
                    Elem::Byte(ByteSet::singleton(b',')),
                    Elem::Rule(ws),
                    Elem::Rule(item),
                    Elem::Rule(tail),
                ],
                vec![],
            ],
        );
        self.set(
            id,
            vec![
                vec![
                    Elem::Byte(ByteSet::singleton(b'[')),
                    Elem::Rule(ws),
                    Elem::Byte(ByteSet::singleton(b']')),
                ],
                vec![
                    Elem::Byte(ByteSet::singleton(b'[')),
                    Elem::Rule(ws),
                    Elem::Rule(item),
                    Elem::Rule(tail),
                    Elem::Rule(ws),
                    Elem::Byte(ByteSet::singleton(b']')),
                ],
            ],
        );
        id
    }

    fn json_object_rule(&mut self) -> usize {
        if let Some(&id) = self.names.get("__json_obj") {
            return id;
        }
        let id = self.reserve("__json_obj");
        let val = self.json_value_rule();
        self.build_free_object(id, val);
        id
    }

    fn build_free_object(&mut self, id: usize, val: usize) {
        let pair = self.fresh("pair");
        let tail = self.fresh("obj_tail");
        let ws = self.ws_rule();
        let key = self.json_string_rule();
        self.set(
            pair,
            vec![vec![
                Elem::Rule(key),
                Elem::Rule(ws),
                Elem::Byte(ByteSet::singleton(b':')),
                Elem::Rule(ws),
                Elem::Rule(val),
            ]],
        );
        self.set(
            tail,
            vec![
                vec![
                    Elem::Rule(ws),
                    Elem::Byte(ByteSet::singleton(b',')),
                    Elem::Rule(ws),
                    Elem::Rule(pair),
                    Elem::Rule(tail),
                ],
                vec![],
            ],
        );
        self.set(
            id,
            vec![
                vec![
                    Elem::Byte(ByteSet::singleton(b'{')),
                    Elem::Rule(ws),
                    Elem::Byte(ByteSet::singleton(b'}')),
                ],
                vec![
                    Elem::Byte(ByteSet::singleton(b'{')),
                    Elem::Rule(ws),
                    Elem::Rule(pair),
                    Elem::Rule(tail),
                    Elem::Rule(ws),
                    Elem::Byte(ByteSet::singleton(b'}')),
                ],
            ],
        );
    }

    fn literal_json_rule(&mut self, value: &Json) -> usize {
        let id = self.fresh("const");
        let encoded = serde_json::to_string(value).unwrap_or_else(|_| "null".into());
        let alt = self.literal(&encoded);
        self.set(id, vec![alt]);
        id
    }

    fn compile_schema(
        &mut self,
        root: &Json,
        schema: &Json,
        refs: &mut HashMap<String, usize>,
    ) -> Result<usize> {
        let Some(obj) = schema.as_object() else {
            return match schema {
                Json::Bool(true) => Ok(self.json_value_rule()),
                _ => Err(err("schema must be an object")),
            };
        };
        if let Some(r) = obj.get("$ref").and_then(Json::as_str) {
            if let Some(&id) = refs.get(r) {
                return Ok(id);
            }
            let target = resolve_ref(root, r)
                .ok_or_else(|| err(format!("unresolved $ref {r:?}")))?;
            let id = self.fresh("ref");
            refs.insert(r.to_string(), id);
            let inner = self.compile_schema(root, target, refs)?;
            self.set(id, vec![vec![Elem::Rule(inner)]]);
            return Ok(id);
        }
        if let Some(c) = obj.get("const") {
            return Ok(self.literal_json_rule(c));
        }
        if let Some(Json::Array(items)) = obj.get("enum") {
            if items.is_empty() {
                return Err(err("enum must not be empty"));
            }
            let id = self.fresh("enum");
            let alts = items
                .iter()
                .map(|v| {
                    let encoded = serde_json::to_string(v).unwrap_or_else(|_| "null".into());
                    self.literal(&encoded)
                })
                .collect();
            self.set(id, alts);
            return Ok(id);
        }
        for key in ["anyOf", "oneOf"] {
            if let Some(Json::Array(items)) = obj.get(key) {
                if items.is_empty() {
                    return Err(err(format!("{key} must not be empty")));
                }
                let id = self.fresh(key);
                let mut alts = Vec::with_capacity(items.len());
                for sub in items {
                    let sub_id = self.compile_schema(root, sub, refs)?;
                    alts.push(vec![Elem::Rule(sub_id)]);
                }
                self.set(id, alts);
                return Ok(id);
            }
        }
        match obj.get("type") {
            Some(Json::Array(types)) => {
                if types.is_empty() {
                    return Err(err("type list must not be empty"));
                }
                let id = self.fresh("union");
                let mut alts = Vec::with_capacity(types.len());
                for t in types {
                    let Some(name) = t.as_str() else {
                        return Err(err("type entries must be strings"));
                    };
                    let mut sub = obj.clone();
                    sub.insert("type".into(), Json::String(name.into()));
                    let sub_id = self.compile_schema(root, &Json::Object(sub), refs)?;
                    alts.push(vec![Elem::Rule(sub_id)]);
                }
                self.set(id, alts);
                Ok(id)
            }
            Some(Json::String(kind)) => self.compile_typed(kind, root, obj, refs),
            None => {
                if obj.contains_key("properties") {
                    self.compile_object(root, obj, refs)
                } else if obj.contains_key("items") {
                    self.compile_array(root, obj, refs)
                } else {
                    Ok(self.json_value_rule())
                }
            }
            Some(_) => Err(err("schema type must be a string or list of strings")),
        }
    }

    fn compile_typed(
        &mut self,
        kind: &str,
        root: &Json,
        obj: &Map<String, Json>,
        refs: &mut HashMap<String, usize>,
    ) -> Result<usize> {
        match kind {
            "string" => Ok(self.json_string_rule()),
            "integer" => Ok(self.json_integer_rule()),
            "number" => Ok(self.json_number_rule()),
            "boolean" => Ok(self.json_bool_rule()),
            "null" => Ok(self.json_null_rule()),
            "array" => self.compile_array(root, obj, refs),
            "object" => self.compile_object(root, obj, refs),
            other => Err(err(format!("unsupported schema type {other:?}"))),
        }
    }

    fn compile_array(
        &mut self,
        root: &Json,
        obj: &Map<String, Json>,
        refs: &mut HashMap<String, usize>,
    ) -> Result<usize> {
        let item = match obj.get("items") {
            Some(sub) => self.compile_schema(root, sub, refs)?,
            None => self.json_value_rule(),
        };
        Ok(self.json_array_rule(item))
    }

    fn compile_object(
        &mut self,
        root: &Json,
        obj: &Map<String, Json>,
        refs: &mut HashMap<String, usize>,
    ) -> Result<usize> {
        let Some(Json::Object(props)) = obj.get("properties") else {
            let val = match obj.get("additionalProperties") {
                Some(sub @ Json::Object(_)) => self.compile_schema(root, sub, refs)?,
                Some(Json::Bool(false)) => {
                    let id = self.fresh("empty_obj");
                    let ws = self.ws_rule();
                    self.set(
                        id,
                        vec![vec![
                            Elem::Byte(ByteSet::singleton(b'{')),
                            Elem::Rule(ws),
                            Elem::Byte(ByteSet::singleton(b'}')),
                        ]],
                    );
                    return Ok(id);
                }
                _ => self.json_value_rule(),
            };
            let id = self.fresh("free_obj");
            self.build_free_object(id, val);
            return Ok(id);
        };
        let required: HashSet<&str> = obj
            .get("required")
            .and_then(Json::as_array)
            .map(|a| a.iter().filter_map(Json::as_str).collect())
            .unwrap_or_default();

        let ws = self.ws_rule();
        let mut fields = Vec::with_capacity(props.len());
        for (name, sub) in props {
            let val_rule = self.compile_schema(root, sub, refs)?;
            let field_rule = self.fresh("field");
            let mut alt = self.literal(&serde_json::to_string(name).unwrap());
            alt.push(Elem::Rule(ws));
            alt.push(Elem::Byte(ByteSet::singleton(b':')));
            alt.push(Elem::Rule(ws));
            alt.push(Elem::Rule(val_rule));
            self.set(field_rule, vec![alt]);
            fields.push((field_rule, required.contains(name.as_str())));
        }

        // Build a right-recursive chain tracking whether a comma is needed before the next field.
        // State (index, has_prev):
        //   if fields[index] is required: must emit (comma if has_prev) + field + next(index+1, true)
        //   if optional: either emit it, or skip to next(index+1, has_prev).
        let extra = match obj.get("additionalProperties") {
            Some(Json::Bool(false)) | None => None,
            Some(Json::Bool(true)) => Some(self.json_value_rule()),
            Some(sub @ Json::Object(_)) => Some(self.compile_schema(root, sub, refs)?),
            Some(_) => return Err(err("additionalProperties must be a boolean or schema")),
        };

        let end_false = self.fresh("obj_end_0");
        let end_true = self.fresh("obj_end_1");
        if let Some(extra_val) = extra {
            let extra_pair = self.fresh("extra_pair");
            let key = self.json_string_rule();
            self.set(
                extra_pair,
                vec![vec![
                    Elem::Rule(key),
                    Elem::Rule(ws),
                    Elem::Byte(ByteSet::singleton(b':')),
                    Elem::Rule(ws),
                    Elem::Rule(extra_val),
                ]],
            );
            let more = self.fresh("extra_more");
            self.set(
                more,
                vec![
                    vec![
                        Elem::Rule(ws),
                        Elem::Byte(ByteSet::singleton(b',')),
                        Elem::Rule(ws),
                        Elem::Rule(extra_pair),
                        Elem::Rule(more),
                    ],
                    vec![],
                ],
            );
            self.set(end_false, vec![vec![Elem::Rule(extra_pair), Elem::Rule(more)], vec![]]);
            self.set(end_true, vec![vec![Elem::Rule(more)]]);
        } else {
            self.set(end_false, vec![vec![]]);
            self.set(end_true, vec![vec![]]);
        }

        let mut next = (end_false, end_true);
        for &(field_rule, is_req) in fields.iter().rev() {
            let s_false = self.fresh("obj_s0");
            let s_true = self.fresh("obj_s1");
            let with_no_comma = vec![Elem::Rule(field_rule), Elem::Rule(next.1)];
            let with_comma = vec![
                Elem::Rule(ws),
                Elem::Byte(ByteSet::singleton(b',')),
                Elem::Rule(ws),
                Elem::Rule(field_rule),
                Elem::Rule(next.1),
            ];
            if is_req {
                self.set(s_false, vec![with_no_comma]);
                self.set(s_true, vec![with_comma]);
            } else {
                self.set(s_false, vec![with_no_comma, vec![Elem::Rule(next.0)]]);
                self.set(s_true, vec![with_comma, vec![Elem::Rule(next.1)]]);
            }
            next = (s_false, s_true);
        }

        let id = self.fresh("obj");
        self.set(
            id,
            vec![vec![
                Elem::Byte(ByteSet::singleton(b'{')),
                Elem::Rule(ws),
                Elem::Rule(next.0),
                Elem::Rule(ws),
                Elem::Byte(ByteSet::singleton(b'}')),
            ]],
        );
        Ok(id)
    }
}

fn resolve_ref<'a>(root: &'a Json, ptr: &str) -> Option<&'a Json> {
    let rest = ptr.strip_prefix("#/")?;
    let mut cur = root;
    for part in rest.split('/') {
        let key = part.replace("~1", "/").replace("~0", "~");
        cur = cur.get(&key)?;
    }
    Some(cur)
}

// ---------------------------------------------------------------------------
// GBNF parser
// ---------------------------------------------------------------------------

struct GbnfParser<'a> {
    tokenizer: Option<&'a Tokenizer>,
    text: &'a str,
    /// Its bytes.
    src: &'a [u8],
    pos: usize,
    groups: usize,
    builder: Builder,
}

impl<'a> GbnfParser<'a> {
    fn new(src: &'a str, tokenizer: Option<&'a Tokenizer>) -> GbnfParser<'a> {
        GbnfParser {
            tokenizer,
            text: src,
            src: src.as_bytes(),
            pos: 0,
            groups: 0,
            builder: Builder::new(),
        }
    }

    fn parse(mut self) -> Result<Grammar> {
        // Reserve rule 0 for `root`.
        let root = self.builder.reserve("root");
        let mut defined = BTreeMap::new();
        loop {
            self.skip_ws_and_comments(true);
            if self.pos >= self.src.len() {
                break;
            }
            let name = self.parse_name()?;
            self.skip_ws_and_comments(false);
            if !self.eat(b"::=") {
                return Err(err(format!("expected '::=' after rule {name:?}")));
            }
            self.skip_ws_and_comments(true);
            let alts = self.parse_alts(false)?;
            let id = self.builder.reserve(&name);
            defined.insert(id, name);
            self.builder.set(id, alts);
        }
        if !defined.contains_key(&root) {
            return Err(err("missing 'root' rule"));
        }
        // Check that every referenced rule was defined.
        for (name, &id) in &self.builder.names {
            if self.builder.rules[id].is_empty() && !defined.contains_key(&id) {
                return Err(err(format!("undefined rule {name:?}")));
            }
        }
        let grammar = self.builder.finish();
        if let Some(cycle) = grammar.shape.left_recursion() {
            // The others of the cycle are groups and repetitions.
            let name = cycle.iter().find_map(|id| defined.get(id)).map_or("root", String::as_str);
            return Err(err(format!(
                "rule {name:?} can start with itself (left recursion): write what repeats after it, \
                 as in r ::= \"b\" \"a\"* and not r ::= r \"a\" | \"b\""
            )));
        }
        grammar.possible()
    }

    fn peek(&self) -> Option<u8> {
        self.src.get(self.pos).copied()
    }

    fn eat(&mut self, lit: &[u8]) -> bool {
        if self.src[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            true
        } else {
            false
        }
    }

    fn skip_ws_and_comments(&mut self, newlines: bool) {
        while let Some(b) = self.peek() {
            match b {
                b' ' | b'\t' | b'\r' => self.pos += 1,
                b'\n' if newlines => self.pos += 1,
                b'#' => {
                    while let Some(c) = self.peek() {
                        self.pos += 1;
                        if c == b'\n' {
                            if !newlines {
                                self.pos -= 1;
                            }
                            break;
                        }
                    }
                }
                _ => break,
            }
        }
    }

    fn is_name_char(b: u8) -> bool {
        b.is_ascii_alphanumeric() || b == b'-' || b == b'_'
    }

    fn parse_name(&mut self) -> Result<String> {
        let start = self.pos;
        while let Some(b) = self.peek() {
            if Self::is_name_char(b) {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos == start {
            return Err(err(format!("expected rule name at byte {}", self.pos)));
        }
        Ok(String::from_utf8_lossy(&self.src[start..self.pos]).into_owned())
    }

    fn looks_like_rule_start(&self) -> bool {
        let mut p = self.pos;
        while p < self.src.len() && Self::is_name_char(self.src[p]) {
            p += 1;
        }
        if p == self.pos {
            return false;
        }
        while p < self.src.len() && matches!(self.src[p], b' ' | b'\t') {
            p += 1;
        }
        self.src[p..].starts_with(b"::=")
    }

    /// Inside a group (`nested`) the text goes on in the next line.
    fn parse_alts(&mut self, nested: bool) -> Result<Rule> {
        let mut alts = Vec::new();
        loop {
            alts.push(self.parse_seq(nested)?);
            if !self.eat(b"|") {
                return Ok(alts);
            }
            self.skip_ws_and_comments(true);
        }
    }

    fn parse_seq(&mut self, nested: bool) -> Result<Alt> {
        let mut seq = Vec::new();
        loop {
            self.skip_ws_and_comments(nested);
            match self.peek() {
                None | Some(b'\n' | b'|' | b')') => return Ok(seq),
                _ if self.looks_like_rule_start() => return Ok(seq),
                _ => {}
            }
            let mut atom = self.parse_atom()?;
            loop {
                self.skip_ws_and_comments(nested);
                let (min, max) = match self.peek() {
                    Some(b'*') => (0, None),
                    Some(b'+') => (1, None),
                    Some(b'?') => (0, Some(1)),
                    Some(b'{') => self.parse_times(nested)?,
                    _ => break,
                };
                self.pos += 1;
                atom = self.builder.repeat(atom, min, max)?;
            }
            seq.extend(atom);
        }
    }

    /// `{2}`, `{2,}` or `{2,5}`, up to its `}`.
    fn parse_times(&mut self, nested: bool) -> Result<(usize, Option<usize>)> {
        self.pos += 1;
        self.skip_ws_and_comments(nested);
        let Some(min) = self.parse_number()? else { return Err(err(format!("expected a number at byte {}", self.pos))) };
        self.skip_ws_and_comments(nested);
        let mut max = Some(min);
        if self.eat(b",") {
            self.skip_ws_and_comments(nested);
            max = self.parse_number()?;
            self.skip_ws_and_comments(nested);
        }
        if self.peek() != Some(b'}') {
            return Err(err(format!("expected '}}' at byte {}", self.pos)));
        }
        if max.is_some_and(|max| max < min) {
            return Err(err(format!("the most of a repetition is under the least at byte {}", self.pos)));
        }
        Ok((min, max))
    }

    fn parse_number(&mut self) -> Result<Option<usize>> {
        let digits = self.src[self.pos..].iter().take_while(|b| b.is_ascii_digit()).count();
        let text = &self.text[self.pos..self.pos + digits];
        self.pos += digits;
        match text.parse() {
            _ if digits == 0 => Ok(None),
            Ok(n) if n <= MAX_SIZE => Ok(Some(n)),
            _ => Err(err(format!("too many repetitions: {text}"))),
        }
    }

    fn parse_atom(&mut self) -> Result<Alt> {
        match self.peek() {
            Some(b'"') => self.parse_literal(),
            Some(b'[') => self.parse_char_class(),
            Some(b'.') => {
                self.pos += 1;
                Ok(self.builder.chars(&[(0, LAST_CHAR)]))
            }
            Some(b'<' | b'!') => self.parse_token(),
            Some(b'(') => {
                self.pos += 1;
                self.groups += 1;
                if self.groups > MAX_GROUPS {
                    return Err(err(format!("too many groups one inside another at byte {}", self.pos)));
                }
                let alts = self.parse_alts(true)?;
                self.groups -= 1;
                if self.peek() != Some(b')') {
                    return Err(err(format!("expected ')' at byte {}", self.pos)));
                }
                self.pos += 1;
                let h = self.builder.fresh("grp");
                self.builder.set(h, alts);
                Ok(vec![Elem::Rule(h)])
            }
            Some(b) if Self::is_name_char(b) => {
                let name = self.parse_name()?;
                let id = self.builder.reserve(&name);
                Ok(vec![Elem::Rule(id)])
            }
            other => Err(err(format!("unexpected byte {other:?} at {}", self.pos))),
        }
    }

    /// `<think>` or `<[10,20-29]>`, or one of them after `!`.
    fn parse_token(&mut self) -> Result<Alt> {
        let start = self.pos;
        let not = self.eat(b"!");
        if !self.eat(b"<") {
            return Err(err(format!("expected '<' at byte {}", self.pos)));
        }
        let Some(tokenizer) = self.tokenizer else {
            return Err(err(format!("tokens (<...>) need the tokenizer of a model, at byte {start}")));
        };
        let count = tokenizer.vocab_size() as u32;
        let mut ids = Ids::new();
        if self.eat(b"[") {
            loop {
                let from = self.parse_id(count)?;
                let to = if self.eat(b"-") { self.parse_id(count)? } else { from };
                if to < from {
                    return Err(err(format!("inverted range of tokens at byte {start}")));
                }
                ids.push((from, to));
                if !self.eat(b",") {
                    break;
                }
            }
            if !self.eat(b"]>") {
                return Err(err(format!("expected ']>' at byte {}", self.pos)));
            }
        } else {
            let from = self.pos - 1;
            let Some(len) = self.text[from..].find('>') else {
                return Err(err(format!("expected '>' after byte {from}")));
            };
            self.pos = from + len + 1;
            let name = &self.text[from..self.pos];
            let [id] = tokenizer.encode_raw(name, true)[..] else {
                return Err(err(format!("{name:?} is not one token of the model")));
            };
            ids.push((id, id));
        }
        let tokens = &mut self.builder.tokens;
        if tokens.sets.is_empty() {
            let never = |&id: &u32| tokenizer.is_end(id) || tokenizer.bytes(id, true).first().is_none_or(|&b| b == 0);
            tokens.never = joined((0..count).filter(never).map(|id| (id, id)).chain([(count, u32::MAX)]).collect());
        }
        let ids = joined(ids);
        if !not && ids.iter().all(|&(from, to)| tokens.never.iter().any(|x| x.0 <= from && to <= x.1)) {
            let what = &self.text[start..self.pos];
            return Err(err(format!("{what} ends a text or has none: a grammar ends where its rules do")));
        }
        tokens.named.extend(&ids);
        tokens.sets.push((not, ids));
        let set = tokens.sets.len() - 1;
        let tail = self.builder.fresh("tail");
        let mut rest = ByteSet::empty();
        rest.insert_range(0x80, 0xbf);
        self.builder.set(tail, vec![vec![Elem::Byte(rest); TAIL]]);
        self.builder.tokens.tails.push(tail);
        Ok(vec![Elem::Token(set)])
    }

    /// The number of a token, of `count` that there are.
    fn parse_id(&mut self, count: u32) -> Result<u32> {
        let start = self.pos;
        while self.peek().is_some_and(|b| b.is_ascii_digit()) {
            self.pos += 1;
        }
        let text = &self.text[start..self.pos];
        let id = text.parse().ok().filter(|&id| id < count);
        id.ok_or_else(|| err(format!("{text:?} is not the number of a token of the model, at byte {start}")))
    }

    /// A character, or a `\\` and what follows.
    fn parse_char(&mut self) -> Result<char> {
        let rest = &self.text[self.pos..];
        let mut chars = rest.chars();
        let (c, next) = (chars.next(), chars.next());
        let Some(c) = c else { return Err(err("unterminated text or character class")) };
        self.pos += c.len_utf8();
        if c != '\\' {
            return Ok(c);
        }
        let Some(c) = next else { return Err(err("unterminated escape")) };
        self.pos += c.len_utf8();
        let digits = match c {
            'n' => return Ok('\n'),
            'r' => return Ok('\r'),
            't' => return Ok('\t'),
            'x' => 2,
            'u' => 4,
            'U' => 8,
            c if c.is_ascii_alphanumeric() => return Err(err(format!("unknown escape \\{c}"))),
            c => return Ok(c),
        };
        let hex = rest.get(2..2 + digits).filter(|hex| hex.bytes().all(|b| b.is_ascii_hexdigit()));
        let Some(c) = hex.and_then(|hex| u32::from_str_radix(hex, 16).ok()).and_then(char::from_u32) else {
            return Err(err(format!("\\{c} needs the {digits} hexadecimal digits of a character")));
        };
        self.pos += digits;
        Ok(c)
    }

    fn parse_literal(&mut self) -> Result<Alt> {
        self.pos += 1; // opening '"'
        let mut text = String::new();
        while !self.eat(b"\"") {
            text.push(self.parse_char()?);
        }
        Ok(self.builder.literal(&text))
    }

    fn parse_char_class(&mut self) -> Result<Alt> {
        self.pos += 1; // opening '['
        let negate = self.eat(b"^");
        let mut ranges = Vec::new();
        while ranges.is_empty() || !self.eat(b"]") {
            let lo = self.parse_char()? as u32;
            let mut hi = lo;
            if self.peek() == Some(b'-') && self.src.get(self.pos + 1).is_some_and(|&n| n != b']') {
                self.pos += 1;
                hi = self.parse_char()? as u32;
            }
            if hi < lo {
                return Err(err("inverted character range"));
            }
            ranges.push((lo, hi));
        }
        Ok(self.builder.chars(&if negate { regex::others(ranges) } else { ranges }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn matches(g: &Grammar, text: &str) -> bool {
        let mut st = g.state();
        st.advance(text.as_bytes());
        st.can_finish()
    }

    #[test]
    fn gbnf_basic_and_quantifiers() {
        let g = Grammar::gbnf(
            r#"
            root ::= ("yes" | "no") " " [0-9]+ ("\n")?
            "#,
        )
        .unwrap();
        assert!(matches(&g, "yes 42"));
        assert!(matches(&g, "no 0\n"));
        assert!(!matches(&g, "maybe 1"));
        assert!(!matches(&g, "yes "));
        assert!(!matches(&g, "yes 42 extra"));
        assert!(Grammar::gbnf("a ::= \"x\"").is_err());
        assert!(Grammar::gbnf("root ::= missing").is_err());
        // Nothing matches these.
        assert!(Grammar::gbnf("root ::= root \"a\" | root \"b\"").is_err());
        assert!(Grammar::gbnf("root ::= a\na ::= root").is_err());
        assert!(Grammar::json_schema(&json!({"enum": []})).is_err());
    }

    #[test]
    fn gbnf_repetitions_lines_and_any_character() {
        for (src, yes, no) in [
            (r#"root ::= "a"{3}"#, vec!["aaa"], vec!["aa", "aaaa"]),
            (r#"root ::= "ab"{1,3} "c""#, vec!["abc", "abababc"], vec!["c", "ababababc", "abbc"]),
            (r#"root ::= [ab]{ 2 , }"#, vec!["ab", "babab"], vec!["", "a"]),
            (r#"root ::= "a"{0} "b"{0,2}"#, vec!["", "b", "bb"], vec!["a", "bbb"]),
            // One after another repeats all that was before.
            (r#"root ::= "a"{2}*"#, vec!["", "aa", "aaaa"], vec!["a", "aaa"]),
            (r#"root ::= "a"+?"#, vec!["", "a", "aa"], vec!["b"]),
            (r#"root ::= ("a" | "b"{2}){2}"#, vec!["aa", "abb", "bbbb"], vec!["ab", "a"]),
            ("root ::= .{2}", vec!["ñ\n", "€😀"], vec!["a", "abc"]),
            ("root ::=\r\n  \"a\" (\n  \"b\" # one\n  | x\n  \"d\"\n  *\n)? \"e\"\nx ::= \"c\"", vec!["ae", "abe", "acdde"], vec!["abde", "a"]),
        ] {
            let g = Grammar::gbnf(src).unwrap_or_else(|e| panic!("{src}: {e}"));
            assert!(yes.iter().all(|text| matches(&g, text)), "{src}");
            assert!(no.iter().all(|text| !matches(&g, text)), "{src}");
        }
        for (src, why) in [
            (r#"root ::= "a"{"#, "a number"), (r#"root ::= "a"{,2}"#, "a number"), (r#"root ::= "a"{2"#, "'}'"), (r#"root ::= "a"{3,2}"#, "under the least"),
            (r#"root ::= "a"{99999999999999999999}"#, "too many"), (r#"root ::= ("a"{90000} "b"){90000}"#, "too large"), ("root ::= <think>", "tokens"),
            (r#"root ::= *"#, "unexpected"), ("root ::= \"a\"\n*", "rule name"), (r#"root ::= root{2} "a" | "b""#, "itself"),
        ] {
            let got = Grammar::gbnf(src).unwrap_err().to_string();
            assert!(got.contains(why), "{src}: {got}");
        }
        assert!(Grammar::gbnf(&format!("root ::= {}", "(".repeat(100_000))).unwrap_err().to_string().contains("too many groups"));
    }

    /// Texts and classes are of characters, as in llama.cpp, and not of bytes.
    #[test]
    fn gbnf_reads_characters() {
        let takes = |src: &str, text: &str| matches(&Grammar::gbnf(src).unwrap(), text);
        assert!(takes("root ::= [á-ú]+", "áñú") && !takes("root ::= [á-ú]+", "ā"));
        assert!(takes(r#"root ::= [^"\n]"#, "€") && !takes(r#"root ::= [^"\n]"#, "\"") && !takes("root ::= [^ñ]", "ñ"));
        assert!(takes(r#"root ::= "\xf1\u20ac\U0001F600" [\x41-\u00ff\-]"#, "ñ€😀é") && takes(r"root ::= []\]a]+", "]a"));
        // Half a character is not one.
        let mut st = Grammar::gbnf("root ::= [^a]").unwrap().state();
        st.advance(&[0xc3]);
        assert!(!st.can_finish() && !st.is_dead());
        for src in [r#"root ::= "\q""#, r#"root ::= "\u12""#, r#"root ::= "\ud800""#, "root ::= [a", "root ::= \"a", "root ::= [b-a]", "root ::= [", "root ::= \"\\"] {
            assert!(Grammar::gbnf(src).is_err(), "{src}");
        }
    }

    #[test]
    fn characters_of_a_range() {
        let ends = [0, 1, 0x40, 0x7f, 0x80, 0xbf, 0xc0, 0x7ff, 0x800, 0xfff, 0x1000, 0x1234, 0xd7ff, 0xd800, 0xdfff, 0xe000, 0xffff, 0x10000, 0x12345, 0x3ffff, 0x40000, LAST_CHAR];
        for lo in ends {
            for hi in ends.into_iter().filter(|&hi| hi >= lo && !(lo >= 0xd800 && hi <= 0xdfff)) {
                let mut b = Builder::new();
                let root = b.reserve("root");
                let alt = b.chars(&[(lo, hi)]);
                b.set(root, vec![alt]);
                let g = b.finish();
                let near = ends.into_iter().flat_map(|c| [c.saturating_sub(1), c, c + 1]).chain((0..60).map(|i| i * 18_517));
                for c in near.filter_map(char::from_u32) {
                    assert_eq!(matches(&g, &c.to_string()), (lo..=hi).contains(&(c as u32)), "{c:?} in {lo:x}-{hi:x}");
                }
            }
        }
    }

    #[test]
    fn choices() {
        let g = Grammar::choice(&["sí", "no", "no sé"]).unwrap();
        assert!(["sí", "no", "no sé"].iter().all(|text| matches(&g, text)));
        assert!(["", "s", "no s", "sí "].iter().all(|text| !matches(&g, text)));
        assert!(Grammar::choice(&[]).is_err());
    }

    #[test]
    fn recursion_that_reads_nothing_or_much() {
        let g = Grammar::gbnf(r#"root ::= ("a"?)* "b""#).unwrap();
        assert!(matches(&g, "b") && matches(&g, "aaab") && !matches(&g, "aa"));
        // The rule comes back through others that end with it.
        let g = Grammar::gbnf("root ::= y \"z\"\ny ::= \"a\" w | \"b\"\nw ::= root").unwrap();
        assert!(matches(&g, "bz") && matches(&g, "aabzzz") && !matches(&g, "aabzz"));

        let g = Grammar::json_object();
        let long = "ñx".repeat(5000);
        assert!(matches(&g, &format!(r#"{{"{long}": ["{long}", "{long}"]}}"#)));
        assert!(matches(&g, &format!(r#"{{"a": [{}1]}}"#, "1, ".repeat(5000))));
        assert!(matches(&g, &format!(r#"{{"a": {}1{}}}"#, "[".repeat(30), "]".repeat(30))));
    }

    #[test]
    fn left_recursion_is_refused() {
        for (src, name) in [
            (r#"root ::= root "a" | "b""#, "root"),
            ("root ::= \"x\" list\nlist ::= list \",\" [0-9] | [0-9]", "list"),
            // Through others, a group, what may be empty and a repetition.
            ("root ::= y \"z\"\ny ::= root | \"b\"", "root"),
            (r#"root ::= (root "a" | "b")"#, "root"),
            (r#"root ::= "c"? root "a" | "b""#, "root"),
            (r#"root ::= (root "a")* "b""#, "root"),
            // One more turn could read more, although it can also read nothing.
            (r#"root ::= root "a"? | "b""#, "root"),
        ] {
            let why = Grammar::gbnf(src).unwrap_err().to_string();
            assert!(why.contains(&format!("{name:?} can start with itself")), "{src}: {why}");
        }
        for (src, text) in [
            // Recursion elsewhere, turns that add nothing, and a rule that nobody uses.
            (r#"root ::= "a" root | "b""#, "aab"),
            (r#"root ::= "(" root ")" root | "" "#, "(())()"),
            (r#"root ::= root | "b""#, "b"),
            (r#"root ::= (("a"?)* "c"?)* "b""#, "aacab"),
            ("root ::= \"b\"\nother ::= other \"a\" | \"b\"", "b"),
        ] {
            assert!(matches(&Grammar::gbnf(src).unwrap(), text), "{src}");
        }
        // A long chain takes no time and no stack.
        let mut chain: String = (0..50_000).map(|i| format!("r{i} ::= r{} \"a\"? | \"b\"\n", i + 1)).collect();
        chain += "r50000 ::= \"c\"\n";
        assert!(Grammar::gbnf(&format!("root ::= \"x\" r0\n{chain}")).is_ok());
        assert!(Grammar::gbnf(&format!("root ::= \"x\" r0\n{}", chain.replace("\"c\"", "r0 \"c\""))).is_err());
    }

    /// Whatever grammar is taken, it takes the texts that its rules make, and no others.
    #[test]
    fn small_grammars_take_all_their_texts() {
        const LONG: usize = 6;
        let texts: Vec<String> = (0..=LONG).flat_map(|n| (0..1 << n).map(move |k| (0..n).map(|i| if k >> i & 1 == 0 { 'a' } else { 'b' }).collect())).collect();
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut random = |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 20) % n
        };
        let (mut taken, mut refused) = (0, 0);
        for _ in 0..3000 {
            let mut src = String::new();
            for name in ["root", "x", "y"] {
                let alts: Vec<String> = (0..1 + random(3)).map(|_| {
                    let items = random(4);
                    let item = |_| format!("{}{}", ["\"a\"", "\"b\"", "root", "x", "y"][random(5) as usize], ["", "", "", "?", "*"][random(5) as usize]);
                    (0..items).map(item).collect::<Vec<_>>().join(" ")
                }).collect();
                src += &format!("{name} ::= {}\n", alts.join(" | "));
            }
            let g = match Grammar::gbnf(&src) {
                Ok(g) => g,
                Err(e) => {
                    refused += usize::from(e.to_string().contains("itself"));
                    continue;
                }
            };
            taken += 1;
            // The texts of each rule, from those of the others until nothing is new.
            let mut made = vec![HashSet::<String>::new(); g.shape.rules.len()];
            loop {
                let before: usize = made.iter().map(HashSet::len).sum();
                for (id, rule) in g.shape.rules.iter().enumerate() {
                    for alt in rule {
                        let mut all = HashSet::from([String::new()]);
                        for elem in alt {
                            let next: HashSet<String> = match elem {
                                Elem::Byte(set) => ["a", "b"].iter().filter(|c| set.contains(c.as_bytes()[0])).map(|c| c.to_string()).collect(),
                                Elem::Rule(target) => made[*target].clone(),
                                Elem::Token(_) => unreachable!("not in these"),
                            };
                            all = all.iter().flat_map(|a| next.iter().map(move |b| format!("{a}{b}"))).filter(|t| t.len() <= LONG).collect();
                        }
                        made[id].extend(all);
                    }
                }
                if made.iter().map(HashSet::len).sum::<usize>() == before {
                    break;
                }
            }
            for text in &texts {
                assert_eq!(matches(&g, text), made[0].contains(text), "{text:?} in\n{src}");
            }
            // The same when it forgets what it had at each byte.
            for text in texts.iter().filter(|text| text.len() == LONG) {
                let mut st = g.state();
                for i in 0..LONG {
                    st.kept = MAX_KEPT;
                    st.advance(&text.as_bytes()[i..=i]);
                    assert_eq!(st.can_finish(), made[0].contains(&text[..=i]), "{text:?} in\n{src}");
                }
            }
        }
        assert!(taken > 500 && refused > 500, "{taken} taken, {refused} refused");
    }

    #[test]
    fn ambiguous_grammars() {
        // Each text can be read in more ways than there could be one by one.
        for src in [
            "root ::= y? \"a\" | \"b\" \"b\" | y\nx ::= y? y* root |\ny ::= \"a\" \"a\"* | \"a\" root? x?",
            r#"root ::= "a" root root | "a" root | "a""#,
            r#"root ::= ("a"* "a"*)* "b"?"#,
        ] {
            let g = Grammar::gbnf(src).unwrap();
            assert!(matches(&g, &"a".repeat(300)), "{src}");
            assert!(!matches(&g, &format!("{}c", "a".repeat(300))), "{src}");
        }
        // Past the limit it says so, and does not end the text as if it were complete.
        let mut st = Grammar::gbnf(r#"root ::= "a" root root | "a" root | "a""#).unwrap().state();
        st.advance("a".repeat(900).as_bytes());
        assert!(st.can_finish());
        st.advance("a".repeat(200).as_bytes());
        assert!(!st.can_finish());
        assert_eq!(st.allowed_tokens(&[b"a".to_vec(), Vec::new()], |id| id == 1), [false, false]);
        assert_eq!(st.stuck(), TOO_AMBIGUOUS);
        // Before any text, without running out of stack.
        let chain: String = (0..50_000).map(|i| format!("r{i} ::= r{} \"a\" | r{} | \"b\"\n", i + 1, i + 1)).collect();
        let why = Grammar::gbnf(&format!("root ::= r0\n{chain}r50000 ::= \"c\"\n")).unwrap_err().to_string();
        assert!(why.contains(TOO_AMBIGUOUS), "{why}");
    }

    #[test]
    fn masks_agree_with_going_byte_by_byte() {
        let words = ["\"", "a", "\": ", "\": \"b", "{", "{\"", "}", "\"}", "}}", "]", ", ", ", \"", "[1", "1", "ñ", "\\", "n", "\n", ""];
        let vocab: Vec<Vec<u8>> = words.iter().map(|w| w.as_bytes().to_vec()).collect();
        for full in [false, true] {
            let mut st = Grammar::json_object().state();
            for word in ["{\"", "a", "a", "\": ", "{\"", "ñ", "\": \"b", "\\", "n", "\"}", ", \"", "a", "\": ", "[1", "]", "}"] {
                let want: Vec<bool> = (vocab.iter())
                    .map(|bytes| {
                        let mut to = st.clone();
                        to.advance(bytes);
                        !bytes.is_empty() && !to.is_dead()
                    })
                    .collect();
                assert_eq!(st.allowed_tokens(&vocab, |_| false), want, "before {word:?}");
                assert!(want[words.iter().position(|w| *w == word).unwrap()], "{word:?}");
                if full {
                    // Starting again on the way changes nothing.
                    st.kept = MAX_KEPT + 1;
                }
                st.advance(word.as_bytes());
            }
            assert!(st.can_finish());
        }
    }

    #[test]
    fn json_object_accepts_valid_and_rejects_invalid() {
        let g = Grammar::json_object();
        for ok in [
            "{}",
            r#"{"a": 1, "b": [true, false, null, -3.14e+2, "hi\n\"ñ\""]}"#,
            r#"{"nested": {"x": []}}"#,
        ] {
            assert!(matches(&g, ok), "{ok}");
        }
        for bad in ["[]", "123", r#"{"a": }"#, r#"{"a": 1,}"#, "hello"] {
            assert!(!matches(&g, bad), "{bad}");
        }
    }

    #[test]
    fn json_schema_enforces_types_required_enum_and_refs() {
        let schema = json!({
            "type": "object",
            "$defs": {
                "tag": {"type": "string", "enum": ["a", "b"]}
            },
            "properties": {
                "name": {"type": "string"},
                "age": {"type": "integer"},
                "tags": {"type": "array", "items": {"$ref": "#/$defs/tag"}},
                "note": {"type": ["string", "null"]}
            },
            "required": ["name", "age"],
            "additionalProperties": false
        });
        let g = Grammar::json_schema(&schema).unwrap();
        assert!(matches(&g, r#"{"name": "Ada", "age": 36}"#));
        assert!(matches(&g, r#"{"name": "Ada", "age": 36, "tags": ["a", "b"], "note": null}"#));
        assert!(!matches(&g, r#"{"name": "Ada"}"#));
        assert!(!matches(&g, r#"{"name": "Ada", "age": 36.5}"#));
        assert!(!matches(&g, r#"{"name": "Ada", "age": 36, "tags": ["c"]}"#));
        assert!(!matches(&g, r#"{"name": "Ada", "age": 36, "extra": 1}"#));
    }

    #[test]
    fn incremental_token_mask_forces_valid_generation() {
        let schema = json!({
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"],
            "additionalProperties": false
        });
        let g = Grammar::json_schema(&schema).unwrap();
        let vocab: Vec<Vec<u8>> = (0u8..=127).map(|b| vec![b]).collect();
        let mut st = g.state();
        for ch in r#"{"ok":true}"#.bytes() {
            let mask = st.allowed_tokens(&vocab, |_| false);
            assert!(mask[ch as usize], "expected byte {:?}", ch as char);
            assert!(!mask[b'z' as usize]);
            st.advance(&[ch]);
        }
        assert!(st.can_finish());
        let mask = st.allowed_tokens(&vocab, |id| id == 0);
        assert!(mask[0]);
    }
}
