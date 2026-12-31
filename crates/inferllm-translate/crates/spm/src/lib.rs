//! SentencePiece models: text to pieces and back, with the same result as Google's library.
//!
//! [`Spm::from_bytes`] reads a `.model`/`.spm` file; [`Spm::new`] takes pieces that come from
//! elsewhere, such as the `tokenizer.ggml.*` arrays of a GGUF file. Unigram and BPE models are
//! supported, with byte fallback; the word and char types, and sampling, are not.

mod normalize;
mod proto;

pub use normalize::{Charsmap, Normalizer};

use std::collections::{BinaryHeap, HashMap};

/// The character that stands for a space inside pieces.
pub const SPACE: char = '\u{2581}';

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(pub(crate) String);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "sentencepiece model: {}", self.0)
    }
}

impl std::error::Error for Error {}

/// The numbers are those of the file format, which GGUF shares.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Normal = 1,
    Unknown = 2,
    Control = 3,
    UserDefined = 4,
    Unused = 5,
    Byte = 6,
}

impl Kind {
    pub fn from_number(n: u64) -> Option<Kind> {
        Some(match n {
            1 => Kind::Normal,
            2 => Kind::Unknown,
            3 => Kind::Control,
            4 => Kind::UserDefined,
            5 => Kind::Unused,
            6 => Kind::Byte,
            _ => return None,
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Piece {
    pub text: String,
    pub score: f32,
    pub kind: Kind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Algorithm {
    /// The segmentation with the highest sum of scores (T5, Marian, MADLAD).
    Unigram,
    /// Merges the pair with the highest score first (LLaMA 2, Mistral, Gemma).
    Bpe,
}

/// One piece of an encoded text. `text` is the normalized text that it covers, which for an
/// unknown piece is not the text of the piece `id`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Token {
    pub id: u32,
    pub text: String,
}

pub struct Spm {
    pieces: Vec<Piece>,
    algorithm: Algorithm,
    normalizer: Normalizer,
    ids: HashMap<String, u32>,
    trie: Trie,
    unknown: u32,
    /// Ids of `<0x00>` to `<0xFF>`, if the model has them all.
    bytes: Option<Vec<u32>>,
    min_score: f32,
    max_score: f32,
}

impl Spm {
    /// Reads a serialized `ModelProto`.
    pub fn from_bytes(bytes: &[u8]) -> Result<Spm, Error> {
        let model = proto::read(bytes)?;
        Spm::new(model.pieces, model.algorithm, model.normalizer)
    }

    pub fn new(pieces: Vec<Piece>, algorithm: Algorithm, mut normalizer: Normalizer) -> Result<Spm, Error> {
        let unknown = pieces.iter().position(|p| p.kind == Kind::Unknown);
        let unknown = unknown.ok_or_else(|| Error("no unknown piece".into()))? as u32;
        let mut ids = HashMap::with_capacity(pieces.len());
        let mut trie = Trie::default();
        let mut symbols = Vec::new();
        let (mut min_score, mut max_score) = (f32::MAX, f32::MIN);
        for (id, p) in pieces.iter().enumerate() {
            if p.text.is_empty() {
                return Err(Error(format!("piece {id} is empty")));
            }
            if ids.insert(p.text.clone(), id as u32).is_some() {
                return Err(Error(format!("piece {:?} appears twice", p.text)));
            }
            match p.kind {
                Kind::Normal => {
                    if p.score.is_nan() {
                        return Err(Error(format!("piece {id} has no score")));
                    }
                    min_score = min_score.min(p.score);
                    max_score = max_score.max(p.score);
                }
                Kind::UserDefined => symbols.push(p.text.clone()),
                _ => {}
            }
            if matches!(p.kind, Kind::Normal | Kind::UserDefined | Kind::Unused) {
                trie.insert(p.text.as_bytes(), id as u32);
            }
        }
        let bytes = (0..256)
            .map(|b| ids.get(&format!("<0x{b:02X}>")).copied())
            .map(|id| id.filter(|&i| pieces[i as usize].kind == Kind::Byte))
            .collect();
        normalizer.set_symbols(symbols);
        Ok(Spm { pieces, algorithm, normalizer, ids, trie, unknown, bytes, min_score, max_score })
    }

    pub fn len(&self) -> usize {
        self.pieces.len()
    }
    pub fn is_empty(&self) -> bool {
        self.pieces.is_empty()
    }
    pub fn piece(&self, id: u32) -> Option<&Piece> {
        self.pieces.get(id as usize)
    }
    pub fn id(&self, piece: &str) -> Option<u32> {
        self.ids.get(piece).copied()
    }
    pub fn unknown(&self) -> u32 {
        self.unknown
    }

    /// The text as the model sees it, with [`SPACE`] for the spaces.
    pub fn normalize(&self, text: &str) -> String {
        self.normalizer.normalize(text)
    }

    /// The pieces of `text`. No control pieces are added, and none are recognized in the text.
    pub fn encode(&self, text: &str) -> Vec<Token> {
        let text = self.normalize(text);
        let spans = match self.algorithm {
            Algorithm::Unigram => self.unigram(&text),
            Algorithm::Bpe => self.bpe(&text),
        };
        let mut out: Vec<Token> = Vec::with_capacity(spans.len());
        let mut after_unknown = false;
        for (start, end, id) in spans {
            let surface = &text[start..end];
            let unknown = id == self.unknown;
            match &self.bytes {
                Some(bytes) if unknown => out.extend(surface.bytes().map(|b| {
                    let id = bytes[b as usize];
                    Token { id, text: self.pieces[id as usize].text.clone() }
                })),
                // A run of unknown characters is one piece.
                _ if unknown && after_unknown => out.last_mut().unwrap().text.push_str(surface),
                _ => out.push(Token { id, text: surface.to_string() }),
            }
            after_unknown = unknown;
        }
        out
    }

    pub fn encode_ids(&self, text: &str) -> Vec<u32> {
        self.encode(text).into_iter().map(|t| t.id).collect()
    }

    /// The text of a sequence of pieces. Control pieces are left out and an unknown one is ` ⁇ `.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes: Vec<u8> = Vec::new();
        let mut start = true;
        for p in ids.iter().filter_map(|&id| self.piece(id)) {
            match p.kind {
                Kind::Control => continue,
                Kind::Unknown => bytes.extend_from_slice(" \u{2047} ".as_bytes()),
                Kind::Byte => {
                    let hex = p.text.get(3..5).and_then(|h| u8::from_str_radix(h, 16).ok());
                    bytes.extend(hex);
                }
                _ => {
                    // The space that the normalizer puts before the first word.
                    let skip = start && self.normalizer.strips_first_space();
                    let text = if skip { p.text.strip_prefix(SPACE).unwrap_or(&p.text) } else { &p.text };
                    bytes.extend_from_slice(text.replace(SPACE, " ").as_bytes());
                    // Models that remove extra spaces drop every leading one.
                    if text.is_empty() && self.normalizer.remove_extra_spaces {
                        continue;
                    }
                }
            }
            start = false;
        }
        // One replacement character per wrong byte; `from_utf8_lossy` joins some.
        let chunks = bytes.utf8_chunks();
        chunks.flat_map(|c| c.valid().chars().chain(c.invalid().iter().map(|_| '\u{fffd}'))).collect()
    }

    /// `(start, end, id)` of every piece of the best segmentation.
    fn unigram(&self, text: &str) -> Vec<(usize, usize, u32)> {
        #[derive(Clone, Copy)]
        struct Best {
            score: f32,
            start: usize,
            id: u32,
        }
        let unknown_score = self.min_score - 10.0;
        let bytes = text.as_bytes();
        let mut best: Vec<Option<Best>> = vec![None; bytes.len() + 1];
        best[0] = Some(Best { score: 0.0, start: 0, id: 0 });
        for (start, c) in text.char_indices() {
            // Every character boundary is reachable, if only through unknown pieces.
            let so_far = best[start].unwrap().score;
            let mut offer = |end: usize, id: u32, score: f32| {
                let score = so_far + score;
                if best[end].is_none_or(|b| score > b.score) {
                    best[end] = Some(Best { score, start, id });
                }
            };
            let mut single = false;
            for (len, id) in self.trie.prefixes(&bytes[start..]) {
                let p = &self.pieces[id as usize];
                let score = match p.kind {
                    Kind::Unused => continue,
                    // User-defined pieces always win.
                    Kind::UserDefined => len as f32 * self.max_score - 0.1,
                    _ => p.score,
                };
                offer(start + len, id, score);
                single |= len == c.len_utf8();
            }
            if !single {
                offer(start + c.len_utf8(), self.unknown, unknown_score);
            }
        }
        let mut out = Vec::new();
        let mut end = bytes.len();
        while end > 0 {
            let b = best[end].unwrap();
            out.push((b.start, end, b.id));
            end = b.start;
        }
        out.reverse();
        out
    }

    fn bpe(&self, text: &str) -> Vec<(usize, usize, u32)> {
        struct Symbol {
            start: usize,
            end: usize,
            prev: Option<usize>,
            next: Option<usize>,
            /// A user-defined piece, never merged.
            frozen: bool,
        }
        struct Pair {
            score: f32,
            left: usize,
            right: usize,
            /// Of the merged text: a pair whose parts have changed since is out of date.
            len: usize,
        }
        impl Ord for Pair {
            fn cmp(&self, o: &Pair) -> std::cmp::Ordering {
                self.score.total_cmp(&o.score).then(o.left.cmp(&self.left))
            }
        }
        impl PartialOrd for Pair {
            fn partial_cmp(&self, o: &Pair) -> Option<std::cmp::Ordering> {
                Some(self.cmp(o))
            }
        }
        impl PartialEq for Pair {
            fn eq(&self, o: &Pair) -> bool {
                self.cmp(o).is_eq()
            }
        }
        impl Eq for Pair {}

        let mut symbols: Vec<Symbol> = Vec::new();
        let mut at = 0;
        while at < text.len() {
            let symbol = self.normalizer.symbol_at(&text[at..]);
            let len = symbol.unwrap_or_else(|| text[at..].chars().next().unwrap().len_utf8());
            let i = symbols.len();
            let prev = i.checked_sub(1);
            symbols.push(Symbol { start: at, end: at + len, prev, next: Some(i + 1), frozen: symbol.is_some() });
            at += len;
        }
        if let Some(last) = symbols.last_mut() {
            last.next = None;
        }

        // How to split an unused piece again, by its text.
        let mut splits: HashMap<&str, (&str, &str)> = HashMap::new();
        let mut agenda = BinaryHeap::new();
        let mut offer = |symbols: &[Symbol], agenda: &mut BinaryHeap<Pair>, l: Option<usize>, r: Option<usize>| {
            let (Some(left), Some(right)) = (l, r) else { return };
            let (a, b) = (&symbols[left], &symbols[right]);
            if a.frozen || b.frozen {
                return;
            }
            let merged = &text[a.start..b.end];
            let Some(&id) = self.ids.get(merged) else { return };
            let p = &self.pieces[id as usize];
            if !matches!(p.kind, Kind::Normal | Kind::UserDefined | Kind::Unused) {
                return;
            }
            agenda.push(Pair { score: p.score, left, right, len: merged.len() });
            if p.kind == Kind::Unused {
                splits.insert(merged, (&text[a.start..a.end], &text[b.start..b.end]));
            }
        };
        for i in 1..symbols.len() {
            offer(&symbols, &mut agenda, Some(i - 1), Some(i));
        }
        while let Some(p) = agenda.pop() {
            let (l, r) = (&symbols[p.left], &symbols[p.right]);
            let (left_len, right_len) = (l.end - l.start, r.end - r.start);
            if left_len == 0 || right_len == 0 || left_len + right_len != p.len {
                continue;
            }
            let (end, next) = (r.end, r.next);
            symbols[p.left].end = end;
            symbols[p.left].next = next;
            symbols[p.right].start = end;
            if let Some(n) = next {
                symbols[n].prev = Some(p.left);
            }
            offer(&symbols, &mut agenda, symbols[p.left].prev, Some(p.left));
            offer(&symbols, &mut agenda, Some(p.left), next);
        }

        let mut out = Vec::new();
        let mut at = (!symbols.is_empty()).then_some(0);
        while let Some(i) = at {
            let s = &symbols[i];
            // Unused pieces go back to the parts they were merged from.
            let mut stack = vec![(s.start, s.end)];
            while let Some((start, end)) = stack.pop() {
                let piece = &text[start..end];
                let id = self.ids.get(piece).copied().unwrap_or(self.unknown);
                match splits.get(piece) {
                    Some((left, _)) if self.pieces[id as usize].kind == Kind::Unused => {
                        stack.push((start + left.len(), end));
                        stack.push((start, start + left.len()));
                    }
                    _ => out.push((start, end, id)),
                }
            }
            at = s.next;
        }
        out
    }
}

/// Byte trie over the pieces.
#[derive(Default)]
struct Trie {
    next: HashMap<(u32, u8), u32>,
    /// The piece that ends at each node, the root being node 0.
    ids: Vec<Option<u32>>,
}

impl Trie {
    fn insert(&mut self, key: &[u8], id: u32) {
        if self.ids.is_empty() {
            self.ids.push(None);
        }
        let mut node = 0;
        for &b in key {
            node = *self.next.entry((node, b)).or_insert_with(|| {
                self.ids.push(None);
                self.ids.len() as u32 - 1
            });
        }
        self.ids[node as usize] = Some(id);
    }

    /// Length and id of every piece that `text` starts with, shortest first.
    fn prefixes<'a>(&'a self, text: &'a [u8]) -> impl Iterator<Item = (usize, u32)> + 'a {
        let mut node = 0;
        text.iter()
            .enumerate()
            .map_while(move |(i, &b)| {
                node = *self.next.get(&(node, b))?;
                Some((i + 1, self.ids[node as usize]))
            })
            .filter_map(|(len, id)| Some((len, id?)))
    }
}
