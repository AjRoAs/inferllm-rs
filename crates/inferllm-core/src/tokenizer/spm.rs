//! SentencePiece's BPE (`tokenizer.ggml.model = llama`: LLaMA 2, Mistral, Gemma) as llama.cpp runs
//! it: from single characters, always join the neighbours that make the token of highest score.

use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap};

/// Stands for a space inside tokens.
pub const SPACE: &str = "\u{2581}";

struct Symbol {
    start: usize,
    /// Length in bytes; 0 once joined to the one before.
    len: usize,
    prev: Option<usize>,
    next: Option<usize>,
}

/// Two neighbours that together make a token.
struct Pair {
    score: f32,
    left: usize,
    right: usize,
    len: usize,
}

impl Ord for Pair {
    fn cmp(&self, o: &Pair) -> Ordering {
        // The highest score first, the leftmost among equals.
        (self.score.total_cmp(&o.score)).then(Reverse(self.left).cmp(&Reverse(o.left)))
    }
}
impl PartialOrd for Pair {
    fn partial_cmp(&self, o: &Pair) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl PartialEq for Pair {
    fn eq(&self, o: &Pair) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for Pair {}

struct Merger<'a> {
    text: &'a str,
    ids: &'a HashMap<String, u32>,
    scores: &'a [f32],
    symbols: Vec<Symbol>,
    queue: BinaryHeap<Pair>,
}

impl<'a> Merger<'a> {
    fn piece(&self, i: usize) -> &'a str {
        let s = &self.symbols[i];
        &self.text[s.start..s.start + s.len]
    }

    fn offer(&mut self, left: Option<usize>, right: Option<usize>) {
        let (Some(left), Some(right)) = (left, right) else {
            return;
        };
        let start = self.symbols[left].start;
        let len = self.symbols[left].len + self.symbols[right].len;
        let text = &self.text[start..start + len];
        if let Some(&id) = self.ids.get(text) {
            let score = self.scores[id as usize];
            self.queue.push(Pair {
                score,
                left,
                right,
                len,
            });
        }
    }

    fn merge(&mut self) {
        for i in 1..self.symbols.len() {
            self.offer(Some(i - 1), Some(i));
        }
        while let Some(p) = self.queue.pop() {
            let (l, r) = (self.symbols[p.left].len, self.symbols[p.right].len);
            // One of the two has been joined to another since.
            if l == 0 || r == 0 || l + r != p.len {
                continue;
            }
            let next = self.symbols[p.right].next;
            self.symbols[p.right].len = 0;
            self.symbols[p.left].len = p.len;
            self.symbols[p.left].next = next;
            if let Some(n) = next {
                self.symbols[n].prev = Some(p.left);
            }
            self.offer(self.symbols[p.left].prev, Some(p.left));
            self.offer(Some(p.left), next);
        }
    }
}

/// Appends the ids of `text`, whose spaces are already [`SPACE`]. `byte` gives the token of a byte
/// that no other token covers.
pub fn encode(
    text: &str,
    ids: &HashMap<String, u32>,
    scores: &[f32],
    byte: impl Fn(u8) -> Option<u32>,
    out: &mut Vec<u32>,
) {
    if text.is_empty() {
        return;
    }
    let count = text.chars().count();
    let symbols = text
        .char_indices()
        .enumerate()
        .map(|(i, (start, c))| Symbol {
            start,
            len: c.len_utf8(),
            prev: i.checked_sub(1),
            next: (i + 1 < count).then_some(i + 1),
        });
    let mut m = Merger {
        text,
        ids,
        scores,
        symbols: symbols.collect(),
        queue: BinaryHeap::new(),
    };
    m.merge();
    let mut at = Some(0);
    while let Some(i) = at {
        // Joined texts are tokens; only single characters can be missing from the vocabulary.
        let piece = m.piece(i);
        match ids.get(piece) {
            Some(&id) => out.push(id),
            None => out.extend(piece.bytes().filter_map(&byte)),
        }
        at = m.symbols[i].next;
    }
}

/// The byte that a token like `<0x0A>` stands for.
pub fn byte_of(token: &str) -> Option<u8> {
    let hex = token.strip_prefix("<0x")?.strip_suffix('>')?;
    (hex.len() == 2)
        .then(|| u8::from_str_radix(hex, 16).ok())
        .flatten()
}
