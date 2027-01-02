//! How long a model can think: see [`Thinking`].

use inferllm_base::Tokenizer;
use inferllm_base::tokenizer::Edges;
use std::sync::Arc;

/// What a model thinks between: a token that only those that use it have, the rest of the start, and the ends. The first
/// end is the one that is written, and the others are what follows a thought that has none. `<think>` is for the rest.
const MARKS: [(&str, &str, &[&str]); 5] = [
    ("<think>", "", &["</think>"]),
    ("[THINK]", "", &["[/THINK]", "[TOOL_CALLS]"]),
    ("<|channel>", "thought", &["<channel|>", "<|tool_call>"]),
    ("<|START_THINKING|>", "", &["<|END_THINKING|>", "<|START_TEXT|>", "<|START_RESPONSE|>", "<|START_ACTION|>"]),
    ("<|channel|>", "analysis<|message|>", &["<|end|>"]),
];

/// Ends what a model writes between `<think>` and `</think>`, or its own [marks](Thinking::marks), when it has so many
/// tokens, as llama.cpp does: from then on, the next tokens are a message, if there is one, and `</think>`. Each
/// `<think>` counts from zero. It goes in [`Sampler::thinking`](crate::Sampler::thinking).
#[derive(Clone, Debug)]
pub struct Thinking {
    budget: usize,
    start: Vec<u32>,
    ends: Vec<Vec<u32>>,
    /// The message and the first of `ends`.
    last: Vec<u32>,
    edges: Arc<Edges>,
    state: State,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum State {
    /// It does not think.
    Out,
    /// The tokens that it still has.
    In(usize),
    /// It has none, but a character is not whole.
    Half,
    /// It writes `last`, and this many of its tokens are there.
    Ending(usize),
}

impl Thinking {
    pub fn new(tokenizer: &Tokenizer, budget: usize, message: &str) -> Thinking {
        let (start, ends) = Thinking::marks(tokenizer);
        let ends: Vec<_> = ends.iter().map(|end| tokenizer.encode_raw(end, true)).collect();
        let mut last = tokenizer.encode_raw(message, true);
        last.extend(&ends[0]);
        let edges = tokenizer.edges.get_or_init(|| {
            let mut edges = Edges::default();
            for id in 0..tokenizer.vocab_size() as u32 {
                let bytes = tokenizer.bytes(id, false);
                match std::str::from_utf8(&bytes) {
                    Ok(text) if !text.is_empty() && text.trim().is_empty() => drop(edges.blanks.insert(id)),
                    Err(_) if !is_whole(&bytes) => drop(edges.halves.insert(id)),
                    _ => {}
                }
            }
            edges.into()
        });
        Thinking { budget, start: tokenizer.encode_raw(&start, true), ends, last, edges: edges.clone(), state: State::Out }
    }

    /// What the model of `tokenizer` starts to think with, and what can end it, first the one that this writes.
    pub fn marks(tokenizer: &Tokenizer) -> (String, &'static [&'static str]) {
        let has = |mark: &str| matches!(tokenizer.encode_raw(mark, true)[..], [id] if tokenizer.token(id) == mark);
        let (mark, rest, ends) = MARKS.iter().find(|(mark, ..)| has(mark)).unwrap_or(&MARKS[0]);
        (format!("{mark}{rest}"), ends)
    }

    fn begin(&self, used: usize) -> State {
        match self.budget.saturating_sub(used) {
            0 => State::Ending(0),
            left => State::In(left),
        }
    }

    /// The token that has to come after `text`, if there is only one. It has to be called for each token that comes
    /// after the first `prompt` ones. `ruled`: a grammar says already what comes, and it does not go on with the
    /// thinking that the prompt starts.
    pub(crate) fn next(&mut self, text: &[u32], prompt: usize, ruled: bool) -> Option<u32> {
        self.state = if text.len() <= prompt {
            let rest = text.iter().rposition(|id| !self.edges.blanks.contains(id)).map_or(0, |i| i + 1);
            if !ruled && text[..rest].ends_with(&self.start) { self.begin(text.len() - rest) } else { State::Out }
        } else {
            // Nothing goes after half a character but the rest of it.
            let half = text.last().is_some_and(|id| self.edges.halves.contains(id));
            match self.state {
                State::Out if text.ends_with(&self.start) => self.begin(0),
                State::Out => State::Out,
                _ if self.ends.iter().any(|end| text.ends_with(end)) => State::Out,
                State::In(1) | State::Half if half => State::Half,
                State::In(1) | State::Half => State::Ending(0),
                State::In(left) => State::In(left - 1),
                // The grammar may have not let it come.
                State::Ending(at) => State::Ending(at + usize::from(text.last() == self.last.get(at))),
            }
        };
        match self.state {
            State::Ending(at) => self.last.get(at).copied(),
            _ => None,
        }
    }
}

/// Whether the last character of `bytes` is not cut.
fn is_whole(bytes: &[u8]) -> bool {
    let Some(at) = bytes.iter().rposition(|b| b & 0xC0 != 0x80) else { return bytes.is_empty() };
    let long = match bytes[at] {
        0xF0.. => 4,
        0xE0.. => 3,
        0xC0.. => 2,
        _ => 1,
    };
    bytes.len() - at >= long
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_budget() {
        // 1 starts, 2 ends, 3 is blank, 4 is half a character, 8 and 9 are the message.
        let new = |budget| Thinking {
            budget,
            start: vec![1],
            ends: vec![vec![2], vec![10]],
            last: vec![8, 9, 2],
            edges: Edges { blanks: [3].into(), halves: [4].into() }.into(),
            state: State::Out,
        };
        // Writes `wanted` one after another, but where it is told what comes.
        let run = |budget, prompt: &[u32], wanted: &[u32], ruled| {
            let (mut thinking, mut text) = (new(budget), prompt.to_vec());
            for &id in wanted {
                let id = thinking.next(&text, prompt.len(), ruled).unwrap_or(id);
                text.push(id);
            }
            text.split_off(prompt.len())
        };
        assert_eq!(run(2, &[7, 1], &[5, 5, 5, 5, 5, 6], false), [5, 5, 8, 9, 2, 6]);
        // The blanks of the prompt count.
        assert_eq!(run(2, &[1, 3], &[5, 5, 5, 5, 6], false), [5, 8, 9, 2, 6]);
        assert_eq!(run(0, &[1, 3], &[5, 5, 5, 6], false), [8, 9, 2, 6]);
        // It ends by itself, and thinks again.
        assert_eq!(run(2, &[7], &[5, 5, 5, 1, 5, 2, 5, 5, 1, 5, 5, 0, 0, 0, 6], false), [5, 5, 5, 1, 5, 2, 5, 5, 1, 5, 5, 8, 9, 2, 6]);
        // It ends with something else.
        assert_eq!(run(2, &[1], &[5, 10, 5, 5, 5], false), [5, 10, 5, 5, 5]);
        // Characters are whole.
        assert_eq!(run(1, &[1], &[4, 4, 5, 5, 5, 5, 6], false), [4, 4, 5, 8, 9, 2, 6]);
        // Not thinking.
        assert_eq!(run(0, &[1, 3, 2, 3], &[5, 5], false), [5, 5]);
        assert_eq!(run(0, &[1], &[5, 5], true), [5, 5]);
        // The same one for another text.
        let mut thinking = new(0);
        for _ in 0..2 {
            assert_eq!(thinking.next(&[1], 1, false), Some(8));
            assert_eq!(thinking.next(&[1, 8], 1, false), Some(9));
        }
        // A grammar that does not take it: it tries again.
        assert_eq!(thinking.next(&[1, 8, 5], 1, false), Some(9));
        for (bytes, whole) in [("ñ".as_bytes(), true), (b"a\xc3", false), (b"\xe2\x82", false), (b"\x82\xac", false), (b"", true), (b"a", true)] {
            assert_eq!(is_whole(bytes), whole, "{bytes:?}");
        }
    }
}
