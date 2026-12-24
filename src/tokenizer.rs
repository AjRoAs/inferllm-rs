//! Byte-level BPE tokenizer read from a GGUF file (`tokenizer.ggml.model = gpt2`), as llama.cpp
//! runs it: special tokens first, then the pre-tokenizer split, then merges by rank.

use crate::source::Metadata;
use forja::io::gguf::{Gguf, Value};
use std::collections::HashMap;
use unicode_properties::{GeneralCategoryGroup, UnicodeGeneralCategory};

/// Token types of GGUF's `tokenizer.ggml.token_type`.
const UNKNOWN: i32 = 2;
const CONTROL: i32 = 3;
const USER_DEFINED: i32 = 4;

/// How text is cut into words before merging: llama.cpp's `tokenizer.ggml.pre`.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Split {
    /// `qwen2`: numbers one digit at a time.
    Qwen2,
    /// `llama3` / `llama-bpe`: numbers in groups of up to three digits.
    Llama3,
}

pub struct Tokenizer {
    tokens: Vec<String>,
    types: Vec<i32>,
    ids: HashMap<String, u32>,
    ranks: HashMap<(String, String), usize>,
    /// Special tokens matched in raw text, longest first.
    special: Vec<u32>,
    split: Split,
    pub bos: Option<u32>,
    pub eos: Option<u32>,
    /// Whether [`Tokenizer::encode`] puts `bos` first.
    pub add_bos: bool,
    byte_char: [char; 256],
    char_byte: HashMap<char, u8>,
}

fn err(m: impl std::fmt::Display) -> forja::Error {
    forja::Error::Format(format!("tokenizer: {m}"))
}

/// GPT-2's map from bytes to printable characters.
fn byte_chars() -> [char; 256] {
    let printable = |b: u32| {
        (0x21..=0x7e).contains(&b) || (0xa1..=0xac).contains(&b) || (0xae..=0xff).contains(&b)
    };
    let mut out = ['\0'; 256];
    let mut next = 256;
    for b in 0..256u32 {
        out[b as usize] = if printable(b) {
            char::from_u32(b).unwrap()
        } else {
            next += 1;
            char::from_u32(next - 1).unwrap()
        };
    }
    out
}

impl Tokenizer {
    pub fn from_gguf(g: &Gguf) -> forja::Result<Tokenizer> {
        Tokenizer::from_metadata(&g.metadata)
    }

    /// From the metadata of a GGUF file, or what [`crate::Source`] makes like it.
    pub fn from_metadata(g: &Metadata) -> forja::Result<Tokenizer> {
        let model = g
            .get("tokenizer.ggml.model")
            .and_then(Value::as_str)
            .unwrap_or("");
        if model != "gpt2" {
            return Err(err(format!(
                "model {model:?} is not supported, only gpt2 (byte-level BPE)"
            )));
        }
        let pre = g
            .get("tokenizer.ggml.pre")
            .and_then(Value::as_str)
            .unwrap_or("default");
        let split = match pre {
            "qwen2" | "deepseek-r1-qwen" => Split::Qwen2,
            "llama3" | "llama-bpe" | "llama-v3" | "smaug-bpe" => Split::Llama3,
            other => return Err(err(format!("pre-tokenizer {other:?} is not supported"))),
        };
        let strings = |key: &str| -> forja::Result<Vec<String>> {
            let a = g
                .get(key)
                .and_then(Value::as_array)
                .ok_or_else(|| err(format!("no {key}")))?;
            a.iter()
                .map(|v| {
                    v.as_str()
                        .map(str::to_string)
                        .ok_or_else(|| err(format!("{key} is not strings")))
                })
                .collect()
        };
        let tokens = strings("tokenizer.ggml.tokens")?;
        let types: Vec<i32> = match g.get("tokenizer.ggml.token_type").and_then(Value::as_array) {
            Some(a) => a.iter().map(|v| v.as_i64().unwrap_or(1) as i32).collect(),
            None => vec![1; tokens.len()],
        };
        let mut ranks = HashMap::new();
        for (rank, m) in strings("tokenizer.ggml.merges")?.into_iter().enumerate() {
            let (a, b) = m
                .split_once(' ')
                .ok_or_else(|| err(format!("merge {m:?}")))?;
            ranks.insert((a.to_string(), b.to_string()), rank);
        }
        let ids: HashMap<String, u32> = tokens
            .iter()
            .enumerate()
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();
        let mut special: Vec<u32> = (0..tokens.len() as u32)
            .filter(|&i| {
                matches!(types[i as usize], UNKNOWN | CONTROL | USER_DEFINED)
                    && !tokens[i as usize].is_empty()
            })
            .collect();
        special.sort_by_key(|&i| std::cmp::Reverse(tokens[i as usize].len()));
        let id = |key: &str| g.get(key).and_then(Value::as_u64).map(|v| v as u32);
        let byte_char = byte_chars();
        Ok(Tokenizer {
            special,
            split,
            bos: id("tokenizer.ggml.bos_token_id"),
            eos: id("tokenizer.ggml.eos_token_id"),
            // llama.cpp's default when the file does not say: LLaMA 3 starts with its BOS token.
            add_bos: g
                .get("tokenizer.ggml.add_bos_token")
                .and_then(Value::as_bool)
                .unwrap_or(split == Split::Llama3),
            char_byte: byte_char
                .iter()
                .enumerate()
                .map(|(b, &c)| (c, b as u8))
                .collect(),
            byte_char,
            tokens,
            types,
            ids,
            ranks,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }
    pub fn token(&self, id: u32) -> &str {
        &self.tokens[id as usize]
    }
    /// Whether generating this token ends the text: the end-of-sequence token or another control
    /// token marked as an end, such as `<|im_end|>` or `<|endoftext|>`.
    pub fn is_end(&self, id: u32) -> bool {
        Some(id) == self.eos
            || (self.types[id as usize] == CONTROL
                && matches!(
                    self.token(id),
                    "<|endoftext|>" | "<|im_end|>" | "<|eot_id|>" | "<|eom_id|>" | "<|end_of_text|>"
                ))
    }

    /// Token ids of `text`. With `parse_special`, control tokens written in the text become their
    /// ids; user-defined tokens always do, as in llama.cpp.
    /// The model's BOS token comes first when the file asks for it.
    pub fn encode(&self, text: &str, parse_special: bool) -> Vec<u32> {
        let bos = self.bos.filter(|_| self.add_bos);
        bos.into_iter()
            .chain(self.encode_raw(text, parse_special))
            .collect()
    }

    /// [`Tokenizer::encode`] without the BOS token, for text that continues other text.
    pub fn encode_raw(&self, text: &str, parse_special: bool) -> Vec<u32> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            // The earliest special token, the longest one where several start at the same place.
            let mut found: Option<(usize, u32)> = None;
            for &id in &self.special {
                if !parse_special && self.types[id as usize] != USER_DEFINED {
                    continue;
                }
                if let Some(p) = rest.find(self.token(id))
                    && found.is_none_or(|(q, _)| p < q)
                {
                    found = Some((p, id));
                }
            }
            let (plain, special) = match found {
                Some((p, id)) => (&rest[..p], Some(id)),
                None => (rest, None),
            };
            for word in words(plain, self.split) {
                self.bpe(word, &mut out);
            }
            match special {
                Some(id) => {
                    out.push(id);
                    rest = &rest[plain.len() + self.token(id).len()..];
                }
                None => break,
            }
        }
        out
    }
}

/// The pre-tokenizer: llama.cpp's hand-written version of the regex
/// `'s|'t|'re|'ve|'m|'ll|'d|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,n}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
/// with contractions in any case, `n` 1 for `qwen2` and 3 for `llama3`.
fn words(text: &str, split: Split) -> Vec<&str> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let at = |i: usize| chars.get(i).map(|c| c.1);
    let letter = |c: Option<char>| {
        c.is_some_and(|c| c.general_category_group() == GeneralCategoryGroup::Letter)
    };
    let number = |c: Option<char>| {
        c.is_some_and(|c| c.general_category_group() == GeneralCategoryGroup::Number)
    };
    let space = |c: Option<char>| c.is_some_and(char::is_whitespace);
    let newline = |c: Option<char>| matches!(c, Some('\r' | '\n'));
    let max_digits = if split == Split::Qwen2 { 1 } else { 3 };
    let mut words = Vec::new();
    let mut i = 0;
    while i < n {
        let start = i;
        let c = at(i);
        let lower = |k: usize| at(i + k).map(|c| c.to_ascii_lowercase());
        // Contractions.
        if c == Some('\'') {
            let len = match (lower(1), lower(2)) {
                (Some('r'), Some('e')) | (Some('v'), Some('e')) | (Some('l'), Some('l')) => 3,
                (Some('s' | 't' | 'm' | 'd'), _) => 2,
                _ => 0,
            };
            if len > 0 {
                i += len;
            }
        }
        if i == start {
            if letter(c) || (!newline(c) && !letter(c) && !number(c) && letter(at(i + 1))) {
                i += 1;
                while letter(at(i)) {
                    i += 1;
                }
            } else if number(c) {
                while i < start + max_digits && number(at(i)) {
                    i += 1;
                }
            } else {
                let skip = (c == Some(' ')) as usize;
                let other = |c: Option<char>| c.is_some() && !space(c) && !letter(c) && !number(c);
                if other(at(i + skip)) {
                    i += skip;
                    while other(at(i)) {
                        i += 1;
                    }
                    while newline(at(i)) {
                        i += 1;
                    }
                } else {
                    // Whitespace: the run up to its last line break if it has one; else the
                    // run minus its last character when text follows it; else all of it.
                    let mut end = i;
                    let mut last_newline = None;
                    while space(at(end)) {
                        if newline(at(end)) {
                            last_newline = Some(end);
                        }
                        end += 1;
                    }
                    i = match last_newline {
                        Some(p) => p + 1,
                        None if end < n && end - i > 1 => end - 1,
                        None => end,
                    };
                }
            }
        }
        let (a, b) = (chars[start].0, chars.get(i).map_or(text.len(), |c| c.0));
        words.push(&text[a..b]);
    }
    words
}

impl Tokenizer {
    /// Merges one word and appends its ids.
    fn bpe(&self, word: &str, out: &mut Vec<u32>) {
        let mapped: String = word.bytes().map(|b| self.byte_char[b as usize]).collect();
        // LLaMA 3 takes a word that is in the vocabulary as it is, without merging.
        if self.split == Split::Llama3
            && let Some(&id) = self.ids.get(&mapped)
        {
            out.push(id);
            return;
        }
        let mut parts: Vec<String> = mapped.chars().map(String::from).collect();
        loop {
            let best = (0..parts.len().saturating_sub(1))
                .filter_map(|i| {
                    self.ranks
                        .get(&(parts[i].clone(), parts[i + 1].clone()))
                        .map(|&r| (r, i))
                })
                .min();
            let Some((_, i)) = best else { break };
            let right = parts.remove(i + 1);
            parts[i].push_str(&right);
        }
        for p in parts {
            match self.ids.get(&p) {
                Some(&id) => out.push(id),
                // A piece outside the vocabulary falls back to one token per byte.
                None => out.extend(
                    p.chars()
                        .filter_map(|c| self.ids.get(&c.to_string()).copied()),
                ),
            }
        }
    }

    /// The bytes a token stands for. Control tokens give nothing unless `special`.
    pub fn bytes(&self, id: u32, special: bool) -> Vec<u8> {
        let text = self.token(id);
        match self.types[id as usize] {
            CONTROL | UNKNOWN => {
                if special {
                    text.as_bytes().to_vec()
                } else {
                    Vec::new()
                }
            }
            USER_DEFINED => text.as_bytes().to_vec(),
            _ => text
                .chars()
                .filter_map(|c| self.char_byte.get(&c).copied())
                .collect(),
        }
    }

    /// The text of a list of tokens. Bytes that are not valid UTF-8 become U+FFFD.
    pub fn decode(&self, ids: &[u32], special: bool) -> String {
        let bytes: Vec<u8> = ids.iter().flat_map(|&id| self.bytes(id, special)).collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Written by scripts/gen_split_cases.py: llama.cpp's regexes run by Python's `regex`.
    const CASES: &[(Split, &str, &[&str])] = &[
        (
            Split::Qwen2,
            "Hello world's end, I'M here; they'LL see",
            &[
                "Hello", " world", "'s", " end", ",", " I", "'M", " here", ";", " they", "'LL",
                " see",
            ],
        ),
        (
            Split::Qwen2,
            "1234567 numbers 3.14159 and 2026-12-22",
            &[
                "1", "2", "3", "4", "5", "6", "7", " numbers", " ", "3", ".", "1", "4", "1", "5",
                "9", " and", " ", "2", "0", "2", "6", "-", "1", "2", "-", "2", "2",
            ],
        ),
        (
            Split::Qwen2,
            "  leading spaces\n\n  and   inner   gaps  ",
            &[
                " ", " leading", " spaces", "\n\n", " ", " and", "  ", " inner", "  ", " gaps",
                "  ",
            ],
        ),
        (
            Split::Qwen2,
            "tabs\tand\r\nwindows\r\n\r\nlines \n",
            &[
                "tabs", "\tand", "\r\n", "windows", "\r\n\r\n", "lines", " \n",
            ],
        ),
        (
            Split::Qwen2,
            "¿Qué tal? ¡Ñandú! café naïve",
            &["¿Qué", " tal", "?", " ¡", "Ñandú", "!", " café", " naïve"],
        ),
        (
            Split::Qwen2,
            "日本語のテキスト、句読点。",
            &["日本語のテキスト", "、句読点", "。"],
        ),
        (
            Split::Qwen2,
            "emoji 🦀🔥 mixed!!! ... ---",
            &["emoji", " 🦀🔥", " mixed", "!!!", " ...", " ---"],
        ),
        (
            Split::Qwen2,
            "a\n\n\nb \t\n c",
            &["a", "\n\n\n", "b", " \t\n", " c"],
        ),
        (
            Split::Qwen2,
            "x'y 'tis 'Re 'vE",
            &["x", "'y", " '", "tis", " '", "Re", " '", "vE"],
        ),
        (
            Split::Qwen2,
            "Ⅻ ½ ٣ numbers",
            &["Ⅻ", " ", "½", " ", "٣", " numbers"],
        ),
        (Split::Qwen2, "   ", &["   "]),
        (
            Split::Qwen2,
            "trailing space ",
            &["trailing", " space", " "],
        ),
        (
            Split::Llama3,
            "Hello world's end, I'M here; they'LL see",
            &[
                "Hello", " world", "'s", " end", ",", " I", "'M", " here", ";", " they", "'LL",
                " see",
            ],
        ),
        (
            Split::Llama3,
            "1234567 numbers 3.14159 and 2026-12-22",
            &[
                "123", "456", "7", " numbers", " ", "3", ".", "141", "59", " and", " ", "202", "6",
                "-", "12", "-", "22",
            ],
        ),
        (
            Split::Llama3,
            "  leading spaces\n\n  and   inner   gaps  ",
            &[
                " ", " leading", " spaces", "\n\n", " ", " and", "  ", " inner", "  ", " gaps",
                "  ",
            ],
        ),
        (
            Split::Llama3,
            "tabs\tand\r\nwindows\r\n\r\nlines \n",
            &[
                "tabs", "\tand", "\r\n", "windows", "\r\n\r\n", "lines", " \n",
            ],
        ),
        (
            Split::Llama3,
            "¿Qué tal? ¡Ñandú! café naïve",
            &["¿Qué", " tal", "?", " ¡", "Ñandú", "!", " café", " naïve"],
        ),
        (
            Split::Llama3,
            "日本語のテキスト、句読点。",
            &["日本語のテキスト", "、句読点", "。"],
        ),
        (
            Split::Llama3,
            "emoji 🦀🔥 mixed!!! ... ---",
            &["emoji", " 🦀🔥", " mixed", "!!!", " ...", " ---"],
        ),
        (
            Split::Llama3,
            "a\n\n\nb \t\n c",
            &["a", "\n\n\n", "b", " \t\n", " c"],
        ),
        (
            Split::Llama3,
            "x'y 'tis 'Re 'vE",
            &["x", "'y", " '", "tis", " '", "Re", " '", "vE"],
        ),
        (
            Split::Llama3,
            "Ⅻ ½ ٣ numbers",
            &["Ⅻ", " ", "½", " ", "٣", " numbers"],
        ),
        (Split::Llama3, "   ", &["   "]),
        (
            Split::Llama3,
            "trailing space ",
            &["trailing", " space", " "],
        ),
    ];

    #[test]
    fn pre_tokenizer_splits_as_the_regex() {
        for &(split, text, want) in CASES {
            assert_eq!(words(text, split), want, "{split:?} {text:?}");
        }
    }

    #[test]
    fn byte_map_is_gpt2s() {
        let m = byte_chars();
        assert_eq!(
            (
                m[b'A' as usize],
                m[b' ' as usize],
                m[b'\n' as usize],
                m[0xad]
            ),
            ('A', 'Ġ', 'Ċ', 'Ń')
        );
        let distinct: std::collections::HashSet<char> = m.iter().copied().collect();
        assert_eq!(distinct.len(), 256);
    }
}
