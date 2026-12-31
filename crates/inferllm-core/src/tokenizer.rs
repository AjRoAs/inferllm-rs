//! Tokenizers read from a GGUF file, as llama.cpp runs them. Special tokens come out first; the
//! text between them goes through byte-level BPE (`tokenizer.ggml.model = gpt2`: the pre-tokenizer
//! split, then merges by rank) or SentencePiece ([`spm`], `tokenizer.ggml.model = llama`).

mod spm;

pub(crate) use spm::byte_of;

use crate::source::Metadata;
use forja::io::gguf::{Gguf, Value};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use unicode_properties::{GeneralCategory, GeneralCategoryGroup, UnicodeGeneralCategory};

/// Token types of GGUF's `tokenizer.ggml.token_type`.
const UNKNOWN: i32 = 2;
const CONTROL: i32 = 3;
const USER_DEFINED: i32 = 4;
const BYTE: i32 = 6;

/// Tokens that end a text whatever the file says, as in llama.cpp.
const ENDS: [&str; 14] = [
    "<|eot_id|>",
    "<|im_end|>",
    "<|end|>",
    "<end_of_turn>",
    "<|endoftext|>",
    "</s>",
    "<|eom_id|>",
    "<EOT>",
    "_<EOT>",
    "[EOT]",
    "[EOS]",
    "<|end_of_text|>",
    "<end_of_utterance>",
    "<eos>",
];

/// The tokens to fill in the middle of a text: the end of their key in a GGUF file, and their texts, by
/// which llama.cpp finds them in the files that do not say. In the order of [`Fim`].
const FIM: [(&str, &[&str]); 6] = [
    ("fim_pre", &[
        "<|fim_prefix|>", "<fim-prefix>", "<fim_prefix>", "<｜fim▁begin｜>", "<PRE>", "▁<PRE>", "<|code_prefix|>",
        "<|prefix|>",
    ]),
    ("fim_suf", &[
        "<|fim_suffix|>", "<fim-suffix>", "<fim_suffix>", "<｜fim▁hole｜>", "<SUF>", "▁<SUF>", "<|code_suffix|>",
        "<|suffix|>",
    ]),
    ("fim_mid", &[
        "<|fim_middle|>", "<fim-middle>", "<fim_middle>", "<｜fim▁end｜>", "<MID>", "▁<MID>", "<|code_middle|>",
        "<|middle|>",
    ]),
    ("fim_rep", &["<|fim_repo|>", "<|repo_name|>", "<fim-repo>", "<REPO>", "<reponame>"]),
    ("fim_sep", &["<|file_sep|>"]),
    ("fim_pad", &["<|fim_pad|>", "<fim-pad>", "<fim_pad>", "<PAD>", "[PAD]"]),
];

/// The tokens to fill in the middle of a text, those that the model has.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Fim {
    pub prefix: Option<u32>,
    pub suffix: Option<u32>,
    pub middle: Option<u32>,
    pub repository: Option<u32>,
    pub file: Option<u32>,
}

/// How text is cut into words before merging: llama.cpp's `tokenizer.ggml.pre`.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Split {
    /// `qwen2`: numbers one digit at a time.
    Qwen2,
    /// `llama3` / `llama-bpe`: numbers in groups of up to three digits.
    Llama3,
    /// `tekken` (Mistral since Nemo): words also end where lower case turns into upper case.
    Tekken,
    /// `qwen35`: like `qwen2`, with combining marks as part of words.
    Qwen35,
    /// `hunyuan-dense`: numbers in groups of up to three digits and runs of Chinese and Japanese
    /// apart from the rest.
    Hunyuan,
    /// `smollm`: numbers one digit at a time, and the rest as GPT-2.
    Smollm,
}

impl Split {
    fn of(pre: &str) -> forja::Result<Split> {
        Ok(match pre {
            "qwen2" | "deepseek-r1-qwen" => Split::Qwen2,
            "llama3" | "llama-bpe" | "llama-v3" | "smaug-bpe" => Split::Llama3,
            "tekken" | "pixtral" => Split::Tekken,
            "qwen35" => Split::Qwen35,
            "hunyuan-dense" => Split::Hunyuan,
            "smollm" => Split::Smollm,
            other => return Err(err(format!("pre-tokenizer {other:?} is not supported"))),
        })
    }

    /// Whether llama.cpp starts texts with a BOS token if the file does not say, and takes a word
    /// that is in the vocabulary as it is, without merging.
    fn like_llama3(self) -> bool {
        matches!(self, Split::Llama3 | Split::Tekken)
    }
}

enum Kind {
    Bpe {
        ranks: HashMap<(String, String), usize>,
        split: Split,
        byte_char: Box<[char; 256]>,
        char_byte: HashMap<char, u8>,
    },
    Spm {
        scores: Vec<f32>,
        prefix: Prefix,
    },
}

/// Where SentencePiece puts a space that the text does not have: `add_space_prefix` and
/// `metaspace_prepend_scheme` of GGUF.
#[derive(Clone, Copy, PartialEq)]
enum Prefix {
    Never,
    /// Before the text and after every special token.
    Each,
    /// The same, if there is not one already.
    Missing,
    /// Before the text only, if it does not start with one or with a special token.
    First,
}

pub struct Tokenizer {
    tokens: Vec<String>,
    types: Vec<i32>,
    ids: HashMap<String, u32>,
    kind: Kind,
    /// Special tokens matched in raw text, longest first.
    special: Vec<u32>,
    ends: HashSet<u32>,
    pub bos: Option<u32>,
    pub eos: Option<u32>,
    /// Whether [`Tokenizer::encode`] puts `bos` first.
    pub add_bos: bool,
    pub fim: Fim,
}

/// A stretch of the text while the special tokens are taken out of it.
#[derive(Clone, Copy)]
enum Piece<'a> {
    Text(&'a str),
    Token(u32),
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

fn unknown_model(model: &str) -> forja::Error {
    err(format!("model {model:?} is not supported, only gpt2 (byte-level BPE) and llama (SentencePiece)"))
}

/// Why the tokenizer of a file cannot be used, if its first metadata already says it: the model and the pre-tokenizer
/// come before the tokens.
pub fn refused(first: &Metadata) -> Option<forja::Error> {
    let text = |key: &str| first.get(key).and_then(Value::as_str);
    match text("tokenizer.ggml.model")? {
        "gpt2" => Split::of(text("tokenizer.ggml.pre")?).err(),
        "llama" => None,
        other => Some(unknown_model(other)),
    }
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
        let mut types: Vec<i32> = match g.get("tokenizer.ggml.token_type").and_then(Value::as_array)
        {
            Some(a) => a.iter().map(|v| v.as_i64().unwrap_or(1) as i32).collect(),
            None => vec![1; tokens.len()],
        };
        if types.len() < tokens.len() {
            return Err(err("fewer token types than tokens"));
        }
        let flag = |key: &str| g.get(key).and_then(Value::as_bool);
        let id = |key: &str| {
            let id = g.get(key).and_then(Value::as_u64)?;
            (id < tokens.len() as u64).then_some(id as u32)
        };
        let (kind, default_bos, default_eos, add_bos) = match model {
            "gpt2" => {
                let pre = g
                    .get("tokenizer.ggml.pre")
                    .and_then(Value::as_str)
                    .unwrap_or("default");
                let split = Split::of(pre)?;
                let mut ranks = HashMap::new();
                for (rank, m) in strings("tokenizer.ggml.merges")?.into_iter().enumerate() {
                    let (a, b) = m
                        .split_once(' ')
                        .ok_or_else(|| err(format!("merge {m:?}")))?;
                    ranks.insert((a.to_string(), b.to_string()), rank);
                }
                let byte_char = Box::new(byte_chars());
                let pairs = byte_char.iter().enumerate();
                let kind = Kind::Bpe {
                    ranks,
                    split,
                    char_byte: pairs.map(|(b, &c)| (c, b as u8)).collect(),
                    byte_char,
                };
                (kind, None, None, split.like_llama3())
            }
            "llama" => {
                let scores = g.get("tokenizer.ggml.scores").and_then(Value::as_array);
                let scores = scores.ok_or_else(|| err("no tokenizer.ggml.scores"))?;
                let score = |v: &Value| v.as_f64().unwrap_or(0.0) as f32;
                let scores: Vec<f32> = scores.iter().map(score).collect();
                if scores.len() < tokens.len() {
                    return Err(err("fewer scores than tokens"));
                }
                let scheme = g.get("tokenizer.ggml.metaspace_prepend_scheme").and_then(Value::as_str);
                let prefix = match (flag("tokenizer.ggml.add_space_prefix"), scheme) {
                    (Some(false), _) => Prefix::Never,
                    (_, None | Some("never")) => Prefix::Each,
                    (_, Some("always")) => Prefix::Missing,
                    (_, Some("first")) => Prefix::First,
                    (_, Some(other)) => {
                        return Err(err(format!("metaspace_prepend_scheme {other:?} is not supported")));
                    }
                };
                (Kind::Spm { scores, prefix }, Some(1), Some(2), true)
            }
            other => return Err(unknown_model(other)),
        };
        let bos = id("tokenizer.ggml.bos_token_id").or(default_bos);
        let eos = id("tokenizer.ggml.eos_token_id").or(default_eos);
        let ids: HashMap<String, u32> = tokens
            .iter()
            .enumerate()
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();
        // llama.cpp makes these control tokens even where the file says otherwise, as Gemma's and
        // Qwen's do of `</s>`.
        let [prefix, suffix, middle, repository, file, pad] = FIM.map(|(key, texts)| {
            let known = || texts.iter().find_map(|&t| ids.get(t).copied());
            id(&format!("tokenizer.ggml.{key}_token_id")).or_else(known)
        });
        let fim = [prefix, suffix, middle, repository, file, pad];
        let named: Vec<u32> = ENDS.iter().filter_map(|&t| ids.get(t).copied()).collect();
        for &id in named.iter().chain(fim.iter().flatten()) {
            types[id as usize] = CONTROL;
        }
        let mut special: Vec<u32> = (0..tokens.len() as u32)
            .filter(|&i| {
                matches!(types[i as usize], UNKNOWN | CONTROL | USER_DEFINED)
                    && !tokens[i as usize].is_empty()
            })
            .collect();
        special.sort_by_key(|&i| std::cmp::Reverse(tokens[i as usize].len()));
        let turns = ["tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id"];
        // What comes after the middle: llama.cpp ends the text there too.
        let ends = named
            .into_iter()
            .chain([repository, file, pad].into_iter().flatten())
            .chain(eos)
            .chain(turns.into_iter().filter_map(id));
        Ok(Tokenizer {
            ends: ends.collect(),
            special,
            kind,
            bos,
            eos,
            add_bos: flag("tokenizer.ggml.add_bos_token").unwrap_or(add_bos),
            fim: Fim { prefix, suffix, middle, repository, file },
            tokens,
            types,
            ids,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }
    /// No token stands for more bytes of text than this.
    pub fn longest(&self) -> usize {
        self.tokens.iter().map(String::len).max().unwrap_or(0).max(1)
    }
    pub fn token(&self, id: u32) -> &str {
        &self.tokens[id as usize]
    }
    /// Whether generating this token ends the text: the end-of-sequence token or one that ends a
    /// turn, such as `<|im_end|>` or `<end_of_turn>`.
    pub fn is_end(&self, id: u32) -> bool {
        self.ends.contains(&id)
    }

    /// The tokens of [`Tokenizer::is_end`].
    pub fn ends(&self) -> impl Iterator<Item = u32> {
        self.ends.iter().copied()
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
        for (i, piece) in self.pieces(text, parse_special).into_iter().enumerate() {
            match (piece, &self.kind) {
                (Piece::Token(id), _) => out.push(id),
                (Piece::Text(text), Kind::Bpe { split, .. }) => {
                    for word in words(text, *split) {
                        self.bpe(word, &mut out);
                    }
                }
                (Piece::Text(text), Kind::Spm { scores, prefix }) => {
                    let mut spaced = text.replace(' ', spm::SPACE);
                    // Between two stretches of text there is always a special token.
                    let add = match prefix {
                        Prefix::Never => false,
                        Prefix::Each => true,
                        Prefix::Missing => !spaced.starts_with(spm::SPACE),
                        Prefix::First => i == 0 && !spaced.starts_with(spm::SPACE),
                    };
                    if add {
                        spaced.insert_str(0, spm::SPACE);
                    }
                    let byte = |b: u8| {
                        let id = self.ids.get(&format!("<0x{b:02X}>"));
                        id.or_else(|| self.ids.get("<unk>")).copied()
                    };
                    spm::encode(&spaced, &self.ids, scores, byte, &mut out);
                }
            }
        }
        out
    }

    /// The ids of a rendered chat template. Most templates write the BOS token themselves; it is
    /// added to the others when the file asks for it.
    pub fn encode_chat(&self, text: &str) -> Vec<u32> {
        let mut ids = self.encode_raw(text, true);
        if let Some(bos) = self.bos.filter(|_| self.add_bos)
            && ids.first() != Some(&bos)
        {
            ids.insert(0, bos);
        }
        ids
    }

    /// The special tokens under the names that chat templates give them.
    pub fn named_tokens(&self, g: &Metadata) -> Vec<(&'static str, String)> {
        let id = |key: &str| {
            let id = g.get(&format!("tokenizer.ggml.{key}_token_id"));
            id.and_then(Value::as_u64).map(|id| id as u32)
        };
        let named = [
            ("bos_token", self.bos),
            ("eos_token", self.eos),
            ("unk_token", id("unknown")),
            ("pad_token", id("padding")),
        ];
        let text = |id: u32| self.tokens.get(id as usize).cloned();
        let known = named.into_iter();
        known.filter_map(|(n, id)| Some((n, text(id?)?))).collect()
    }

    /// Takes the special tokens out of `text`, the longest ones first wherever they are, as
    /// llama.cpp does.
    fn pieces<'a>(&self, text: &'a str, parse_special: bool) -> Vec<Piece<'a>> {
        let mut pieces = vec![Piece::Text(text)];
        for &id in &self.special {
            let token = self.token(id);
            if (!parse_special && self.types[id as usize] != USER_DEFINED) || !text.contains(token)
            {
                continue;
            }
            let cut = |piece: Piece<'a>| -> Vec<Piece<'a>> {
                let Piece::Text(text) = piece else {
                    return vec![piece];
                };
                let texts = text.split(token).enumerate();
                let all = texts
                    .flat_map(|(i, t)| [(i > 0).then_some(Piece::Token(id)), Some(Piece::Text(t))]);
                all.flatten().collect()
            };
            pieces = pieces.into_iter().flat_map(cut).collect();
        }
        pieces.retain(|p| !matches!(p, Piece::Text("")));
        pieces
    }
}

/// The pre-tokenizer: llama.cpp's hand-written version of the regex
/// `'s|'t|'re|'ve|'m|'ll|'d|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,n}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
/// with contractions in any case, `n` 1 for `qwen2` and 3 for `llama3`.
fn words(text: &str, split: Split) -> Vec<&str> {
    if split == Split::Hunyuan {
        return hunyuan_words(text);
    }
    if split == Split::Smollm {
        return smollm_words(text);
    }
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let at = |i: usize| chars.get(i).map(|c| c.1);
    let letter = |c: Option<char>| {
        c.is_some_and(|c| match c.general_category_group() {
            GeneralCategoryGroup::Letter => true,
            GeneralCategoryGroup::Mark => split == Split::Qwen35,
            _ => false,
        })
    };
    let number = |c: Option<char>| {
        c.is_some_and(|c| c.general_category_group() == GeneralCategoryGroup::Number)
    };
    let space = |c: Option<char>| c.is_some_and(char::is_whitespace);
    let newline = |c: Option<char>| matches!(c, Some('\r' | '\n'));
    let max_digits = if split == Split::Llama3 { 3 } else { 1 };
    let mut words = Vec::new();
    let mut i = 0;
    while i < n {
        let start = i;
        let c = at(i);
        let lower = |k: usize| at(i + k).map(|c| c.to_ascii_lowercase());
        if split == Split::Tekken {
            i = tekken_word(&chars, i).unwrap_or(i);
        } else if c == Some('\'') {
            // Contractions.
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
            let word = letter(c) || (!newline(c) && !number(c) && letter(at(i + 1)));
            if split != Split::Tekken && word {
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
                    while newline(at(i)) || (split == Split::Tekken && at(i) == Some('/')) {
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

/// The three regexes of `hunyuan-dense`, each one over what the ones before left: `\p{N}{1,3}`,
/// `[一-龥぀-ゟ゠-ヿ]+` and
/// `P[A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
/// with `P` the punctuation of ASCII.
fn hunyuan_words(text: &str) -> Vec<&str> {
    use GeneralCategoryGroup as G;
    #[derive(Clone, Copy, PartialEq)]
    enum Of {
        Number,
        Cjk,
        Rest,
    }
    let of = |c: char| match c {
        '一'..='龥' | '\u{3040}'..='\u{30ff}' => Of::Cjk,
        c if c.general_category_group() == G::Number => Of::Number,
        _ => Of::Rest,
    };
    let mut out = Vec::new();
    let mut left = text;
    while let Some(first) = left.chars().next() {
        let kind = of(first);
        let most = if kind == Of::Number { 3 } else { usize::MAX };
        let same = left.char_indices().take(most).take_while(|&(_, c)| of(c) == kind);
        let end = same.last().map_or(0, |(i, c)| i + c.len_utf8());
        let (run, rest) = left.split_at(end);
        left = rest;
        if kind != Of::Rest {
            out.push(run);
            continue;
        }
        let chars: Vec<(usize, char)> = run.char_indices().collect();
        let group = |i: usize| chars.get(i).map(|c| c.1.general_category_group());
        let is = |i: usize, f: &dyn Fn(char) -> bool| chars.get(i).is_some_and(|c| f(c.1));
        let many = |mut i: usize, f: &dyn Fn(usize) -> bool| {
            while f(i) {
                i += 1;
            }
            i
        };
        let letter = |i: usize| matches!(group(i), Some(G::Letter | G::Mark));
        let sign = |i: usize| matches!(group(i), Some(G::Punctuation | G::Symbol));
        let space = |i: usize| is(i, &char::is_whitespace);
        let newline = |i: usize| is(i, &|c| matches!(c, '\r' | '\n'));
        let word = |i: usize| -> Option<usize> {
            if is(i, &|c| c.is_ascii_punctuation()) && is(i + 1, &|c| c.is_ascii_alphabetic()) {
                return Some(many(i + 1, &|k| is(k, &|c| c.is_ascii_alphabetic())));
            }
            let prefix = !newline(i) && !sign(i) && group(i) != Some(G::Letter);
            if letter(i) || (prefix && letter(i + 1)) {
                return Some(many(i + 1, &letter));
            }
            let signs = i + is(i, &|c| c == ' ') as usize;
            if sign(signs) {
                return Some(many(many(signs, &sign), &newline));
            }
            // As in `words`.
            let end = many(i, &space);
            match (i..end).rev().find(|&k| newline(k)) {
                Some(last) => Some(last + 1),
                None if end < chars.len() && end - i > 1 => Some(end - 1),
                None => (end > i).then_some(end),
            }
        };
        let at = |i: usize| chars.get(i).map_or(run.len(), |c| c.0);
        // What no choice takes, such as a control character, stays together until one does.
        let (mut start, mut i) = (0, 0);
        while i < chars.len() {
            match word(i) {
                Some(end) => {
                    if start < i {
                        out.push(&run[at(start)..at(i)]);
                    }
                    out.push(&run[at(i)..at(end)]);
                    (start, i) = (end, end);
                }
                None => i += 1,
            }
        }
        if start < i {
            out.push(&run[at(start)..]);
        }
    }
    out
}

/// The two regexes of `smollm`: `\p{N}`, and over what is between those the one of GPT-2,
/// `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`.
fn smollm_words(text: &str) -> Vec<&str> {
    let number = |c: char| c.general_category_group() == GeneralCategoryGroup::Number;
    let letter = |c: char| c.general_category_group() == GeneralCategoryGroup::Letter;
    let mut out = Vec::new();
    for part in text.split_inclusive(number) {
        let digit = part.chars().next_back().filter(|&c| number(c)).map_or(0, char::len_utf8);
        let (mut left, digit) = part.split_at(part.len() - digit);
        while !left.is_empty() {
            let short = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"].into_iter().find(|s| left.starts_with(s));
            let word = left.strip_prefix(' ').unwrap_or(left);
            let end = match (short, word.chars().next()) {
                (Some(short), _) => short.len(),
                (_, Some(first)) if !first.is_whitespace() => {
                    let other = |c: char| c.is_whitespace() || letter(c) != letter(first);
                    left.len() - word.len() + word.find(other).unwrap_or(word.len())
                }
                // As in `words`: the last space goes with the text that follows.
                _ => match left.find(|c: char| !c.is_whitespace()) {
                    Some(end) => left[..end].char_indices().next_back().map_or(end, |(i, _)| if i > 0 { i } else { end }),
                    None => left.len(),
                },
            };
            let (word, rest) = left.split_at(end);
            out.push(word);
            left = rest;
        }
        if !digit.is_empty() {
            out.push(digit);
        }
    }
    out
}

/// Where the word that starts at `i` ends, by the first two choices of tekken's regex:
/// `[^\r\n\p{L}\p{N}]?U*L+|[^\r\n\p{L}\p{N}]?U+L*`, with `U` `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]` and
/// `L` `[\p{Ll}\p{Lm}\p{Lo}\p{M}]`.
fn tekken_word(chars: &[(usize, char)], i: usize) -> Option<usize> {
    use GeneralCategory as G;
    // Letters without case and marks belong to both classes.
    let class = |k: usize| -> (bool, bool) {
        let Some(&(_, c)) = chars.get(k) else {
            return (false, false);
        };
        match c.general_category() {
            G::UppercaseLetter | G::TitlecaseLetter => (true, false),
            G::LowercaseLetter => (false, true),
            G::ModifierLetter | G::OtherLetter => (true, true),
            _ => {
                let mark = c.general_category_group() == GeneralCategoryGroup::Mark;
                (mark, mark)
            }
        }
    };
    let run = |mut k: usize, of: &dyn Fn((bool, bool)) -> bool| {
        while of(class(k)) {
            k += 1;
        }
        k
    };
    let first = chars[i].1;
    let group = first.general_category_group();
    let prefix = !matches!(first, '\r' | '\n')
        && !matches!(
            group,
            GeneralCategoryGroup::Letter | GeneralCategoryGroup::Number
        );
    // With the optional first character, then without it.
    let starts = || [prefix.then_some(i + 1), Some(i)].into_iter().flatten();
    for start in starts() {
        let upper = run(start, &|c| c.0);
        if class(upper).1 {
            return Some(run(upper, &|c| c.1));
        }
        // The upper case run gives characters back until one can be the lower case part.
        if let Some(k) = (start..upper).rev().find(|&k| class(k).1) {
            return Some(k + 1);
        }
    }
    let upper = |start| Some(run(start, &|c| c.0)).filter(|&end| end > start);
    starts().find_map(upper).map(|end| run(end, &|c| c.1))
}

impl Tokenizer {
    /// Merges one word and appends its ids.
    fn bpe(&self, word: &str, out: &mut Vec<u32>) {
        let Kind::Bpe {
            ranks,
            split,
            byte_char,
            ..
        } = &self.kind
        else {
            unreachable!("only byte-level BPE merges words")
        };
        let mapped: String = word.bytes().map(|b| byte_char[b as usize]).collect();
        if split.like_llama3()
            && let Some(&id) = self.ids.get(&mapped)
        {
            out.push(id);
            return;
        }
        // Where the piece that starts at each byte ends, or 0 once another has taken it, and where the
        // one that ends at each byte starts. A heap gives the next merge: looking for it among all the
        // pieces would make the time of a long word grow with the square of its length.
        let mut ends = vec![0; mapped.len()];
        let mut starts = vec![usize::MAX; mapped.len() + 1];
        for (i, c) in mapped.char_indices() {
            ends[i] = i + c.len_utf8();
            starts[ends[i]] = i;
        }
        let mut heap = BinaryHeap::new();
        let offer = |heap: &mut BinaryHeap<_>, ends: &[usize], left: usize| {
            let middle = ends[left];
            if middle < ends.len() {
                let pair = (mapped[left..middle].to_string(), mapped[middle..ends[middle]].to_string());
                if let Some(&rank) = ranks.get(&pair) {
                    heap.push(Reverse((rank, left, middle, ends[middle])));
                }
            }
        };
        for (i, _) in mapped.char_indices() {
            offer(&mut heap, &ends, i);
        }
        while let Some(Reverse((_, left, middle, end))) = heap.pop() {
            // One of the two may have changed since.
            if ends[left] != middle || ends[middle] != end {
                continue;
            }
            ends[left] = end;
            ends[middle] = 0;
            starts[end] = left;
            offer(&mut heap, &ends, left);
            if left > 0 {
                offer(&mut heap, &ends, starts[left]);
            }
        }
        let mut next = 0;
        while next < mapped.len() {
            let p = &mapped[next..ends[next]];
            next = ends[next];
            match self.ids.get(p) {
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
        // Some models have more rows of logits than tokens.
        let Some(text) = self.tokens.get(id as usize) else {
            return Vec::new();
        };
        match self.types[id as usize] {
            CONTROL | UNKNOWN => {
                if special {
                    text.as_bytes().to_vec()
                } else {
                    Vec::new()
                }
            }
            USER_DEFINED => text.as_bytes().to_vec(),
            BYTE => spm::byte_of(text).into_iter().collect(),
            _ => match &self.kind {
                Kind::Bpe { char_byte, .. } => {
                    let bytes = text.chars().filter_map(|c| char_byte.get(&c).copied());
                    bytes.collect()
                }
                Kind::Spm { .. } => text.replace(spm::SPACE, " ").into_bytes(),
            },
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
        (
            Split::Tekken,
            "Hello world's end, I'M here; they'LL see",
            &[
                "Hello", " world", "'s", " end", ",", " I", "'M", " here", ";", " they", "'LL",
                " see",
            ],
        ),
        (
            Split::Tekken,
            "1234567 numbers 3.14159 and 2026-12-22",
            &[
                "1", "2", "3", "4", "5", "6", "7", " numbers", " ", "3", ".", "1", "4", "1", "5",
                "9", " and", " ", "2", "0", "2", "6", "-", "1", "2", "-", "2", "2",
            ],
        ),
        (
            Split::Tekken,
            "  leading spaces\n\n  and   inner   gaps  ",
            &[
                " ", " leading", " spaces", "\n\n", " ", " and", "  ", " inner", "  ", " gaps",
                "  ",
            ],
        ),
        (
            Split::Tekken,
            "tabs\tand\r\nwindows\r\n\r\nlines \n",
            &[
                "tabs", "\tand", "\r\n", "windows", "\r\n\r\n", "lines", " \n",
            ],
        ),
        (
            Split::Tekken,
            "¿Qué tal? ¡Ñandú! café naïve",
            &["¿Qué", " tal", "?", " ¡", "Ñandú", "!", " café", " naïve"],
        ),
        (
            Split::Tekken,
            "日本語のテキスト、句読点。",
            &["日本語のテキスト", "、句読点", "。"],
        ),
        (
            Split::Tekken,
            "emoji 🦀🔥 mixed!!! ... ---",
            &["emoji", " 🦀🔥", " mixed", "!!!", " ...", " ---"],
        ),
        (
            Split::Tekken,
            "a\n\n\nb \t\n c",
            &["a", "\n\n\n", "b", " \t\n", " c"],
        ),
        (
            Split::Tekken,
            "x'y 'tis 'Re 'vE",
            &["x", "'y", " '", "tis", " '", "Re", " '", "v", "E"],
        ),
        (
            Split::Tekken,
            "Ⅻ ½ ٣ numbers",
            &["Ⅻ", " ", "½", " ", "٣", " numbers"],
        ),
        (Split::Tekken, "   ", &["   "]),
        (
            Split::Tekken,
            "trailing space ",
            &["trailing", " space", " "],
        ),
        (
            Split::Tekken,
            "camelCase HTTPServer parseJSONFast ABC aB Ab",
            &[
                "camel",
                "Case",
                " HTTPServer",
                " parse",
                "JSONFast",
                " ABC",
                " a",
                "B",
                " Ab",
            ],
        ),
        (
            Split::Tekken,
            "AB日C 日AB ʰAB ABʰ ǅx",
            &["AB日", "C", " 日", "AB", " ʰ", "AB", " ABʰ", " ǅx"],
        ),
        (
            Split::Tekken,
            "e\u{301}te\u{301} \u{301}A \u{301}\u{301}b A\u{301}B",
            &[
                "e\u{301}te\u{301}",
                " \u{301}",
                "A",
                " \u{301}\u{301}b",
                " A\u{301}",
                "B",
            ],
        ),
        (
            Split::Tekken,
            "https://a.b/c//d\n/e //\r\n/",
            &[
                "https", "://", "a", ".b", "/c", "//", "d", "\n", "/e", " //\r\n/",
            ],
        ),
        (Split::Qwen35, "Hello world's end, I'M here; they'LL see", &["Hello", " world", "'s", " end", ",", " I", "'M", " here", ";", " they", "'LL", " see"]),
        (Split::Qwen35, "1234567 numbers 3.14159 and 2026-12-22", &["1", "2", "3", "4", "5", "6", "7", " numbers", " ", "3", ".", "1", "4", "1", "5", "9", " and", " ", "2", "0", "2", "6", "-", "1", "2", "-", "2", "2"]),
        (Split::Qwen35, "  leading spaces\n\n  and   inner   gaps  ", &[" ", " leading", " spaces", "\n\n", " ", " and", "  ", " inner", "  ", " gaps", "  "]),
        (Split::Qwen35, "tabs\tand\r\nwindows\r\n\r\nlines \n", &["tabs", "\tand", "\r\n", "windows", "\r\n\r\n", "lines", " \n"]),
        (Split::Qwen35, "¿Qué tal? ¡Ñandú! café naïve", &["¿Qué", " tal", "?", " ¡", "Ñandú", "!", " café", " naïve"]),
        (Split::Qwen35, "日本語のテキスト、句読点。", &["日本語のテキスト", "、句読点", "。"]),
        (Split::Qwen35, "emoji 🦀🔥 mixed!!! ... ---", &["emoji", " 🦀🔥", " mixed", "!!!", " ...", " ---"]),
        (Split::Qwen35, "a\n\n\nb \t\n c", &["a", "\n\n\n", "b", " \t\n", " c"]),
        (Split::Qwen35, "x'y 'tis 'Re 'vE", &["x", "'y", " '", "tis", " '", "Re", " '", "vE"]),
        (Split::Qwen35, "Ⅻ ½ ٣ numbers", &["Ⅻ", " ", "½", " ", "٣", " numbers"]),
        (Split::Qwen35, "   ", &["   "]),
        (Split::Qwen35, "trailing space ", &["trailing", " space", " "]),
        (Split::Qwen35, "été ́A ́́b 5́ !́", &["été", " ́A", " ́́b", " ", "5", "́", " !", "́"]),
        (Split::Qwen35, "日本語のテキスト、abc漢字123kana カナ  5  x", &["日本語のテキスト", "、abc漢字", "1", "2", "3", "kana", " カナ", " ", " ", "5", " ", " x"]),
        (Split::Qwen35, "(hola) .config --flag ¡Eh! #1a \u{200b}\u{200b} x\u{200b}\u{200b}5\u{0001}", &["(hola", ")", " .", "config", " --", "flag", " ¡", "Eh", "!", " #", "1", "a", " \u{200b}\u{200b}", " x", "\u{200b}\u{200b}", "5", "\u{0001}"]),
        (Split::Qwen35, "a  12345 b   \n 6\n\n7 …«sí»", &["a", " ", " ", "1", "2", "3", "4", "5", " b", "   \n", " ", "6", "\n\n", "7", " …«", "sí", "»"]),
        (Split::Hunyuan, "Hello world's end, I'M here; they'LL see", &["Hello", " world", "'s", " end", ",", " I", "'M", " here", ";", " they", "'LL", " see"]),
        (Split::Hunyuan, "1234567 numbers 3.14159 and 2026-12-22", &["123", "456", "7", " numbers", " ", "3", ".", "141", "59", " and", " ", "202", "6", "-", "12", "-", "22"]),
        (Split::Hunyuan, "  leading spaces\n\n  and   inner   gaps  ", &[" ", " leading", " spaces", "\n\n", " ", " and", "  ", " inner", "  ", " gaps", "  "]),
        (Split::Hunyuan, "tabs\tand\r\nwindows\r\n\r\nlines \n", &["tabs", "\tand", "\r\n", "windows", "\r\n\r\n", "lines", " \n"]),
        (Split::Hunyuan, "¿Qué tal? ¡Ñandú! café naïve", &["¿", "Qué", " tal", "?", " ¡", "Ñandú", "!", " café", " naïve"]),
        (Split::Hunyuan, "日本語のテキスト、句読点。", &["日本語のテキスト", "、", "句読点", "。"]),
        (Split::Hunyuan, "emoji 🦀🔥 mixed!!! ... ---", &["emoji", " 🦀🔥", " mixed", "!!!", " ...", " ---"]),
        (Split::Hunyuan, "a\n\n\nb \t\n c", &["a", "\n\n\n", "b", " \t\n", " c"]),
        (Split::Hunyuan, "x'y 'tis 'Re 'vE", &["x", "'y", " '", "tis", " '", "Re", " '", "vE"]),
        (Split::Hunyuan, "Ⅻ ½ ٣ numbers", &["Ⅻ", " ", "½", " ", "٣", " numbers"]),
        (Split::Hunyuan, "   ", &["   "]),
        (Split::Hunyuan, "trailing space ", &["trailing", " space", " "]),
        (Split::Hunyuan, "été ́A ́́b 5́ !́", &["été", " ́A", " ́́b", " ", "5", "́", " !", "́"]),
        (Split::Hunyuan, "日本語のテキスト、abc漢字123kana カナ  5  x", &["日本語のテキスト", "、", "abc", "漢字", "123", "kana", " ", "カナ", "  ", "5", " ", " x"]),
        (Split::Hunyuan, "(hola) .config --flag ¡Eh! #1a \u{200b}\u{200b} x\u{200b}\u{200b}5\u{0001}", &["(hola", ")", " .", "config", " --", "flag", " ¡", "Eh", "!", " #", "1", "a", " ", "\u{200b}\u{200b}", " x", "\u{200b}\u{200b}", "5", "\u{0001}"]),
        (Split::Hunyuan, "a  12345 b   \n 6\n\n7 …«sí»", &["a", "  ", "123", "45", " b", "   \n", " ", "6", "\n\n", "7", " …«", "sí", "»"]),
        (Split::Smollm, "Hello world's end, I'M here; they'LL see", &["Hello", " world", "'s", " end", ",", " I", "'", "M", " here", ";", " they", "'", "LL", " see"]),
        (Split::Smollm, "1234567 numbers 3.14159 and 2026-12-22", &["1", "2", "3", "4", "5", "6", "7", " numbers", " ", "3", ".", "1", "4", "1", "5", "9", " and", " ", "2", "0", "2", "6", "-", "1", "2", "-", "2", "2"]),
        (Split::Smollm, "  leading spaces\n\n  and   inner   gaps  ", &[" ", " leading", " spaces", "\n\n ", " and", "  ", " inner", "  ", " gaps", "  "]),
        (Split::Smollm, "tabs\tand\r\nwindows\r\n\r\nlines \n", &["tabs", "\t", "and", "\r", "\n", "windows", "\r\n\r", "\n", "lines", " \n"]),
        (Split::Smollm, "¿Qué tal? ¡Ñandú! café naïve", &["¿", "Qué", " tal", "?", " ¡", "Ñandú", "!", " café", " naïve"]),
        (Split::Smollm, "日本語のテキスト、句読点。", &["日本語のテキスト", "、", "句読点", "。"]),
        (Split::Smollm, "emoji 🦀🔥 mixed!!! ... ---", &["emoji", " 🦀🔥", " mixed", "!!!", " ...", " ---"]),
        (Split::Smollm, "a\n\n\nb \t\n c", &["a", "\n\n", "\n", "b", " \t\n", " c"]),
        (Split::Smollm, "x'y 'tis 'Re 'vE", &["x", "'", "y", " '", "tis", " '", "Re", " '", "vE"]),
        (Split::Smollm, "Ⅻ ½ ٣ numbers", &["Ⅻ", " ", "½", " ", "٣", " numbers"]),
        (Split::Smollm, "   ", &["   "]),
        (Split::Smollm, "trailing space ", &["trailing", " space", " "]),
        (Split::Smollm, "été ́A ́́b 5́ !́", &["e", "́", "te", "́", " ́", "A", " ́́", "b", " ", "5", "́", " !́"]),
        (Split::Smollm, "日本語のテキスト、abc漢字123kana カナ  5  x", &["日本語のテキスト", "、", "abc漢字", "1", "2", "3", "kana", " カナ", "  ", "5", " ", " x"]),
        (Split::Smollm, "(hola) .config --flag ¡Eh! #1a \u{200b}\u{200b} x\u{200b}\u{200b}5\u{0001}", &["(", "hola", ")", " .", "config", " --", "flag", " ¡", "Eh", "!", " #", "1", "a", " \u{200b}\u{200b}", " x", "\u{200b}\u{200b}", "5", "\u{0001}"]),
        (Split::Smollm, "a  12345 b   \n 6\n\n7 …«sí»", &["a", "  ", "1", "2", "3", "4", "5", " b", "   \n ", "6", "\n\n", "7", " …«", "sí", "»"]),
    ];

    #[test]
    fn pre_tokenizer_splits_as_the_regex() {
        for &(split, text, want) in CASES {
            assert_eq!(words(text, split), want, "{split:?} {text:?}");
        }
    }

    /// Pieces of short words merge in an order drawn at random.
    fn merges() -> Tokenizer {
        let mut words: Vec<String> = "abñ".bytes().map(|b| byte_chars()[b as usize].to_string()).collect();
        let (mut state, mut merges) = (5u32, Vec::new());
        while merges.len() < 200 {
            let mut one = || {
                state = state.wrapping_mul(1103515245).wrapping_add(12345);
                words[(state >> 16) as usize % words.len()].clone()
            };
            let (a, b) = (one(), one());
            if a.len() + b.len() < 12 && !words.contains(&(a.clone() + &b)) {
                merges.push(Value::String(format!("{a} {b}")));
                words.push(a + &b);
            }
        }
        let entries = [
            ("model", Value::String("gpt2".into())),
            ("pre", Value::String("qwen2".into())),
            ("tokens", Value::Array(words.into_iter().map(Value::String).collect())),
            ("merges", Value::Array(merges)),
        ];
        let metadata = entries.map(|(k, v)| (format!("tokenizer.ggml.{k}"), v));
        Tokenizer::from_metadata(&metadata.into()).unwrap()
    }

    /// The definition: the first pair of the lowest rank, until there are none.
    fn by_hand(t: &Tokenizer, word: &str) -> Vec<u32> {
        let Kind::Bpe { ranks, byte_char, .. } = &t.kind else {
            unreachable!()
        };
        let mut parts: Vec<String> = word.bytes().map(|b| byte_char[b as usize].to_string()).collect();
        loop {
            let rank = |i: usize| Some((*ranks.get(&(parts[i].clone(), parts[i + 1].clone()))?, i));
            let best = (0..parts.len().saturating_sub(1)).filter_map(rank).min();
            let Some((_, i)) = best else { break };
            let right = parts.remove(i + 1);
            parts[i] += &right;
        }
        parts.iter().map(|p| t.ids[p]).collect()
    }

    #[test]
    fn merges_are_those_of_the_definition() {
        let t = merges();
        let mut state = 9u32;
        for length in (0..60).cycle().take(3000) {
            let letter = |_| {
                state = state.wrapping_mul(1103515245).wrapping_add(12345);
                ['a', 'b', 'ñ', 'a'][(state >> 16) as usize % 4]
            };
            let word: String = (0..length).map(letter).collect();
            let mut got = Vec::new();
            t.bpe(&word, &mut got);
            assert_eq!(got, by_hand(&t, &word), "{word}");
        }
        // A word of a megabyte, which would take hours pair by pair.
        let mut got = Vec::new();
        t.bpe(&"ab".repeat(1 << 19), &mut got);
        assert_eq!(t.decode(&got, false).len(), 1 << 20);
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
