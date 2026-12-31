//! Tokenizers read from a GGUF file, as llama.cpp runs them. Special tokens come out first; the
//! text between them goes through byte-level BPE (`tokenizer.ggml.model = gpt2`: the pre-tokenizer
//! split, then merges by rank) or SentencePiece ([`spm`], `tokenizer.ggml.model = llama`).

mod spm;

pub(crate) use spm::byte_of;

use crate::source::Metadata;
use forja::io::gguf::{Gguf, Value};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::sync::{Arc, OnceLock};
use unicode_properties::{GeneralCategory, GeneralCategoryGroup, UnicodeGeneralCategory};

/// Token types of GGUF's `tokenizer.ggml.token_type`.
const UNKNOWN: i32 = 2;
const CONTROL: i32 = 3;
const UNUSED: i32 = 5;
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

/// One regular expression of a pre-tokenizer.
#[derive(Clone, Copy)]
enum Step {
    /// The characters that the function takes, together up to so many: `X{1,n}`, or `\s?X{1,n}` with
    /// those of the first function before them.
    Run(Option<fn(char) -> bool>, fn(char) -> bool, usize),
    /// `\s+$`.
    End,
    /// `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`.
    Gpt2,
    /// The one of [`words`].
    Words(Words),
    /// The third one of `hunyuan-dense`: [`hunyuan_words`].
    Hunyuan,
}

/// What changes from one relative of `qwen2` to another.
#[derive(Clone, Copy)]
struct Words {
    contractions: bool,
    digits: usize,
    /// Combining marks are part of words.
    marks: bool,
    /// Line breaks stay with the signs before them.
    breaks: bool,
    /// Words also end where lower case turns into upper case.
    cased: bool,
}

const QWEN2: Words = Words { contractions: true, digits: 1, marks: false, breaks: true, cased: false };
const LLAMA3: Words = Words { digits: 3, ..QWEN2 };
const DIGIT: Step = Step::Run(None, is_number, 1);
const DIGITS: Step = Step::Run(None, is_number, 3);

/// How text is cut into words before merging, by the names of llama.cpp (`tokenizer.ggml.pre`): each
/// step cuts what the ones before left. Only those whose original was compared.
fn steps(pre: &str) -> forja::Result<&'static [Step]> {
    Ok(match pre {
        "qwen2" | "deepseek-r1-qwen" | "megrez" | "f2llmv2" => &[Step::Words(QWEN2)],
        "llama3" | "llama-bpe" | "llama-v3" | "smaug-bpe" | "midm-2.0" => &[Step::Words(LLAMA3)],
        "tekken" | "pixtral" => &[Step::Words(Words { contractions: false, cased: true, ..QWEN2 })],
        "qwen35" => &[Step::Words(Words { marks: true, ..QWEN2 })],
        "seed-coder" => &[Step::Words(Words { breaks: false, ..QWEN2 })],
        "ufakzeka" => &[Step::Words(Words { contractions: false, ..QWEN2 })],
        "minicpm5" => &[DIGITS, Step::Words(LLAMA3)],
        "hunyuan-dense" => &[DIGITS, Step::Run(None, is_cjk, usize::MAX), Step::Hunyuan],
        "gpt-2" | "mpt" | "olmo" | "mellum" | "a.x-4.0" | "trillion" => &[Step::Gpt2],
        "smollm" => &[DIGIT, Step::Gpt2],
        // llama.cpp cuts it as `llama3`, unlike its `tokenizer.json`. The last step of that one cuts digits
        // once they are bytes, which no merge joins anyway.
        "falcon3" => &[Step::Run(None, |c| c.is_ascii_punctuation() || is_punctuation(c), usize::MAX), Step::Gpt2],
        "viking" => &[
            Step::Run(Some(|c| c == ' '), |c| !c.is_whitespace() && !"(|.,!?…。，、।۔،)".contains(c), usize::MAX),
            DIGIT,
        ],
        "deepseek-coder" => &[
            Step::Run(None, is_break, 1),
            Step::Run(Some(char::is_whitespace), is_letter, usize::MAX),
            Step::Run(Some(char::is_whitespace), is_punctuation, usize::MAX),
            Step::Run(None, is_deepseek_cjk, usize::MAX),
            DIGIT,
        ],
        "deepseek-llm" => &[
            Step::Run(None, is_break, 1),
            Step::Run(Some(char::is_whitespace), is_deepseek_letter, usize::MAX),
            Step::Run(Some(char::is_whitespace), is_deepseek_sign, usize::MAX),
            Step::End,
            Step::Run(None, is_deepseek_cjk, usize::MAX),
            DIGIT,
        ],
        other => return Err(err(format!("pre-tokenizer {other:?} is not supported"))),
    })
}

/// Whether llama.cpp starts texts with a BOS token if the file does not say, and takes a word that is
/// in the vocabulary as it is, without merging.
fn like_llama3(pre: &str) -> bool {
    matches!(pre, "llama3" | "llama-bpe" | "llama-v3" | "midm-2.0" | "tekken" | "pixtral")
}

/// Whether the original of a pre-tokenizer asks for NFC, for files that do not say. llama.cpp never does it.
fn asks_for_nfc(pre: &str) -> bool {
    matches!(pre, "qwen2" | "deepseek-r1-qwen" | "megrez" | "f2llmv2" | "qwen35" | "seed-coder" | "mpt" | "olmo")
}

fn is_letter(c: char) -> bool {
    c.general_category_group() == GeneralCategoryGroup::Letter
}

fn is_number(c: char) -> bool {
    c.general_category_group() == GeneralCategoryGroup::Number
}

fn is_punctuation(c: char) -> bool {
    c.general_category_group() == GeneralCategoryGroup::Punctuation
}

fn is_break(c: char) -> bool {
    matches!(c, '\r' | '\n')
}

fn is_cjk(c: char) -> bool {
    matches!(c, '一'..='龥' | '\u{3040}'..='\u{30ff}')
}

/// The letters with case, as DeepSeek's regular expressions list them.
fn is_deepseek_letter(c: char) -> bool {
    matches!(
        c,
        'A'..='Z' | 'a'..='z' | 'µ' | 'À'..='Ö' | 'Ø'..='ö' | 'ø'..='ƺ' | 'Ƽ'..='ƿ' | 'Ǆ'..='ʓ'
        | 'ʕ'..='ʯ' | 'Ͱ'..='ͳ' | 'Ͷ' | 'ͷ' | 'ͻ'..='ͽ' | 'Ϳ' | 'Ά' | 'Έ'..='Ί' | 'Ό' | 'Ύ'..='Ρ'
        | 'Σ'..='ϵ' | 'Ϸ'..='ҁ' | 'Ҋ'..='ԯ' | 'Ա'..='Ֆ' | 'Ⴀ'..='Ⴥ' | 'Ꭰ'..='Ᏽ' | 'ᏸ'..='ᏽ' | 'Ა'..='Ჺ'
        | 'Ჽ'..='Ჿ' | 'ᴀ'..='ᴫ' | 'ᵫ'..='ᵷ' | 'ᵹ'..='ᶚ' | 'Ḁ'..='ἕ' | 'Ἐ'..='Ἕ' | 'ἠ'..='ὅ' | 'Ὀ'..='Ὅ'
        | 'ὐ'..='ὗ' | 'Ὑ' | 'Ὓ' | 'Ὕ' | 'Ὗ'..='ώ' | 'ᾀ'..='ᾴ' | 'ᾶ'..='ᾼ' | 'ι' | 'ῂ'..='ῄ' | 'ῆ'..='ῌ'
        | 'ῐ'..='ΐ' | 'ῖ'..='Ί' | 'ῠ'..='Ῥ' | 'ῲ'..='ῴ' | 'ῶ'..='ῼ' | 'ℂ' | 'ℇ' | 'ℊ'..='ℓ' | 'ℕ'
        | 'ℙ'..='ℝ' | 'ℤ' | 'Ω' | 'ℨ' | 'K'..='ℭ' | 'ℯ'..='ℴ' | 'ℹ' | 'ℼ'..='ℿ' | 'ⅅ'..='ⅉ' | 'ⅎ' | 'Ↄ'
        | 'ↄ' | 'Ⰰ'..='ⱻ' | 'Ȿ'..='ⳤ' | 'Ⳬ'..='ⳮ' | 'Ⳳ' | 'ⳳ' | 'Ꙁ'..='ꙭ' | 'Ꚁ'..='ꚛ' | 'Ꜣ'..='ꝯ'
        | 'ꝱ'..='ꞇ' | 'Ꞌ'..='ꞎ' | 'ꭰ'..='ꮿ' | 'ﬀ'..='ﬆ' | 'ﬓ'..='ﬗ' | 'Ａ'..='Ｚ' | 'ａ'..='ｚ' | '𐐀'..='𐑏'
        | '𐒰'..='𐓓' | '𐓘'..='𐓻' | '𐲀'..='𐲲' | '𐳀'..='𐳲' | '𑢠'..='𑣟' | '𞤀'..='𞥃'
    )
}

/// ASCII signs, their wide forms, and some of Chinese, as DeepSeek's regular expressions list them.
fn is_deepseek_sign(c: char) -> bool {
    matches!(
        c,
        '!'..='/' | ':'..='~' | '\u{ff01}'..='\u{ff0f}' | '\u{ff1a}'..='\u{ff5e}'
        | '\u{2018}'..='\u{201f}' | '\u{3000}'..='\u{3002}'
    )
}

/// Chinese, Japanese and Korean, as DeepSeek's regular expressions list them.
fn is_deepseek_cjk(c: char) -> bool {
    matches!(
        c,
        '一'..='龥' | 'ࠀ'..'一' | '가'..='\u{d7ff}'
    )
}
enum Kind {
    Bpe {
        ranks: HashMap<(String, String), usize>,
        steps: &'static [Step],
        nfc: bool,
        /// A word that is in the vocabulary is taken as it is.
        whole: bool,
        /// None for the bytes without a token: they are left out before merging, as in `tokenizers`.
        byte_char: Box<[Option<char>; 256]>,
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
    /// Made the first time that [`Thinking`](crate::Thinking) needs them.
    pub(crate) edges: OnceLock<Arc<Edges>>,
}

/// The tokens that are only blanks, and those that end inside a character.
#[derive(Debug, Default)]
pub(crate) struct Edges {
    pub blanks: HashSet<u32>,
    pub halves: HashSet<u32>,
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
        "gpt2" => steps(text("tokenizer.ggml.pre")?).err(),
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
                let steps = steps(pre)?;
                let mut ranks = HashMap::new();
                for (rank, m) in strings("tokenizer.ggml.merges")?.into_iter().enumerate() {
                    let (a, b) = m
                        .split_once(' ')
                        .ok_or_else(|| err(format!("merge {m:?}")))?;
                    ranks.insert((a.to_string(), b.to_string()), rank);
                }
                let chars = byte_chars();
                let pairs = chars.iter().enumerate();
                let known: HashSet<&str> = tokens.iter().map(String::as_str).collect();
                let known = |c: char| known.contains(c.encode_utf8(&mut [0; 4]) as &str);
                let kind = Kind::Bpe {
                    ranks,
                    steps,
                    nfc: flag("tokenizer.ggml.normalizer.nfc").unwrap_or(asks_for_nfc(pre)),
                    whole: like_llama3(pre),
                    char_byte: pairs.map(|(b, &c)| (c, b as u8)).collect(),
                    byte_char: Box::new(chars.map(|c| known(c).then_some(c))),
                };
                (kind, None, None, like_llama3(pre))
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
            edges: OnceLock::new(),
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
                (Piece::Text(text), Kind::Bpe { steps, nfc, .. }) => {
                    let text = if *nfc { crate::nfc::nfc(text) } else { text.into() };
                    for word in cut(&text, steps) {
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

/// The words of a text, by the steps of its pre-tokenizer.
fn cut<'a>(text: &'a str, steps: &[Step]) -> Vec<&'a str> {
    let mut parts = vec![text];
    for step in steps {
        parts = parts.into_iter().flat_map(|part| match *step {
            Step::Run(before, of, most) => runs(part, before, of, most),
            Step::End => {
                let (text, end) = part.split_at(part.trim_end().len());
                [text, end].into_iter().filter(|t| !t.is_empty()).collect()
            }
            Step::Gpt2 => gpt2_words(part),
            Step::Words(how) => words(part, how),
            Step::Hunyuan => hunyuan_words(part),
        }).collect();
    }
    parts
}

/// The matches of [`Step::Run`] and what is between them.
fn runs(text: &str, before: Option<fn(char) -> bool>, of: fn(char) -> bool, most: usize) -> Vec<&str> {
    // Where the characters taken from `from` end, if there is one.
    let run = |from: usize| {
        let taken = text[from..].char_indices().take(most).take_while(|&(_, c)| of(c));
        taken.last().map(|(i, c)| from + i + c.len_utf8())
    };
    let mut out = Vec::new();
    let (mut start, mut i) = (0, 0);
    while let Some(c) = text[i..].chars().next() {
        let next = i + c.len_utf8();
        let with = before.filter(|before| before(c)).and_then(|_| run(next));
        match with.or_else(|| run(i)) {
            Some(end) => {
                out.extend([&text[start..i], &text[i..end]].into_iter().filter(|t| !t.is_empty()));
                (start, i) = (end, end);
            }
            None => i = next,
        }
    }
    out.extend(Some(&text[start..]).filter(|t| !t.is_empty()));
    out
}

/// llama.cpp's hand-written version of the regex
/// `'s|'t|'re|'ve|'m|'ll|'d|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,n}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
/// with contractions in any case, `n` 1 for `qwen2` and 3 for `llama3`.
fn words(text: &str, how: Words) -> Vec<&str> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let at = |i: usize| chars.get(i).map(|c| c.1);
    let letter = |c: Option<char>| {
        c.is_some_and(|c| match c.general_category_group() {
            GeneralCategoryGroup::Letter => true,
            GeneralCategoryGroup::Mark => how.marks,
            _ => false,
        })
    };
    let number = |c: Option<char>| {
        c.is_some_and(|c| c.general_category_group() == GeneralCategoryGroup::Number)
    };
    let space = |c: Option<char>| c.is_some_and(char::is_whitespace);
    let newline = |c: Option<char>| matches!(c, Some('\r' | '\n'));
    let mut words = Vec::new();
    let mut i = 0;
    while i < n {
        let start = i;
        let c = at(i);
        let lower = |k: usize| at(i + k).map(|c| c.to_ascii_lowercase());
        if how.cased {
            i = tekken_word(&chars, i).unwrap_or(i);
        } else if how.contractions && c == Some('\'') {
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
            if !how.cased && word {
                i += 1;
                while letter(at(i)) {
                    i += 1;
                }
            } else if number(c) {
                while i < start + how.digits && number(at(i)) {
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
                    while how.breaks && newline(at(i)) || (how.cased && at(i) == Some('/')) {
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

/// `P[A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
/// with `P` the punctuation of ASCII.
fn hunyuan_words(text: &str) -> Vec<&str> {
    use GeneralCategoryGroup as G;
    let mut out = Vec::new();
    let chars: Vec<(usize, char)> = text.char_indices().collect();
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
    let at = |i: usize| chars.get(i).map_or(text.len(), |c| c.0);
    // What no choice takes, such as a control character, stays together until one does.
    let (mut start, mut i) = (0, 0);
    while i < chars.len() {
        match word(i) {
            Some(end) => {
                if start < i {
                    out.push(&text[at(start)..at(i)]);
                }
                out.push(&text[at(i)..at(end)]);
                (start, i) = (end, end);
            }
            None => i += 1,
        }
    }
    if start < i {
        out.push(&text[at(start)..]);
    }
    out
}

/// [`Step::Gpt2`].
fn gpt2_words(text: &str) -> Vec<&str> {
    let kind = |c: char| (c.is_whitespace(), is_letter(c), is_number(c));
    let mut out = Vec::new();
    let mut left = text;
    while !left.is_empty() {
        let short = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"].into_iter().find(|s| left.starts_with(s));
        let word = left.strip_prefix(' ').unwrap_or(left);
        let end = match (short, word.chars().next()) {
            (Some(short), _) => short.len(),
            (_, Some(first)) if !first.is_whitespace() => {
                left.len() - word.len() + word.find(|c| kind(c) != kind(first)).unwrap_or(word.len())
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
            whole,
            byte_char,
            ..
        } = &self.kind
        else {
            unreachable!("only byte-level BPE merges words")
        };
        let mapped: String = word.bytes().filter_map(|b| byte_char[b as usize]).collect();
        if *whole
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
            // A hole of the vocabulary, with a name such as `[PAD5]`.
            UNUSED => Vec::new(),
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
    const CASES: &[(&str, &str, &[&str])] = &[
        (
            "qwen2",
            "Hello world's end, I'M here; they'LL see",
            &[
                "Hello", " world", "'s", " end", ",", " I", "'M", " here", ";", " they", "'LL",
                " see",
            ],
        ),
        (
            "qwen2",
            "1234567 numbers 3.14159 and 2026-12-22",
            &[
                "1", "2", "3", "4", "5", "6", "7", " numbers", " ", "3", ".", "1", "4", "1", "5",
                "9", " and", " ", "2", "0", "2", "6", "-", "1", "2", "-", "2", "2",
            ],
        ),
        (
            "qwen2",
            "  leading spaces\n\n  and   inner   gaps  ",
            &[
                " ", " leading", " spaces", "\n\n", " ", " and", "  ", " inner", "  ", " gaps",
                "  ",
            ],
        ),
        (
            "qwen2",
            "tabs\tand\r\nwindows\r\n\r\nlines \n",
            &[
                "tabs", "\tand", "\r\n", "windows", "\r\n\r\n", "lines", " \n",
            ],
        ),
        (
            "qwen2",
            "¿Qué tal? ¡Ñandú! café naïve",
            &["¿Qué", " tal", "?", " ¡", "Ñandú", "!", " café", " naïve"],
        ),
        (
            "qwen2",
            "日本語のテキスト、句読点。",
            &["日本語のテキスト", "、句読点", "。"],
        ),
        (
            "qwen2",
            "emoji 🦀🔥 mixed!!! ... ---",
            &["emoji", " 🦀🔥", " mixed", "!!!", " ...", " ---"],
        ),
        (
            "qwen2",
            "a\n\n\nb \t\n c",
            &["a", "\n\n\n", "b", " \t\n", " c"],
        ),
        (
            "qwen2",
            "x'y 'tis 'Re 'vE",
            &["x", "'y", " '", "tis", " '", "Re", " '", "vE"],
        ),
        (
            "qwen2",
            "Ⅻ ½ ٣ numbers",
            &["Ⅻ", " ", "½", " ", "٣", " numbers"],
        ),
        ("qwen2", "   ", &["   "]),
        (
            "qwen2",
            "trailing space ",
            &["trailing", " space", " "],
        ),
        (
            "llama3",
            "Hello world's end, I'M here; they'LL see",
            &[
                "Hello", " world", "'s", " end", ",", " I", "'M", " here", ";", " they", "'LL",
                " see",
            ],
        ),
        (
            "llama3",
            "1234567 numbers 3.14159 and 2026-12-22",
            &[
                "123", "456", "7", " numbers", " ", "3", ".", "141", "59", " and", " ", "202", "6",
                "-", "12", "-", "22",
            ],
        ),
        (
            "llama3",
            "  leading spaces\n\n  and   inner   gaps  ",
            &[
                " ", " leading", " spaces", "\n\n", " ", " and", "  ", " inner", "  ", " gaps",
                "  ",
            ],
        ),
        (
            "llama3",
            "tabs\tand\r\nwindows\r\n\r\nlines \n",
            &[
                "tabs", "\tand", "\r\n", "windows", "\r\n\r\n", "lines", " \n",
            ],
        ),
        (
            "llama3",
            "¿Qué tal? ¡Ñandú! café naïve",
            &["¿Qué", " tal", "?", " ¡", "Ñandú", "!", " café", " naïve"],
        ),
        (
            "llama3",
            "日本語のテキスト、句読点。",
            &["日本語のテキスト", "、句読点", "。"],
        ),
        (
            "llama3",
            "emoji 🦀🔥 mixed!!! ... ---",
            &["emoji", " 🦀🔥", " mixed", "!!!", " ...", " ---"],
        ),
        (
            "llama3",
            "a\n\n\nb \t\n c",
            &["a", "\n\n\n", "b", " \t\n", " c"],
        ),
        (
            "llama3",
            "x'y 'tis 'Re 'vE",
            &["x", "'y", " '", "tis", " '", "Re", " '", "vE"],
        ),
        (
            "llama3",
            "Ⅻ ½ ٣ numbers",
            &["Ⅻ", " ", "½", " ", "٣", " numbers"],
        ),
        ("llama3", "   ", &["   "]),
        (
            "llama3",
            "trailing space ",
            &["trailing", " space", " "],
        ),
        (
            "tekken",
            "Hello world's end, I'M here; they'LL see",
            &[
                "Hello", " world", "'s", " end", ",", " I", "'M", " here", ";", " they", "'LL",
                " see",
            ],
        ),
        (
            "tekken",
            "1234567 numbers 3.14159 and 2026-12-22",
            &[
                "1", "2", "3", "4", "5", "6", "7", " numbers", " ", "3", ".", "1", "4", "1", "5",
                "9", " and", " ", "2", "0", "2", "6", "-", "1", "2", "-", "2", "2",
            ],
        ),
        (
            "tekken",
            "  leading spaces\n\n  and   inner   gaps  ",
            &[
                " ", " leading", " spaces", "\n\n", " ", " and", "  ", " inner", "  ", " gaps",
                "  ",
            ],
        ),
        (
            "tekken",
            "tabs\tand\r\nwindows\r\n\r\nlines \n",
            &[
                "tabs", "\tand", "\r\n", "windows", "\r\n\r\n", "lines", " \n",
            ],
        ),
        (
            "tekken",
            "¿Qué tal? ¡Ñandú! café naïve",
            &["¿Qué", " tal", "?", " ¡", "Ñandú", "!", " café", " naïve"],
        ),
        (
            "tekken",
            "日本語のテキスト、句読点。",
            &["日本語のテキスト", "、句読点", "。"],
        ),
        (
            "tekken",
            "emoji 🦀🔥 mixed!!! ... ---",
            &["emoji", " 🦀🔥", " mixed", "!!!", " ...", " ---"],
        ),
        (
            "tekken",
            "a\n\n\nb \t\n c",
            &["a", "\n\n\n", "b", " \t\n", " c"],
        ),
        (
            "tekken",
            "x'y 'tis 'Re 'vE",
            &["x", "'y", " '", "tis", " '", "Re", " '", "v", "E"],
        ),
        (
            "tekken",
            "Ⅻ ½ ٣ numbers",
            &["Ⅻ", " ", "½", " ", "٣", " numbers"],
        ),
        ("tekken", "   ", &["   "]),
        (
            "tekken",
            "trailing space ",
            &["trailing", " space", " "],
        ),
        (
            "tekken",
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
            "tekken",
            "AB日C 日AB ʰAB ABʰ ǅx",
            &["AB日", "C", " 日", "AB", " ʰ", "AB", " ABʰ", " ǅx"],
        ),
        (
            "tekken",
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
            "tekken",
            "https://a.b/c//d\n/e //\r\n/",
            &[
                "https", "://", "a", ".b", "/c", "//", "d", "\n", "/e", " //\r\n/",
            ],
        ),
        ("qwen35", "Hello world's end, I'M here; they'LL see", &["Hello", " world", "'s", " end", ",", " I", "'M", " here", ";", " they", "'LL", " see"]),
        ("qwen35", "1234567 numbers 3.14159 and 2026-12-22", &["1", "2", "3", "4", "5", "6", "7", " numbers", " ", "3", ".", "1", "4", "1", "5", "9", " and", " ", "2", "0", "2", "6", "-", "1", "2", "-", "2", "2"]),
        ("qwen35", "  leading spaces\n\n  and   inner   gaps  ", &[" ", " leading", " spaces", "\n\n", " ", " and", "  ", " inner", "  ", " gaps", "  "]),
        ("qwen35", "tabs\tand\r\nwindows\r\n\r\nlines \n", &["tabs", "\tand", "\r\n", "windows", "\r\n\r\n", "lines", " \n"]),
        ("qwen35", "¿Qué tal? ¡Ñandú! café naïve", &["¿Qué", " tal", "?", " ¡", "Ñandú", "!", " café", " naïve"]),
        ("qwen35", "日本語のテキスト、句読点。", &["日本語のテキスト", "、句読点", "。"]),
        ("qwen35", "emoji 🦀🔥 mixed!!! ... ---", &["emoji", " 🦀🔥", " mixed", "!!!", " ...", " ---"]),
        ("qwen35", "a\n\n\nb \t\n c", &["a", "\n\n\n", "b", " \t\n", " c"]),
        ("qwen35", "x'y 'tis 'Re 'vE", &["x", "'y", " '", "tis", " '", "Re", " '", "vE"]),
        ("qwen35", "Ⅻ ½ ٣ numbers", &["Ⅻ", " ", "½", " ", "٣", " numbers"]),
        ("qwen35", "   ", &["   "]),
        ("qwen35", "trailing space ", &["trailing", " space", " "]),
        ("qwen35", "été ́A ́́b 5́ !́", &["été", " ́A", " ́́b", " ", "5", "́", " !", "́"]),
        ("qwen35", "日本語のテキスト、abc漢字123kana カナ  5  x", &["日本語のテキスト", "、abc漢字", "1", "2", "3", "kana", " カナ", " ", " ", "5", " ", " x"]),
        ("qwen35", "(hola) .config --flag ¡Eh! #1a \u{200b}\u{200b} x\u{200b}\u{200b}5\u{0001}", &["(hola", ")", " .", "config", " --", "flag", " ¡", "Eh", "!", " #", "1", "a", " \u{200b}\u{200b}", " x", "\u{200b}\u{200b}", "5", "\u{0001}"]),
        ("qwen35", "a  12345 b   \n 6\n\n7 …«sí»", &["a", " ", " ", "1", "2", "3", "4", "5", " b", "   \n", " ", "6", "\n\n", "7", " …«", "sí", "»"]),
        ("qwen35", "カ・カ゛", &["カ", "・カ", "゛"]),
        ("hunyuan-dense", "Hello world's end, I'M here; they'LL see", &["Hello", " world", "'s", " end", ",", " I", "'M", " here", ";", " they", "'LL", " see"]),
        ("hunyuan-dense", "1234567 numbers 3.14159 and 2026-12-22", &["123", "456", "7", " numbers", " ", "3", ".", "141", "59", " and", " ", "202", "6", "-", "12", "-", "22"]),
        ("hunyuan-dense", "  leading spaces\n\n  and   inner   gaps  ", &[" ", " leading", " spaces", "\n\n", " ", " and", "  ", " inner", "  ", " gaps", "  "]),
        ("hunyuan-dense", "tabs\tand\r\nwindows\r\n\r\nlines \n", &["tabs", "\tand", "\r\n", "windows", "\r\n\r\n", "lines", " \n"]),
        ("hunyuan-dense", "¿Qué tal? ¡Ñandú! café naïve", &["¿", "Qué", " tal", "?", " ¡", "Ñandú", "!", " café", " naïve"]),
        ("hunyuan-dense", "日本語のテキスト、句読点。", &["日本語のテキスト", "、", "句読点", "。"]),
        ("hunyuan-dense", "emoji 🦀🔥 mixed!!! ... ---", &["emoji", " 🦀🔥", " mixed", "!!!", " ...", " ---"]),
        ("hunyuan-dense", "a\n\n\nb \t\n c", &["a", "\n\n\n", "b", " \t\n", " c"]),
        ("hunyuan-dense", "x'y 'tis 'Re 'vE", &["x", "'y", " '", "tis", " '", "Re", " '", "vE"]),
        ("hunyuan-dense", "Ⅻ ½ ٣ numbers", &["Ⅻ", " ", "½", " ", "٣", " numbers"]),
        ("hunyuan-dense", "   ", &["   "]),
        ("hunyuan-dense", "trailing space ", &["trailing", " space", " "]),
        ("hunyuan-dense", "été ́A ́́b 5́ !́", &["été", " ́A", " ́́b", " ", "5", "́", " !", "́"]),
        ("hunyuan-dense", "日本語のテキスト、abc漢字123kana カナ  5  x", &["日本語のテキスト", "、", "abc", "漢字", "123", "kana", " ", "カナ", "  ", "5", " ", " x"]),
        ("hunyuan-dense", "(hola) .config --flag ¡Eh! #1a \u{200b}\u{200b} x\u{200b}\u{200b}5\u{0001}", &["(hola", ")", " .", "config", " --", "flag", " ¡", "Eh", "!", " #", "1", "a", " ", "\u{200b}\u{200b}", " x", "\u{200b}\u{200b}", "5", "\u{0001}"]),
        ("hunyuan-dense", "a  12345 b   \n 6\n\n7 …«sí»", &["a", "  ", "123", "45", " b", "   \n", " ", "6", "\n\n", "7", " …«", "sí", "»"]),
        ("hunyuan-dense", "カ・カ゛", &["カ", "・", "カ", "゛"]),
        ("gpt-2", "Hello world's end, I'M here; they'LL see", &["Hello", " world", "'s", " end", ",", " I", "'", "M", " here", ";", " they", "'", "LL", " see"]),
        ("gpt-2", "1234567 numbers 3.14159 and 2026-12-22", &["1234567", " numbers", " 3", ".", "14159", " and", " 2026", "-", "12", "-", "22"]),
        ("gpt-2", "  leading spaces\n\n  and   inner   gaps  ", &[" ", " leading", " spaces", "\n\n ", " and", "  ", " inner", "  ", " gaps", "  "]),
        ("gpt-2", "tabs\tand\r\nwindows\r\n\r\nlines \n", &["tabs", "\t", "and", "\r", "\n", "windows", "\r\n\r", "\n", "lines", " \n"]),
        ("gpt-2", "¿Qué tal? ¡Ñandú! café naïve", &["¿", "Qué", " tal", "?", " ¡", "Ñandú", "!", " café", " naïve"]),
        ("gpt-2", "日本語のテキスト、句読点。", &["日本語のテキスト", "、", "句読点", "。"]),
        ("gpt-2", "emoji 🦀🔥 mixed!!! ... ---", &["emoji", " 🦀🔥", " mixed", "!!!", " ...", " ---"]),
        ("gpt-2", "a\n\n\nb \t\n c", &["a", "\n\n", "\n", "b", " \t\n", " c"]),
        ("gpt-2", "x'y 'tis 'Re 'vE", &["x", "'", "y", " '", "tis", " '", "Re", " '", "vE"]),
        ("gpt-2", "Ⅻ ½ ٣ numbers", &["Ⅻ", " ½", " ٣", " numbers"]),
        ("gpt-2", "   ", &["   "]),
        ("gpt-2", "trailing space ", &["trailing", " space", " "]),
        ("gpt-2", "été ́A ́́b 5́ !́", &["e", "́", "te", "́", " ́", "A", " ́́", "b", " 5", "́", " !́"]),
        ("gpt-2", "日本語のテキスト、abc漢字123kana カナ  5  x", &["日本語のテキスト", "、", "abc漢字", "123", "kana", " カナ", " ", " 5", " ", " x"]),
        ("gpt-2", "(hola) .config --flag ¡Eh! #1a \u{200b}\u{200b} x\u{200b}\u{200b}5\u{0001}", &["(", "hola", ")", " .", "config", " --", "flag", " ¡", "Eh", "!", " #", "1", "a", " \u{200b}\u{200b}", " x", "\u{200b}\u{200b}", "5", "\u{0001}"]),
        ("gpt-2", "a  12345 b   \n 6\n\n7 …«sí»", &["a", " ", " 12345", " b", "   \n", " 6", "\n", "\n", "7", " …«", "sí", "»"]),
        ("gpt-2", "カ・カ゛", &["カ", "・", "カ", "゛"]),
        ("smollm", "Hello world's end, I'M here; they'LL see", &["Hello", " world", "'s", " end", ",", " I", "'", "M", " here", ";", " they", "'", "LL", " see"]),
        ("smollm", "1234567 numbers 3.14159 and 2026-12-22", &["1", "2", "3", "4", "5", "6", "7", " numbers", " ", "3", ".", "1", "4", "1", "5", "9", " and", " ", "2", "0", "2", "6", "-", "1", "2", "-", "2", "2"]),
        ("smollm", "  leading spaces\n\n  and   inner   gaps  ", &[" ", " leading", " spaces", "\n\n ", " and", "  ", " inner", "  ", " gaps", "  "]),
        ("smollm", "tabs\tand\r\nwindows\r\n\r\nlines \n", &["tabs", "\t", "and", "\r", "\n", "windows", "\r\n\r", "\n", "lines", " \n"]),
        ("smollm", "¿Qué tal? ¡Ñandú! café naïve", &["¿", "Qué", " tal", "?", " ¡", "Ñandú", "!", " café", " naïve"]),
        ("smollm", "日本語のテキスト、句読点。", &["日本語のテキスト", "、", "句読点", "。"]),
        ("smollm", "emoji 🦀🔥 mixed!!! ... ---", &["emoji", " 🦀🔥", " mixed", "!!!", " ...", " ---"]),
        ("smollm", "a\n\n\nb \t\n c", &["a", "\n\n", "\n", "b", " \t\n", " c"]),
        ("smollm", "x'y 'tis 'Re 'vE", &["x", "'", "y", " '", "tis", " '", "Re", " '", "vE"]),
        ("smollm", "Ⅻ ½ ٣ numbers", &["Ⅻ", " ", "½", " ", "٣", " numbers"]),
        ("smollm", "   ", &["   "]),
        ("smollm", "trailing space ", &["trailing", " space", " "]),
        ("smollm", "été ́A ́́b 5́ !́", &["e", "́", "te", "́", " ́", "A", " ́́", "b", " ", "5", "́", " !́"]),
        ("smollm", "日本語のテキスト、abc漢字123kana カナ  5  x", &["日本語のテキスト", "、", "abc漢字", "1", "2", "3", "kana", " カナ", "  ", "5", " ", " x"]),
        ("smollm", "(hola) .config --flag ¡Eh! #1a \u{200b}\u{200b} x\u{200b}\u{200b}5\u{0001}", &["(", "hola", ")", " .", "config", " --", "flag", " ¡", "Eh", "!", " #", "1", "a", " \u{200b}\u{200b}", " x", "\u{200b}\u{200b}", "5", "\u{0001}"]),
        ("smollm", "a  12345 b   \n 6\n\n7 …«sí»", &["a", "  ", "1", "2", "3", "4", "5", " b", "   \n ", "6", "\n\n", "7", " …«", "sí", "»"]),
        ("smollm", "カ・カ゛", &["カ", "・", "カ", "゛"]),
        ("falcon3", "Hello world's end, I'M here; they'LL see", &["Hello", " world", "'", "s", " end", ",", " I", "'", "M", " here", ";", " they", "'", "LL", " see"]),
        ("falcon3", "1234567 numbers 3.14159 and 2026-12-22", &["1234567", " numbers", " 3", ".", "14159", " and", " 2026", "-", "12", "-", "22"]),
        ("falcon3", "  leading spaces\n\n  and   inner   gaps  ", &[" ", " leading", " spaces", "\n\n ", " and", "  ", " inner", "  ", " gaps", "  "]),
        ("falcon3", "tabs\tand\r\nwindows\r\n\r\nlines \n", &["tabs", "\t", "and", "\r", "\n", "windows", "\r\n\r", "\n", "lines", " \n"]),
        ("falcon3", "¿Qué tal? ¡Ñandú! café naïve", &["¿", "Qué", " tal", "?", " ", "¡", "Ñandú", "!", " café", " naïve"]),
        ("falcon3", "日本語のテキスト、句読点。", &["日本語のテキスト", "、", "句読点", "。"]),
        ("falcon3", "emoji 🦀🔥 mixed!!! ... ---", &["emoji", " 🦀🔥", " mixed", "!!!", " ", "...", " ", "---"]),
        ("falcon3", "a\n\n\nb \t\n c", &["a", "\n\n", "\n", "b", " \t\n", " c"]),
        ("falcon3", "x'y 'tis 'Re 'vE", &["x", "'", "y", " ", "'", "tis", " ", "'", "Re", " ", "'", "vE"]),
        ("falcon3", "Ⅻ ½ ٣ numbers", &["Ⅻ", " ½", " ٣", " numbers"]),
        ("falcon3", "   ", &["   "]),
        ("falcon3", "trailing space ", &["trailing", " space", " "]),
        ("falcon3", "été ́A ́́b 5́ !́", &["e", "́", "te", "́", " ́", "A", " ́́", "b", " 5", "́", " ", "!", "́"]),
        ("falcon3", "日本語のテキスト、abc漢字123kana カナ  5  x", &["日本語のテキスト", "、", "abc漢字", "123", "kana", " カナ", " ", " 5", " ", " x"]),
        ("falcon3", "(hola) .config --flag ¡Eh! #1a \u{200b}\u{200b} x\u{200b}\u{200b}5\u{0001}", &["(", "hola", ")", " ", ".", "config", " ", "--", "flag", " ", "¡", "Eh", "!", " ", "#", "1", "a", " \u{200b}\u{200b}", " x", "\u{200b}\u{200b}", "5", "\u{0001}"]),
        ("falcon3", "a  12345 b   \n 6\n\n7 …«sí»", &["a", " ", " 12345", " b", "   \n", " 6", "\n", "\n", "7", " ", "…«", "sí", "»"]),
        ("falcon3", "カ・カ゛", &["カ", "・", "カ", "゛"]),
        ("seed-coder", "Hello world's end, I'M here; they'LL see", &["Hello", " world", "'s", " end", ",", " I", "'M", " here", ";", " they", "'LL", " see"]),
        ("seed-coder", "1234567 numbers 3.14159 and 2026-12-22", &["1", "2", "3", "4", "5", "6", "7", " numbers", " ", "3", ".", "1", "4", "1", "5", "9", " and", " ", "2", "0", "2", "6", "-", "1", "2", "-", "2", "2"]),
        ("seed-coder", "  leading spaces\n\n  and   inner   gaps  ", &[" ", " leading", " spaces", "\n\n", " ", " and", "  ", " inner", "  ", " gaps", "  "]),
        ("seed-coder", "tabs\tand\r\nwindows\r\n\r\nlines \n", &["tabs", "\tand", "\r\n", "windows", "\r\n\r\n", "lines", " \n"]),
        ("seed-coder", "¿Qué tal? ¡Ñandú! café naïve", &["¿Qué", " tal", "?", " ¡", "Ñandú", "!", " café", " naïve"]),
        ("seed-coder", "日本語のテキスト、句読点。", &["日本語のテキスト", "、句読点", "。"]),
        ("seed-coder", "emoji 🦀🔥 mixed!!! ... ---", &["emoji", " 🦀🔥", " mixed", "!!!", " ...", " ---"]),
        ("seed-coder", "a\n\n\nb \t\n c", &["a", "\n\n\n", "b", " \t\n", " c"]),
        ("seed-coder", "x'y 'tis 'Re 'vE", &["x", "'y", " '", "tis", " '", "Re", " '", "vE"]),
        ("seed-coder", "Ⅻ ½ ٣ numbers", &["Ⅻ", " ", "½", " ", "٣", " numbers"]),
        ("seed-coder", "   ", &["   "]),
        ("seed-coder", "trailing space ", &["trailing", " space", " "]),
        ("seed-coder", "été ́A ́́b 5́ !́", &["e", "́te", "́", " ́", "A", " ́́", "b", " ", "5", "́", " !́"]),
        ("seed-coder", "日本語のテキスト、abc漢字123kana カナ  5  x", &["日本語のテキスト", "、abc漢字", "1", "2", "3", "kana", " カナ", " ", " ", "5", " ", " x"]),
        ("seed-coder", "(hola) .config --flag ¡Eh! #1a \u{200b}\u{200b} x\u{200b}\u{200b}5\u{0001}", &["(hola", ")", " .", "config", " --", "flag", " ¡", "Eh", "!", " #", "1", "a", " \u{200b}\u{200b}", " x", "\u{200b}\u{200b}", "5", "\u{0001}"]),
        ("seed-coder", "a  12345 b   \n 6\n\n7 …«sí»", &["a", " ", " ", "1", "2", "3", "4", "5", " b", "   \n", " ", "6", "\n\n", "7", " …«", "sí", "»"]),
        ("seed-coder", "カ・カ゛", &["カ", "・カ", "゛"]),
        ("ufakzeka", "Hello world's end, I'M here; they'LL see", &["Hello", " world", "'s", " end", ",", " I", "'M", " here", ";", " they", "'LL", " see"]),
        ("ufakzeka", "1234567 numbers 3.14159 and 2026-12-22", &["1", "2", "3", "4", "5", "6", "7", " numbers", " ", "3", ".", "1", "4", "1", "5", "9", " and", " ", "2", "0", "2", "6", "-", "1", "2", "-", "2", "2"]),
        ("ufakzeka", "  leading spaces\n\n  and   inner   gaps  ", &[" ", " leading", " spaces", "\n\n", " ", " and", "  ", " inner", "  ", " gaps", "  "]),
        ("ufakzeka", "tabs\tand\r\nwindows\r\n\r\nlines \n", &["tabs", "\tand", "\r\n", "windows", "\r\n\r\n", "lines", " \n"]),
        ("ufakzeka", "¿Qué tal? ¡Ñandú! café naïve", &["¿Qué", " tal", "?", " ¡", "Ñandú", "!", " café", " naïve"]),
        ("ufakzeka", "日本語のテキスト、句読点。", &["日本語のテキスト", "、句読点", "。"]),
        ("ufakzeka", "emoji 🦀🔥 mixed!!! ... ---", &["emoji", " 🦀🔥", " mixed", "!!!", " ...", " ---"]),
        ("ufakzeka", "a\n\n\nb \t\n c", &["a", "\n\n\n", "b", " \t\n", " c"]),
        ("ufakzeka", "x'y 'tis 'Re 'vE", &["x", "'y", " '", "tis", " '", "Re", " '", "vE"]),
        ("ufakzeka", "Ⅻ ½ ٣ numbers", &["Ⅻ", " ", "½", " ", "٣", " numbers"]),
        ("ufakzeka", "   ", &["   "]),
        ("ufakzeka", "trailing space ", &["trailing", " space", " "]),
        ("ufakzeka", "été ́A ́́b 5́ !́", &["e", "́te", "́", " ́", "A", " ́́", "b", " ", "5", "́", " !́"]),
        ("ufakzeka", "日本語のテキスト、abc漢字123kana カナ  5  x", &["日本語のテキスト", "、abc漢字", "1", "2", "3", "kana", " カナ", " ", " ", "5", " ", " x"]),
        ("ufakzeka", "(hola) .config --flag ¡Eh! #1a \u{200b}\u{200b} x\u{200b}\u{200b}5\u{0001}", &["(hola", ")", " .", "config", " --", "flag", " ¡", "Eh", "!", " #", "1", "a", " \u{200b}\u{200b}", " x", "\u{200b}\u{200b}", "5", "\u{0001}"]),
        ("ufakzeka", "a  12345 b   \n 6\n\n7 …«sí»", &["a", " ", " ", "1", "2", "3", "4", "5", " b", "   \n", " ", "6", "\n\n", "7", " …«", "sí", "»"]),
        ("ufakzeka", "カ・カ゛", &["カ", "・カ", "゛"]),
        ("minicpm5", "Hello world's end, I'M here; they'LL see", &["Hello", " world", "'s", " end", ",", " I", "'M", " here", ";", " they", "'LL", " see"]),
        ("minicpm5", "1234567 numbers 3.14159 and 2026-12-22", &["123", "456", "7", " numbers", " ", "3", ".", "141", "59", " and", " ", "202", "6", "-", "12", "-", "22"]),
        ("minicpm5", "  leading spaces\n\n  and   inner   gaps  ", &[" ", " leading", " spaces", "\n\n", " ", " and", "  ", " inner", "  ", " gaps", "  "]),
        ("minicpm5", "tabs\tand\r\nwindows\r\n\r\nlines \n", &["tabs", "\tand", "\r\n", "windows", "\r\n\r\n", "lines", " \n"]),
        ("minicpm5", "¿Qué tal? ¡Ñandú! café naïve", &["¿Qué", " tal", "?", " ¡", "Ñandú", "!", " café", " naïve"]),
        ("minicpm5", "日本語のテキスト、句読点。", &["日本語のテキスト", "、句読点", "。"]),
        ("minicpm5", "emoji 🦀🔥 mixed!!! ... ---", &["emoji", " 🦀🔥", " mixed", "!!!", " ...", " ---"]),
        ("minicpm5", "a\n\n\nb \t\n c", &["a", "\n\n\n", "b", " \t\n", " c"]),
        ("minicpm5", "x'y 'tis 'Re 'vE", &["x", "'y", " '", "tis", " '", "Re", " '", "vE"]),
        ("minicpm5", "Ⅻ ½ ٣ numbers", &["Ⅻ", " ", "½", " ", "٣", " numbers"]),
        ("minicpm5", "   ", &["   "]),
        ("minicpm5", "trailing space ", &["trailing", " space", " "]),
        ("minicpm5", "été ́A ́́b 5́ !́", &["e", "́te", "́", " ́", "A", " ́́", "b", " ", "5", "́", " !́"]),
        ("minicpm5", "日本語のテキスト、abc漢字123kana カナ  5  x", &["日本語のテキスト", "、abc漢字", "123", "kana", " カナ", "  ", "5", " ", " x"]),
        ("minicpm5", "(hola) .config --flag ¡Eh! #1a \u{200b}\u{200b} x\u{200b}\u{200b}5\u{0001}", &["(hola", ")", " .", "config", " --", "flag", " ¡", "Eh", "!", " #", "1", "a", " \u{200b}\u{200b}", " x", "\u{200b}\u{200b}", "5", "\u{0001}"]),
        ("minicpm5", "a  12345 b   \n 6\n\n7 …«sí»", &["a", "  ", "123", "45", " b", "   \n", " ", "6", "\n\n", "7", " …«", "sí", "»"]),
        ("minicpm5", "カ・カ゛", &["カ", "・カ", "゛"]),
        ("viking", "Hello world's end, I'M here; they'LL see", &["Hello", " world's", " end", ",", " I'M", " here;", " they'LL", " see"]),
        ("viking", "1234567 numbers 3.14159 and 2026-12-22", &["1", "2", "3", "4", "5", "6", "7", " numbers", " ", "3", ".", "1", "4", "1", "5", "9", " and", " ", "2", "0", "2", "6", "-", "1", "2", "-", "2", "2"]),
        ("viking", "  leading spaces\n\n  and   inner   gaps  ", &[" ", " leading", " spaces", "\n\n ", " and", "  ", " inner", "  ", " gaps", "  "]),
        ("viking", "tabs\tand\r\nwindows\r\n\r\nlines \n", &["tabs", "\t", "and", "\r\n", "windows", "\r\n\r\n", "lines", " \n"]),
        ("viking", "¿Qué tal? ¡Ñandú! café naïve", &["¿Qué", " tal", "?", " ¡Ñandú", "!", " café", " naïve"]),
        ("viking", "日本語のテキスト、句読点。", &["日本語のテキスト", "、", "句読点", "。"]),
        ("viking", "emoji 🦀🔥 mixed!!! ... ---", &["emoji", " 🦀🔥", " mixed", "!!! ...", " ---"]),
        ("viking", "a\n\n\nb \t\n c", &["a", "\n\n\n", "b", " \t\n", " c"]),
        ("viking", "x'y 'tis 'Re 'vE", &["x'y", " 'tis", " 'Re", " 'vE"]),
        ("viking", "Ⅻ ½ ٣ numbers", &["Ⅻ", " ", "½", " ", "٣", " numbers"]),
        ("viking", "   ", &["   "]),
        ("viking", "trailing space ", &["trailing", " space", " "]),
        ("viking", "été ́A ́́b 5́ !́", &["été", " ́A", " ́́b", " ", "5", "́", " !", "́"]),
        ("viking", "日本語のテキスト、abc漢字123kana カナ  5  x", &["日本語のテキスト", "、", "abc漢字", "1", "2", "3", "kana", " カナ", " ", " ", "5", " ", " x"]),
        ("viking", "(hola) .config --flag ¡Eh! #1a \u{200b}\u{200b} x\u{200b}\u{200b}5\u{0001}", &["(", "hola", ") .", "config", " --flag", " ¡Eh", "!", " #", "1", "a", " \u{200b}\u{200b}", " x\u{200b}\u{200b}", "5", "\u{0001}"]),
        ("viking", "a  12345 b   \n 6\n\n7 …«sí»", &["a", " ", " ", "1", "2", "3", "4", "5", " b", "   \n", " ", "6", "\n\n", "7", " …", "«sí»"]),
        ("viking", "カ・カ゛", &["カ・カ゛"]),
        ("deepseek-coder", "Hello world's end, I'M here; they'LL see", &["Hello", " world", "'", "s", " end", ",", " I", "'", "M", " here", ";", " they", "'", "LL", " see"]),
        ("deepseek-coder", "1234567 numbers 3.14159 and 2026-12-22", &["1", "2", "3", "4", "5", "6", "7", " numbers", " ", "3", ".", "1", "4", "1", "5", "9", " and", " ", "2", "0", "2", "6", "-", "1", "2", "-", "2", "2"]),
        ("deepseek-coder", "  leading spaces\n\n  and   inner   gaps  ", &[" ", " leading", " spaces", "\n", "\n", " ", " and", "  ", " inner", "  ", " gaps", "  "]),
        ("deepseek-coder", "tabs\tand\r\nwindows\r\n\r\nlines \n", &["tabs", "\tand", "\r", "\n", "windows", "\r", "\n", "\r", "\n", "lines", " ", "\n"]),
        ("deepseek-coder", "¿Qué tal? ¡Ñandú! café naïve", &["¿", "Qué", " tal", "?", " ¡", "Ñandú", "!", " café", " naïve"]),
        ("deepseek-coder", "日本語のテキスト、句読点。", &["日本語のテキスト", "、", "句読点", "。"]),
        ("deepseek-coder", "emoji 🦀🔥 mixed!!! ... ---", &["emoji", " 🦀🔥", " mixed", "!!!", " ...", " ---"]),
        ("deepseek-coder", "a\n\n\nb \t\n c", &["a", "\n", "\n", "\n", "b", " \t", "\n", " c"]),
        ("deepseek-coder", "x'y 'tis 'Re 'vE", &["x", "'", "y", " '", "tis", " '", "Re", " '", "vE"]),
        ("deepseek-coder", "Ⅻ ½ ٣ numbers", &["Ⅻ", " ", "½", " ", "٣", " numbers"]),
        ("deepseek-coder", "   ", &["   "]),
        ("deepseek-coder", "trailing space ", &["trailing", " space", " "]),
        ("deepseek-coder", "été ́A ́́b 5́ !́", &["e", "́", "te", "́ ́", "A", " ́́", "b", " ", "5", "́", " !", "́"]),
        ("deepseek-coder", "日本語のテキスト、abc漢字123kana カナ  5  x", &["日本語のテキスト", "、", "abc", "漢字", "1", "2", "3", "kana", " ", "カナ", "  ", "5", " ", " x"]),
        ("deepseek-coder", "(hola) .config --flag ¡Eh! #1a \u{200b}\u{200b} x\u{200b}\u{200b}5\u{0001}", &["(", "hola", ")", " .", "config", " --", "flag", " ¡", "Eh", "!", " #", "1", "a", " ", "\u{200b}\u{200b}", " x", "\u{200b}\u{200b}", "5", "\u{0001}"]),
        ("deepseek-coder", "a  12345 b   \n 6\n\n7 …«sí»", &["a", "  ", "1", "2", "3", "4", "5", " b", "   ", "\n", " ", "6", "\n", "\n", "7", " ", "…", "«", "sí", "»"]),
        ("deepseek-coder", "カ・カ゛", &["カ", "・", "カ", "゛"]),
        ("deepseek-llm", "Hello world's end, I'M here; they'LL see", &["Hello", " world", "'", "s", " end", ",", " I", "'", "M", " here", ";", " they", "'", "LL", " see"]),
        ("deepseek-llm", "1234567 numbers 3.14159 and 2026-12-22", &["1", "2", "3", "4", "5", "6", "7", " numbers", " ", "3", ".", "1", "4", "1", "5", "9", " and", " ", "2", "0", "2", "6", "-", "1", "2", "-", "2", "2"]),
        ("deepseek-llm", "  leading spaces\n\n  and   inner   gaps  ", &[" ", " leading", " spaces", "\n", "\n", " ", " and", "  ", " inner", "  ", " gaps", "  "]),
        ("deepseek-llm", "tabs\tand\r\nwindows\r\n\r\nlines \n", &["tabs", "\tand", "\r", "\n", "windows", "\r", "\n", "\r", "\n", "lines", " ", "\n"]),
        ("deepseek-llm", "¿Qué tal? ¡Ñandú! café naïve", &["¿", "Qu", "é", " tal", "?", " ¡", "Ñ", "and", "ú", "!", " caf", "é", " na", "ï", "ve"]),
        ("deepseek-llm", "日本語のテキスト、句読点。", &["日本語のテキスト", "、", "句読点", "。"]),
        ("deepseek-llm", "emoji 🦀🔥 mixed!!! ... ---", &["emoji", " 🦀🔥", " mixed", "!!!", " ...", " ---"]),
        ("deepseek-llm", "a\n\n\nb \t\n c", &["a", "\n", "\n", "\n", "b", " \t", "\n", " c"]),
        ("deepseek-llm", "x'y 'tis 'Re 'vE", &["x", "'", "y", " '", "tis", " '", "Re", " '", "vE"]),
        ("deepseek-llm", "Ⅻ ½ ٣ numbers", &["Ⅻ", " ", "½", " ", "٣", " numbers"]),
        ("deepseek-llm", "   ", &["   "]),
        ("deepseek-llm", "trailing space ", &["trailing", " space", " "]),
        ("deepseek-llm", "été ́A ́́b 5́ !́", &["e", "́", "te", "́ ́", "A", " ́́", "b", " ", "5", "́", " !", "́"]),
        ("deepseek-llm", "日本語のテキスト、abc漢字123kana カナ  5  x", &["日本語のテキスト", "、", "abc", "漢字", "1", "2", "3", "kana", " ", "カナ", "  ", "5", " ", " x"]),
        ("deepseek-llm", "(hola) .config --flag ¡Eh! #1a \u{200b}\u{200b} x\u{200b}\u{200b}5\u{0001}", &["(", "hola", ")", " .", "config", " --", "flag", " ¡", "Eh", "!", " #", "1", "a", " ", "\u{200b}\u{200b}", " x", "\u{200b}\u{200b}", "5", "\u{0001}"]),
        ("deepseek-llm", "a  12345 b   \n 6\n\n7 …«sí»", &["a", "  ", "1", "2", "3", "4", "5", " b", "   ", "\n", " ", "6", "\n", "\n", "7", " ", "…", "«", "s", "í", "»"]),
        ("deepseek-llm", "カ・カ゛", &["カ・カ゛"]),
    ];

    #[test]
    fn pre_tokenizer_splits_as_the_regex() {
        for &(pre, text, want) in CASES {
            assert_eq!(cut(text, steps(pre).unwrap()), want, "{pre} {text:?}");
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
        let mut parts: Vec<String> = word.bytes().map(|b| byte_char[b as usize].unwrap().to_string()).collect();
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
