//! `tokenizer.json` of Hugging Face in the keys of GGUF: byte-level BPE, the BPE of SentencePiece
//! (LLaMA 2, Mistral and Gemma), its Unigram (T5, XLM-RoBERTa) and WordPiece (BERT).

use crate::tokenizer::MASKS;
use crate::{Metadata, Tokenizer, bad, read_json};
use forja::Result;
use forja::io::gguf::Value;
use forja::io::{Piece, PieceKind, sentence_pieces};
use serde_json::{Value as Json, json};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

/// Stands for a space inside the tokens of SentencePiece.
const SPACE: &str = "\u{2581}";

// Types of tokens in GGUF.
const NORMAL: i32 = 1;
const UNKNOWN: i32 = 2;
const CONTROL: i32 = 3;
const USER_DEFINED: i32 = 4;
const UNUSED: i32 = 5;
const BYTE: i32 = 6;

impl Tokenizer {
    /// From a directory of Hugging Face, with `tokenizer.json` or with `vocab.json` and
    /// `merges.txt`.
    pub fn from_hugging_face(dir: &Path) -> Result<Tokenizer> {
        let path = dir.join("tokenizer_config.json");
        let about = if path.is_file() { read_json(&path)? } else { Json::Null };
        Tokenizer::from_metadata(&tokenizer(dir, &about, &Json::Null)?)
    }
}

/// The tokenizer of a directory in the keys of GGUF.
pub fn tokenizer(dir: &Path, about: &Json, config: &Json) -> Result<Metadata> {
    // That of Qwen4 is code in Python, and the same as a file is apart.
    let apart = dir.join("tokenizer-compat");
    if !dir.join("tokenizer.json").is_file() && apart.join("tokenizer.json").is_file() {
        let path = apart.join("tokenizer_config.json");
        let mut about = if path.is_file() { read_json(&path)? } else { about.clone() };
        if let Ok(template) = std::fs::read_to_string(apart.join("chat_template.jinja")) {
            about["chat_template"] = template.into();
        }
        return tokenizer(&apart, &about, config);
    }
    let file = tokenizer_json(dir, about)?;
    // `tokenizer.json` has the order in which pieces are joined, but not their scores.
    let path = dir.join("tokenizer.model");
    let sentencepiece = file["model"]["byte_fallback"] == true && path.is_file();
    let pieces = if sentencepiece { sentence_pieces(&path)? } else { Vec::new() };
    tokenizer_metadata(&file, about, config, &pieces)
}

/// `tokenizer.json`, or the same made of the older `vocab.json`, `merges.txt` and
/// `tokenizer_config.json`, which is `about`. Those do not say how to cut text into words, so only
/// the tokenizer of Qwen is known.
fn tokenizer_json(dir: &Path, about: &Json) -> Result<Json> {
    let path = dir.join("tokenizer.json");
    if path.is_file() || !dir.join("vocab.json").is_file() {
        return read_json(&path);
    }
    let class = about["tokenizer_class"].as_str().unwrap_or("of an unknown class");
    // That of Dream is a copy of it.
    if !class.starts_with("Qwen2Tokenizer") && class != "DreamTokenizer" {
        return Err(bad(format!("a tokenizer {class} without tokenizer.json is not supported")));
    }
    let path = dir.join("merges.txt");
    let merges = std::fs::read_to_string(&path);
    let merges = merges.map_err(|e| bad(format!("{}: {e}", path.display())))?;
    let merges = merges.lines().filter(|l| !l.is_empty() && !l.starts_with("#version"));
    let added = about["added_tokens_decoder"].as_object().into_iter().flatten();
    let added = added.map(|(id, token)| {
        let id: u64 = id.parse().map_err(|_| bad(format!("added token {id:?} is not a number")))?;
        Ok(json!({"id": id, "content": token["content"], "special": token["special"]}))
    });
    Ok(json!({
        "added_tokens": added.collect::<Result<Vec<_>>>()?,
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": SPLITS[0].0}}, {"type": "ByteLevel", "use_regex": false}]},
        "model": {"type": "BPE", "vocab": read_json(&dir.join("vocab.json"))?,
            "merges": merges.collect::<Vec<_>>()},
    }))
}

/// The regular expressions that cut text into words, and llama.cpp's names for them. Where there are
/// several, one in each line, each one cuts what the ones before left.
const SPLITS: [(&str, &str); 23] = [
    (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        "qwen2",
    ),
    (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        "llama-bpe",
    ),
    (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        "qwen35",
    ),
    (
        "\\p{N}{1,3}\n\
         [一-龥぀-ゟ゠-ヿ]+\n\
         [!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|\
         [^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+",
        "hunyuan-dense",
    ),
    (
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        "tekken",
    ),
    (
        "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+",
        "gpt-2",
    ),
    (
        "\\p{N}\n\
         's|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+",
        "smollm",
    ),
    (
        "punctuation\n\
         's|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+\n\
         \\p{N}",
        "falcon3",
    ),
    (
        "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1}| ?[^\\s\\p{L}\\p{N}\r\n]+|\\s*[\r\n]+|\\s+(?!\\S)|\\s+",
        "seed-coder",
    ),
    (
        "[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
        "ufakzeka",
    ),
    (
        "\\p{N}{1,3}\n\
         (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}+| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
        "minicpm5",
    ),
    (
        " ?[^(\\s|[.,!?…。，、।۔،])]+\n\
         \\p{N}",
        "viking",
    ),
    (
        "[\r\n]\n\
         \\s?\\p{L}+\n\
         \\s?\\p{P}+\n\
         [一-龥ࠀ-一가-\u{d7ff}]+\n\
         \\p{N}",
        "deepseek-coder",
    ),
    (
        "[\r\n]\n\
         \\s?[A-Za-zµÀ-ÖØ-öø-ƺƼ-ƿǄ-ʓʕ-ʯͰ-ͳͶͷͻ-ͽͿΆΈ-ΊΌΎ-ΡΣ-ϵϷ-ҁҊ-ԯԱ-ՖႠ-ჅᎠ-Ᏽᏸ-ᏽᲐ-ᲺᲽ-Ჿᴀ-ᴫᵫ-ᵷᵹ-ᶚḀ-ἕἘ-Ἕἠ-ὅὈ-Ὅὐ-ὗὙὛὝὟ-ώᾀ-ᾴᾶ-ᾼιῂ-ῄῆ-ῌῐ-ΐῖ-Ίῠ-Ῥῲ-ῴῶ-ῼℂℇℊ-ℓℕℙ-ℝℤΩℨK-ℭℯ-ℴℹℼ-ℿⅅ-ⅉⅎↃↄⰀ-ⱻⱾ-ⳤⳫ-ⳮⳲⳳꙀ-ꙭꚀ-ꚛꜢ-ꝯꝱ-ꞇꞋ-ꞎꭰ-ꮿﬀ-ﬆﬓ-ﬗＡ-Ｚａ-ｚ𐐀-𐑏𐒰-𐓓𐓘-𐓻𐲀-𐲲𐳀-𐳲𑢠-𑣟𞤀-𞥃]+\n\
         \\s?[!-/:-~！-／：-～‘-‟\u{3000}-。]+\n\
         \\s+$\n\
         [一-龥ࠀ-一가-\u{d7ff}]+\n\
         \\p{N}",
        "deepseek-llm",
    ),
    // The same as `qwen2`, in other words.
    (
        "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+",
        "stablelm2",
    ),
    (
        r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+",
        "bailingmoe",
    ),
    (
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        "gpt-4o",
    ),
    (
        "\\d{1,3}(?=(?:\\d{3})*\\b)\n\
         [^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
        "tiny_aya",
    ),
    (
        "punctuation\n\
         [^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+\n\
         [0-9]",
        "falcon-h1",
    ),
    (
        "punctuation\n\
         's|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+\n\
         \\p{N}+\n\
         [0-9][0-9][0-9]",
        "falcon",
    ),
    (" ?[^(\\s|[.,!?…。，、।۔،])]+", "bloom"),
    (
        "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?(?:\\p{L}\\p{M}*(?: \\p{L}\\p{M}*)*)+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]?|\\s*[\\r\\n]|\\s+(?!\\S)|\\s+",
        "exaone-moe",
    ),
    (
        "\\p{N}{1,3}\n\
         [一-龥぀-ゟ゠-ヿ]+\n\
         [^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?| ?[\\p{P}\\p{S}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
        "flint",
    ),
];

/// The regular expression that a step of byte-level BPE cuts text by, as in [`SPLITS`].
fn cut(step: &Json) -> Result<Option<&str>> {
    let kind = step["type"].as_str();
    Ok(match kind {
        Some("Split") if step["pattern"]["Regex"].is_string() => step["pattern"]["Regex"].as_str(),
        Some("Digits") => Some(if step["individual_digits"] == true { r"\p{N}" } else { r"\p{N}+" }),
        Some("Punctuation") if step["behavior"] == "Contiguous" => Some("punctuation"),
        Some("ByteLevel") => (step["use_regex"] != false).then_some(SPLITS[5].0),
        _ => return Err(wrong(format!("pre-tokenizer {step} is not supported"))),
    })
}

/// Every object in `part` of `tokenizer.json`, whose parts may be sequences of others.
fn steps<'a>(part: &'a Json, list: &str) -> Vec<&'a Json> {
    match part[list].as_array() {
        Some(all) => all.iter().flat_map(|p| steps(p, list)).collect(),
        None if part.is_null() => Vec::new(),
        None => vec![part],
    }
}

fn wrong(why: impl std::fmt::Display) -> forja::Error {
    bad(format!("tokenizer.json: {why}"))
}

/// Where a tokenizer of SentencePiece puts a space that the text does not have: whether it does, and
/// `tokenizer.ggml.metaspace_prepend_scheme`. Without the latter, before each stretch of text
/// between special tokens.
fn space_prefix(file: &Json, about: &Json, config: &Json) -> Result<(bool, Option<&'static str>)> {
    let (mut escaped, mut prefix) = (false, (false, None));
    for step in steps(&file["normalizer"], "normalizers") {
        match step["type"].as_str() {
            Some("Replace") if step["pattern"]["String"] == " " && step["content"] == SPACE => {
                escaped = true;
            }
            Some("Prepend") if step["prepend"] == SPACE => {
                // transformers 5 makes these again from their class, for `llama` alone.
                let class = about["tokenizer_class"].as_str().unwrap_or_default();
                let made = class.starts_with("LlamaTokenizer") && config["model_type"] == "llama";
                let legacy = about["legacy"] == true;
                prefix = (true, made.then_some(if legacy { "always" } else { "first" }));
            }
            _ => return Err(wrong(format!("normalizer {step} is not supported"))),
        }
    }
    for step in steps(&file["pre_tokenizer"], "pretokenizers") {
        match step["type"].as_str() {
            // It cuts nothing: the spaces are no longer there.
            Some("Split") if step["pattern"]["String"] == " " && escaped => {}
            Some("Metaspace") if step["replacement"] == SPACE && step["split"] == false => {
                escaped = true;
                prefix = match step["prepend_scheme"].as_str() {
                    Some("first") => (true, Some("first")),
                    Some("always") => (true, Some("always")),
                    Some("never") => (false, Some("never")),
                    _ => return Err(wrong(format!("pre-tokenizer {step} is not supported"))),
                }
            }
            _ => return Err(wrong(format!("pre-tokenizer {step} is not supported"))),
        }
    }
    match escaped {
        true => Ok(prefix),
        false => Err(wrong(format!("spaces that do not become {SPACE:?} are not supported"))),
    }
}

/// The score of each token from the order of the merges, for directories without `tokenizer.model`.
/// Fails if joining by scores is not the same as joining by that order.
fn scores_of_merges(
    vocabulary: &serde_json::Map<String, Json>,
    added: &HashSet<&str>,
    merges: &[(String, String)],
) -> Result<HashMap<String, f32>> {
    let mut ranks: HashMap<String, (usize, usize, usize)> = HashMap::new();
    for (rank, (a, b)) in merges.iter().enumerate() {
        let (_, last, count) = ranks.entry(format!("{a}{b}")).or_insert((rank, rank, 0));
        (*last, *count) = (rank, *count + 1);
    }
    let not = |why: String| wrong(format!("{why}, unlike in SentencePiece"));
    for (token, &(first, last, count)) in &ranks {
        // Runs of one character come out the same.
        let mut chars = token.chars();
        let run = chars.next().is_some_and(|first| chars.all(|c| c == first));
        if last - first + 1 != count && !run {
            return Err(not(format!("the merges that make {token:?} are not together")));
        }
    }
    let known: HashSet<(&str, &str)> = merges.iter().map(|(a, b)| (&a[..], &b[..])).collect();
    for token in vocabulary.keys().filter(|t| !added.contains(&t[..])) {
        for (at, _) in token.char_indices().skip(1) {
            let (a, b) = token.split_at(at);
            if vocabulary.contains_key(a) && vocabulary.contains_key(b) && !known.contains(&(a, b)) {
                return Err(not(format!("{a:?} and {b:?} are never joined")));
            }
        }
    }
    Ok(ranks.into_iter().map(|(token, (first, ..))| (token, -(first as f32))).collect())
}

/// Whether `piece` is the byte that `token` is: `<0x09>` in the `tokenizer.model` of the first Gemma is
/// a tab in its `tokenizer.json`.
fn is_byte(piece: &str, token: &str) -> bool {
    crate::tokenizer::byte_of(piece).is_some_and(|b| token.as_bytes() == [b])
}

/// Those of Gemma 4 that its converter shows, for who reads the answer to tell its parts.
const SHOWN: [&str; 7] = ["<|channel>", "<channel|>", "<|tool_call>", "<tool_call|>", "<|tool_response>", "<tool_response|>", "<|\"|>"];

/// Tokens that llama.cpp's converter takes as special although some files do not say so.
fn looks_special(token: &str) -> bool {
    let between = |a: &str, b: &str| token.starts_with(a) && token.ends_with(b);
    matches!(token, "<pad>" | "<mask>" | "<2mass>" | "[@BOS@]")
        || between("<|", "|>")
        || between("<｜", "｜>")
        || between("<unused", ">")
}

/// `tokenizer.json` in the keys of GGUF, with `tokenizer_config.json` in `about` and the pieces of
/// `tokenizer.model`, if there is one.
fn tokenizer_metadata(
    file: &Json,
    about: &Json,
    config: &Json,
    pieces: &[Piece],
) -> Result<Metadata> {
    let model = &file["model"];
    // Files of older versions do not say which it is.
    if model["type"] == "WordPiece" || model["max_input_chars_per_word"].is_number() {
        return wordpiece(file, about, config);
    }
    if model["type"] == "Unigram" || model["vocab"].is_array() {
        return unigram(file, about, config);
    }
    let bytes = steps(&file["pre_tokenizer"], "pretokenizers");
    let byte_level = bytes.iter().any(|p| p["type"] == "ByteLevel");
    let sentencepiece = !byte_level && model["byte_fallback"] == true;
    // Over characters, in words that have no spaces.
    let bare = bytes.len() == 1 && bytes[0]["type"] == "Whitespace";
    if model["type"] != "BPE" || !(byte_level || sentencepiece || bare) {
        return Err(wrong("only byte-level BPE, that of SentencePiece or of words, Unigram and WordPiece are supported"));
    }

    let merges = model["merges"].as_array().ok_or_else(|| wrong("no merges"))?;
    let merge = |m: &Json| match (m.as_str(), m[0].as_str(), m[1].as_str()) {
        (Some(both), ..) => both.split_once(' ').map(|(a, b)| (a.to_string(), b.to_string())),
        (_, Some(a), Some(b)) => Some((a.to_string(), b.to_string())),
        _ => None,
    };
    let merge = |m: &Json| merge(m).ok_or_else(|| wrong(format!("merge {m}")));
    // Not made if nobody needs them: Gemma has half a million.
    let merges = || merges.iter().map(merge).collect::<Result<Vec<_>>>();

    let vocabulary = model["vocab"].as_object().ok_or_else(|| wrong("no vocabulary"))?;
    let mut added = file["added_tokens"].as_array().cloned().unwrap_or_default();
    // Those of Qwen3.5 are not all in `tokenizer.json`.
    let mut described = HashSet::new();
    for (id, token) in about["added_tokens_decoder"].as_object().into_iter().flatten() {
        let id = id.parse::<u64>().map_err(|_| wrong("an added token without a number"))?;
        described.insert(id);
        if !added.iter().any(|t| t["id"] == id) {
            let mut token = token.clone();
            token["id"] = id.into();
            added.push(token);
        }
    }
    let number = |id: &Json| id.as_u64().ok_or_else(|| wrong("a token without a number"));
    let mut extra = Vec::with_capacity(added.len());
    for t in &added {
        let text = t["content"].as_str().ok_or_else(|| wrong("an added token without text"))?;
        extra.push((number(&t["id"])?, text, t["special"] == true || looks_special(text)));
    }
    let extra_ids: HashSet<u64> = extra.iter().map(|t| t.0).collect();

    // In Gemma 4 only the order of the merges joins the pieces right. llama.cpp has no name for the others like it.
    let mut marked = false;
    type Score<'a> = Box<dyn Fn(u64, &str) -> f32 + 'a>;
    let mut score_of: Score = Box::new(|_, _| 0.0);
    let mut pieces = pieces;
    if sentencepiece {
        let piece = |id: &Json| pieces.get(id.as_u64()? as usize);
        let same = |(token, id): (&String, &Json)| {
            id.as_u64().is_some_and(|id| extra_ids.contains(&id))
                || piece(id).is_some_and(|p| p.text == *token || is_byte(&p.text, token))
        };
        if !vocabulary.iter().all(same) {
            // From another vocabulary, or there is none.
            pieces = &[];
        }
        score_of = if pieces.is_empty() {
            let (texts, merges) = (extra.iter().map(|t| t.1).collect(), merges()?);
            match scores_of_merges(vocabulary, &texts, &merges) {
                Ok(scores) => {
                    let least = -(merges.len() as f32);
                    Box::new(move |_, token| scores.get(token).copied().unwrap_or(least))
                }
                Err(why) => {
                    let gemma = extra.iter().any(|t| t.1 == "<|tool_response>");
                    if !gemma || space_prefix(file, about, config)?.0 || model["ignore_merges"] == true {
                        return Err(why);
                    }
                    marked = true;
                    score_of
                }
            }
        } else {
            Box::new(|id, _| pieces[id as usize].score)
        };
    }

    // One for each row of the table of embeddings, which may have more or, as in Gemma 3, fewer.
    let mut size = config["vocab_size"].as_u64().unwrap_or(0);
    if size == 0 {
        for id in vocabulary.values() {
            size = size.max(number(id)?.saturating_add(1));
        }
        size = extra_ids.iter().fold(size, |size, id| size.max(id.saturating_add(1)));
    }
    if size > 1 << 24 {
        return Err(wrong("numbers of tokens too large"));
    }
    let mut all: Vec<(String, i32, f32)> =
        (0..size).map(|i| (format!("[PAD{i}]"), UNUSED, -10000.0)).collect();
    let mut ids = BTreeMap::new();
    let unknown = model["unk_token"].as_str();
    for (token, id) in vocabulary {
        let id = number(id)?;
        if extra_ids.contains(&id) || id >= size {
            continue;
        }
        let token = match pieces.get(id as usize) {
            Some(p) if is_byte(&p.text, token) => &p.text,
            _ => token,
        };
        let kind = match sentencepiece {
            true if Some(&token[..]) == unknown => UNKNOWN,
            true if crate::tokenizer::byte_of(token).is_some() => BYTE,
            _ => NORMAL,
        };
        all[id as usize] = (token.clone(), kind, score_of(id, token));
        ids.insert(&token[..], id);
    }
    for (id, text, special) in extra.into_iter().filter(|t| t.0 < size) {
        // As the converter, which marks only those of `tokenizer_config.json`.
        let piece = pieces.get(id as usize).filter(|_| !described.contains(&id));
        all[id as usize] = match piece {
            Some(p) if matches!(p.kind, PieceKind::Unknown | PieceKind::Control) => {
                (text.into(), p.kind as i32, p.score)
            }
            _ if special && !(marked && SHOWN.contains(&text)) => (text.into(), CONTROL, -1000.0),
            _ => (text.replace(SPACE, " "), USER_DEFINED, -1000.0),
        };
        ids.insert(text, id);
    }

    // As text, or as an object that describes it.
    let named = |key: &str| {
        let token = &about[key];
        let text = token.as_str().or(token["content"].as_str())?;
        ids.get(text).copied()
    };
    // A template that starts with a special token is what adds BOS. Models that read whole texts, such as RoBERTa,
    // close them with their separator.
    let (mut first, mut closing, mut end, mut roberta) = (None, None, None, false);
    for step in steps(&file["post_processor"], "processors") {
        let special = |part: Option<&Json>| ids.get(part?["SpecialToken"]["id"].as_str()?).copied();
        if step["type"] == "RobertaProcessing" {
            (first, closing, roberta) = (step["cls"][1].as_u64(), step["sep"][1].as_u64(), true);
        } else if let Some(all) = step["single"].as_array() {
            first = first.or(special(all.first()));
            let last = special(all.last().filter(|_| all.len() > 1));
            closing = closing.or(last.filter(|&id| Some(id) == named("sep_token")));
            // Of the models that give vectors, whose end may not be that of what they write.
            end = last.filter(|_| closing.is_none());
        }
    }
    // Several in LLaMA 3. The tokenizer knows the others by their names.
    let number = |key: &str| config[key].as_u64().or(config[key][0].as_u64());
    let special = [
        ("bos_token_id", first.or(named("bos_token")).or(number("bos_token_id"))),
        ("eos_token_id", end.or(named("eos_token")).or(number("eos_token_id"))),
        ("eot_token_id", end.and(named("eos_token"))),
        ("unknown_token_id", named("unk_token")),
        ("padding_token_id", named("pad_token").or(number("pad_token_id"))),
        ("seperator_token_id", closing),
    ];

    let mut out = Metadata::new();
    let mut put = |key: &str, v: Value| out.insert(format!("tokenizer.ggml.{key}"), v);
    put("add_sep_token", Value::Bool(closing.is_some()));
    // llama.cpp closes a text of BPE only with this one.
    if end.is_some() || closing.is_some() && closing == named("eos_token").or(number("eos_token_id")) {
        put("add_eos_token", Value::Bool(true));
    }
    if marked {
        // llama.cpp always puts the first token before the texts of these.
        first = first.or(named("bos_token"));
        put("model", Value::String("gemma4".into()));
        put("add_space_prefix", Value::Bool(false));
        put("merges", Value::Array(merges()?.into_iter().map(|(a, b)| Value::String(format!("{a} {b}"))).collect()));
    } else if sentencepiece {
        let (prefix, scheme) = space_prefix(file, about, config)?;
        put("model", Value::String("llama".into()));
        put("pre", Value::String("default".into()));
        put("scores", Value::Array(all.iter().map(|t| Value::F32(t.2)).collect()));
        put("add_space_prefix", Value::Bool(prefix));
        if let Some(scheme) = scheme {
            put("metaspace_prepend_scheme", Value::String(scheme.into()));
        }
    } else if bare {
        let of = |key: &str| model[key].as_str().is_some_and(|text| !text.is_empty()) || model[key] == true;
        if ["continuing_subword_prefix", "end_of_word_suffix", "fuse_unk", "ignore_merges"].iter().any(|key| of(key)) || unknown.is_none() {
            return Err(wrong("BPE of words with marks, or without an unknown token, is not supported"));
        }
        let merges = merges()?;
        // Then cutting at spaces is enough: a letter and a sign are never joined.
        let mixed = |(a, b): &&(String, String)| {
            let mut kinds = a.chars().chain(b.chars()).map(crate::tokenizer::is_word);
            let first = kinds.next();
            kinds.any(|kind| Some(kind) != first)
        };
        if let Some((a, b)) = merges.iter().find(mixed) {
            return Err(wrong(format!("the merge of {a:?} and {b:?}, which are of two words, is not supported")));
        }
        let normalizers: Vec<_> = steps(&file["normalizer"], "normalizers").iter().map(|s| s["type"].as_str().unwrap_or_default()).collect();
        let (nfc, lowercase) = match normalizers[..] {
            [] => (false, false),
            ["NFC"] => (true, false),
            ["Lowercase"] => (false, true),
            ["NFC", "Lowercase"] => (true, true),
            _ => return Err(wrong(format!("normalizer {} is not supported", file["normalizer"]))),
        };
        put("model", Value::String("whitespace".into()));
        put("pre", Value::String("whitespace".into()));
        put("normalizer.nfc", Value::Bool(nfc));
        put("normalizer.lowercase", Value::Bool(lowercase));
        put("normalizer.strip_accents", Value::Bool(false));
        put("mask_lstrip", Value::Bool(mask_strips(&added)));
        put("merges", Value::Array(merges.into_iter().map(|(a, b)| Value::String(format!("{a} {b}"))).collect()));
    } else {
        let normalizers = steps(&file["normalizer"], "normalizers");
        if let Some(step) = normalizers.iter().find(|step| step["type"] != "NFC" && step["type"] != "NFKC") {
            return Err(wrong(format!("normalizer {step} is not supported")));
        }
        put("normalizer.nfc", Value::Bool(!normalizers.is_empty()));
        put("normalizer.nfkc", Value::Bool(normalizers.iter().any(|step| step["type"] == "NFKC")));
        put("ignore_merges", Value::Bool(model["ignore_merges"] == true));
        // It goes before each word that another step leaves, so only alone is it before the text.
        let space = bytes.iter().any(|p| p["type"] == "ByteLevel" && p["add_prefix_space"] == true);
        if space && bytes.len() > 1 {
            return Err(wrong("spaces added to words that are already cut are not supported"));
        }
        put("add_prefix_space", Value::Bool(space));
        put("mask_lstrip", Value::Bool(mask_strips(&added)));
        let cuts = bytes.iter().filter_map(|p| cut(p).transpose()).collect::<Result<Vec<_>>>()?.join("\n");
        let split = SPLITS.iter().find(|(r, _)| *r == cuts);
        let (_, pre) = split.ok_or_else(|| wrong(format!("words cut by {cuts:?} are not supported")))?;
        put("model", Value::String("gpt2".into()));
        // The same words, and GGUF's only sign of how it joins two texts.
        let pre = match *pre {
            "gpt-2" if roberta => "roberta-bpe",
            // The same words, and those that are in the vocabulary stay whole.
            "qwen35" if model["ignore_merges"] == true => "qwen4",
            pre => pre,
        };
        put("pre", Value::String(pre.into()));
        let merges = merges()?.into_iter().map(|(a, b)| Value::String(format!("{a} {b}")));
        put("merges", Value::Array(merges.collect()));
    }
    put("token_type", Value::Array(all.iter().map(|t| Value::I32(t.1)).collect()));
    put("tokens", Value::Array(all.into_iter().map(|t| Value::String(t.0)).collect()));
    put("add_bos_token", Value::Bool(first.is_some()));
    for (key, id) in special {
        if let Some(id) = id.filter(|&id| id < size) {
            put(key, Value::U32(id as u32));
        }
    }
    if let Some(template) = about["chat_template"].as_str() {
        out.insert("tokenizer.chat_template".into(), Value::String(template.into()));
    }
    Ok(out)
}

/// The tokens of a file whose texts need no merges, for [`whole_text`].
struct Listed<'a> {
    /// The model in GGUF.
    model: &'a str,
    tokens: Vec<(String, i32, f32)>,
    /// What stands for text that no token covers.
    unknown: u64,
}

/// Whether the blanks before the mask are part of it.
fn mask_strips(added: &[Json]) -> bool {
    added.iter().any(|t| t["lstrip"] == true && t["content"].as_str().is_some_and(|t| MASKS.contains(&t)))
}

/// What Unigram and WordPiece share: added tokens, and those that go first and last.
fn whole_text(file: &Json, about: &Json, config: &Json, listed: Listed) -> Result<Metadata> {
    let Listed { model, mut tokens, unknown } = listed;
    // Rows of the table of embeddings without a token.
    let size = (config["vocab_size"].as_u64().unwrap_or(0)).min(1 << 24) as usize;
    for i in tokens.len()..size {
        tokens.push((format!("[PAD{i}]"), UNUSED, -10000.0));
    }
    let added = file["added_tokens"].as_array().map(Vec::as_slice).unwrap_or_default();
    let mut ids = HashMap::new();
    for t in added {
        let (id, text) = (t["id"].as_u64(), t["content"].as_str());
        let (Some(id), Some(text)) = (id, text) else { return Err(wrong(format!("added token {t}"))) };
        if id > 1 << 24 {
            return Err(wrong("numbers of tokens too large"));
        }
        for i in tokens.len()..=id as usize {
            tokens.push((format!("[PAD{i}]"), UNUSED, -10000.0));
        }
        let kind = if t["special"] == true || looks_special(text) { CONTROL } else { USER_DEFINED };
        tokens[id as usize] = (text.into(), kind, 0.0);
        ids.insert(text, id);
    }
    if model == "t5" {
        tokens[unknown as usize].1 = UNKNOWN;
    }
    // Only the tokens around the text: `$A` alone, or with one before, one after or both.
    let posts = steps(&file["post_processor"], "processors");
    let single = match &posts[..] {
        [] => &[][..],
        [p] if p["type"] == "TemplateProcessing" => p["single"].as_array().map(Vec::as_slice).unwrap_or_default(),
        _ => return Err(wrong(format!("post-processor {} is not supported", file["post_processor"]))),
    };
    let special = |p: &Json| {
        let id = p["SpecialToken"]["id"].as_str().and_then(|t| ids.get(t));
        id.copied().ok_or_else(|| wrong(format!("post-processor {} is not supported", file["post_processor"])))
    };
    let (first, last) = match single {
        [] => (None, None),
        [t] if t["Sequence"].is_object() => (None, None),
        [a, t] if t["Sequence"].is_object() => (Some(special(a)?), None),
        [t, b] if t["Sequence"].is_object() => (None, Some(special(b)?)),
        [a, _, b] => (Some(special(a)?), Some(special(b)?)),
        _ => return Err(wrong(format!("post-processor {} is not supported", file["post_processor"]))),
    };
    let named = |key: &str| {
        let token = &about[key];
        ids.get(token.as_str().or(token["content"].as_str())?).copied()
    };

    let mut out = Metadata::new();
    let mut put = |key: &str, v: Value| out.insert(format!("tokenizer.ggml.{key}"), v);
    put("model", Value::String(model.into()));
    put("pre", Value::String("default".into()));
    put("token_type", Value::Array(tokens.iter().map(|t| Value::I32(t.1)).collect()));
    put("scores", Value::Array(tokens.iter().map(|t| Value::F32(t.2)).collect()));
    put("tokens", Value::Array(tokens.into_iter().map(|t| Value::String(t.0)).collect()));
    put("add_bos_token", Value::Bool(first.is_some()));
    let (end, add_end) = if model == "t5" { ("eos_token_id", "add_eos_token") } else { ("seperator_token_id", "add_sep_token") };
    put(add_end, Value::Bool(last.is_some()));
    put("mask_lstrip", Value::Bool(mask_strips(added)));
    for (key, id) in [
        ("unknown_token_id", Some(unknown)),
        ("padding_token_id", named("pad_token")),
        ("mask_token_id", named("mask_token")),
        ("bos_token_id", first.or(named("bos_token")).or(named("cls_token"))),
        (end, last.or(named("eos_token")).or(named("sep_token"))),
    ] {
        if let Some(id) = id {
            put(key, Value::U32(id as u32));
        }
    }
    if let Some(template) = about["chat_template"].as_str() {
        out.insert("tokenizer.chat_template".into(), Value::String(template.into()));
    }
    Ok(out)
}

fn wordpiece(file: &Json, about: &Json, config: &Json) -> Result<Metadata> {
    let (model, how) = (&file["model"], &file["normalizer"]);
    if how["type"] != "BertNormalizer" || how["clean_text"] != true || how["handle_chinese_chars"] != true {
        return Err(wrong(format!("normalizer {how} is not supported with WordPiece")));
    }
    if file["pre_tokenizer"]["type"] != "BertPreTokenizer" {
        return Err(wrong(format!("pre-tokenizer {} is not supported with WordPiece", file["pre_tokenizer"])));
    }
    if model["continuing_subword_prefix"] != "##" || model["max_input_chars_per_word"] != crate::tokenizer::LONGEST_WORD {
        return Err(wrong("only WordPiece with \"##\" and words of up to 100 characters is supported"));
    }
    let vocabulary = model["vocab"].as_object().ok_or_else(|| wrong("no vocabulary"))?;
    let mut tokens: Vec<(String, i32, f32)> =
        (0..vocabulary.len()).map(|i| (format!("[PAD{i}]"), UNUSED, 0.0)).collect();
    for (text, id) in vocabulary {
        let id = id.as_u64().and_then(|id| tokens.get_mut(id as usize));
        // As llama.cpp's converter: the mark goes on those that start a word.
        let text = text.strip_prefix("##").map_or_else(|| format!("{SPACE}{text}"), str::to_string);
        *id.ok_or_else(|| wrong("numbers of tokens with holes"))? = (text, NORMAL, 0.0);
    }
    let unknown = model["unk_token"].as_str().and_then(|t| vocabulary[t].as_u64());
    let unknown = unknown.ok_or_else(|| wrong("no unknown token"))?;
    let mut out = whole_text(file, about, config, Listed { model: "bert", tokens, unknown })?;
    let lowercase = how["lowercase"] == true;
    let accents = how["strip_accents"].as_bool().unwrap_or(lowercase);
    out.insert("tokenizer.ggml.normalizer.lowercase".into(), Value::Bool(lowercase));
    out.insert("tokenizer.ggml.normalizer.strip_accents".into(), Value::Bool(accents));
    Ok(out)
}

fn unigram(file: &Json, about: &Json, config: &Json) -> Result<Metadata> {
    let model = &file["model"];
    let vocabulary = model["vocab"].as_array().ok_or_else(|| wrong("no vocabulary"))?;
    let unknown = model["unk_id"].as_u64().filter(|&id| id < vocabulary.len() as u64);
    let unknown = unknown.ok_or_else(|| wrong("no unknown token"))?;
    let bytes = model["byte_fallback"] == true;
    let token = |t: &Json| {
        let (text, score) = (t[0].as_str()?, t[1].as_f64()?);
        let byte = bytes && crate::tokenizer::byte_of(text).is_some();
        Some((text.to_string(), if byte { BYTE } else { NORMAL }, score as f32))
    };
    let tokens: Option<Vec<_>> = vocabulary.iter().map(token).collect();
    let tokens = tokens.ok_or_else(|| wrong("a token without text or score"))?;

    // The normalizer of SentencePiece, which also joins spaces and takes out those at the ends. Files of some
    // versions keep one at the end, which transformers does not do either: it makes both again from their class.
    let (mut map, mut joined) = (None, false);
    for step in steps(&file["normalizer"], "normalizers") {
        match step["type"].as_str() {
            Some("Precompiled") if map.is_none() && !joined => {
                let text = step["precompiled_charsmap"].as_str().unwrap_or_default();
                map = Some(base64(text).ok_or_else(|| wrong("the character map is damaged"))?);
            }
            Some("Replace") if step["pattern"]["Regex"] == " {2,}" && step["content"] == " " => joined = true,
            _ => return Err(wrong(format!("normalizer {step} is not supported with Unigram"))),
        }
    }
    let mut spaced = false;
    for step in steps(&file["pre_tokenizer"], "pretokenizers") {
        let always = step["prepend_scheme"] == "always" || step["add_prefix_space"] == true;
        match step["type"].as_str() {
            Some("WhitespaceSplit") if !spaced => joined = true,
            Some("Metaspace") if step["replacement"] == SPACE && always && step["split"] != false => spaced = true,
            _ => return Err(wrong(format!("pre-tokenizer {step} is not supported with Unigram"))),
        }
    }
    if !(joined && spaced) {
        return Err(wrong("Unigram without the spaces of SentencePiece is not supported"));
    }
    let mut out = whole_text(file, about, config, Listed { model: "t5", tokens, unknown })?;
    out.insert("tokenizer.ggml.add_space_prefix".into(), Value::Bool(true));
    out.insert("tokenizer.ggml.remove_extra_whitespaces".into(), Value::Bool(true));
    if let Some(map) = map {
        let map = map.into_iter().map(Value::U8).collect();
        out.insert("tokenizer.ggml.precompiled_charsmap".into(), Value::Array(map));
    }
    Ok(out)
}

/// The bytes of a text in base64, with or without its `=`.
fn base64(text: &str) -> Option<Vec<u8>> {
    let text = text.trim_end_matches('=').as_bytes();
    let mut out = Vec::with_capacity(text.len() / 4 * 3 + 2);
    for group in text.chunks(4) {
        if group.len() == 1 {
            return None;
        }
        let mut all = 0u32;
        for &c in group {
            let six = match c {
                b'A'..=b'Z' => c - b'A',
                b'a'..=b'z' => c - b'a' + 26,
                b'0'..=b'9' => c - b'0' + 52,
                b'+' => 62,
                b'/' => 63,
                _ => return None,
            };
            all = all << 6 | six as u32;
        }
        let bytes = (all << (6 * (4 - group.len()))).to_be_bytes();
        out.extend(&bytes[1..group.len()]);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Passage;

    fn small_tokenizer() -> Json {
        json!({
            "added_tokens": [{"id": 7, "content": "<tool>", "special": false},
                {"id": 8, "content": "<|end|>", "special": false},
                {"id": 9, "content": "<s>", "special": true}],
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": SPLITS[1].0}}, {"type": "ByteLevel", "use_regex": false}]},
            "post_processor": {"type": "Sequence", "processors": [{"type": "ByteLevel"},
                {"type": "TemplateProcessing", "single": [
                    {"SpecialToken": {"id": "<s>", "type_id": 0}},
                    {"Sequence": {"id": "A", "type_id": 0}}]}]},
            "model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "Ġ": 2, "ab": 3, "Ġab": 4, "1": 5},
                "merges": [["a", "b"], "Ġ ab"]},
        })
    }

    fn read(file: &Json, about: &Json, config: &Json) -> Result<Tokenizer> {
        Tokenizer::from_metadata(&tokenizer_metadata(file, about, config, &[])?)
    }

    #[test]
    fn a_tokenizer_in_the_older_files() {
        let dir = std::env::temp_dir().join(format!("inferllm-older-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let write = |name: &str, text: &str| std::fs::write(dir.join(name), text).unwrap();
        let about = json!({"tokenizer_class": "Qwen2Tokenizer", "eos_token": "<|end|>",
            "added_tokens_decoder": {"8": {"content": "<|end|>", "special": true}}});
        let mut vocabulary = small_tokenizer()["model"]["vocab"].clone();
        for (token, id) in [("Ã©", 6), ("Ã", 9), ("©", 10)] {
            vocabulary[token] = json!(id);
        }
        write("vocab.json", &vocabulary.to_string());
        write("merges.txt", "#version: 0.2\na b\nĠ ab\nÃ ©\n");
        write("tokenizer_config.json", &about.to_string());
        let t = Tokenizer::from_hugging_face(&dir).unwrap();
        assert_eq!(t.encode("ab ab<|end|>", true), [3, 4, 8]);
        assert_eq!(t.encode("e\u{301}", true), [6], "a letter and its accent are one");
        assert_eq!((t.eos, t.add_bos), (Some(8), false));
        // Another class would cut words in another way.
        write("tokenizer_config.json", &json!({"tokenizer_class": "GPT2Tokenizer"}).to_string());
        assert!(Tokenizer::from_hugging_face(&dir).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn tokenizer_of_the_file() {
        let (file, config) =
            (small_tokenizer(), json!({"vocab_size": 12, "bos_token_id": 9, "eos_token_id": [8, 9]}));
        let about = json!({"eos_token": {"content": "<|end|>"}, "chat_template": "{{ x }}"});
        let g = tokenizer_metadata(&file, &about, &config, &[]).unwrap();
        assert_eq!(g["tokenizer.chat_template"].as_str(), Some("{{ x }}"));
        let t = Tokenizer::from_metadata(&g).unwrap();
        assert_eq!(
            (t.bos, t.eos, t.add_bos, t.vocab_size()),
            (Some(9), Some(8), true, 12)
        );
        // Tokens that end the text, those that are text, and rows of the table without a token.
        assert_eq!(t.decode(&[4, 7, 8, 9], false), " ab<tool>");
        assert_eq!(t.token(11), "[PAD11]");
        assert_eq!(t.encode("ab1<tool>", false), [9, 3, 5, 7]);
        // Tokens without a row in the table are text.
        let small = read(&file, &about, &json!({"vocab_size": 8})).unwrap();
        assert_eq!((small.vocab_size(), small.eos), (8, None));

        let mut plain = file.clone();
        plain["post_processor"] = json!({"type": "ByteLevel"});
        let t = read(&plain, &Json::Null, &config).unwrap();
        assert_eq!((t.bos, t.eos, t.add_bos), (Some(9), Some(8), false));
        // A byte without a token is not there for the merges.
        assert_eq!(t.encode("aéb", false), [3]);

        let mut other = file.clone();
        other["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = json!("\\w+");
        assert!(read(&other, &about, &config).is_err());
        let mut other = file.clone();
        other["model"]["type"] = json!("Unigram");
        assert!(read(&other, &about, &config).is_err());

        let mut tekken = file;
        tekken["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = json!(SPLITS[4].0);
        let g = tokenizer_metadata(&tekken, &about, &config, &[]).unwrap();
        assert_eq!(g["tokenizer.ggml.pre"].as_str(), Some("tekken"));

        let mut smollm = tekken;
        smollm["pre_tokenizer"]["pretokenizers"] = json!([
            {"type": "Digits", "individual_digits": true},
            {"type": "ByteLevel", "add_prefix_space": false, "use_regex": true}]);
        let g = tokenizer_metadata(&smollm, &about, &config, &[]).unwrap();
        assert_eq!(g["tokenizer.ggml.pre"].as_str(), Some("smollm"));
        // Without `use_regex`, it cuts: that is its default.
        let mut plain = smollm.clone();
        plain["pre_tokenizer"] = json!({"type": "ByteLevel", "add_prefix_space": false});
        let g = tokenizer_metadata(&plain, &about, &config, &[]).unwrap();
        assert_eq!(g["tokenizer.ggml.pre"].as_str(), Some("gpt-2"));
        plain["normalizer"] = json!({"type": "Lowercase"});
        assert!(read(&plain, &about, &config).is_err());
        plain["model"]["vocab"]["Ã©"] = json!(6);
        plain["model"]["vocab"]["Ã"] = json!(10);
        plain["model"]["vocab"]["©"] = json!(11);
        plain["model"]["merges"] = json!(["Ã ©"]);
        for (normalizer, want) in [(json!({"type": "NFC"}), &[6][..]), (json!({"type": "NFKC"}), &[6]), (Json::Null, &[])] {
            plain["normalizer"] = normalizer;
            let t = read(&plain, &about, &json!({"vocab_size": 12})).unwrap();
            assert_eq!(t.encode_raw("e\u{301}", false), want);
        }
        // RoBERTa: a space before the text, and a token at each end, which only whole texts have.
        plain["pre_tokenizer"]["add_prefix_space"] = json!(true);
        plain["post_processor"] = json!({"type": "RobertaProcessing", "cls": ["<s>", 9], "sep": ["</s>", 8]});
        let t = read(&plain, &about, &config).unwrap();
        assert_eq!((t.encode("a", false), t.encode(" a", false)), (vec![9, 2, 0, 8], vec![9, 2, 0, 8]));
        assert_eq!((t.encode_raw("a", false), t.encode_chat("a")), (vec![2, 0], vec![9, 2, 0]));
        // For a model that gives vectors or scores: RoBERTa closes the first of a pair twice, and does not say which is the second.
        assert_eq!(t.passage("a"), vec![9, 2, 0, 8].into());
        assert_eq!(t.pair("a", "b", None), Passage { tokens: vec![9, 2, 0, 8, 8, 2, 1, 8], second: 8 });
        // Each text goes once, whatever it says.
        let pair = t.pair("{document}", "b{query}", Some("a{query}{x}{document}a"));
        assert_eq!(pair, t.encode_raw("a{document}{x}b{query}a", true).into());
        // The end that Qwen3-Embedding adds, which is not that of what it writes.
        let special = |id: &str| json!({"SpecialToken": {"id": id, "type_id": 0}});
        let mut ends = plain.clone();
        ends["post_processor"] = json!({"type": "TemplateProcessing", "single": [{"Sequence": {"id": "A", "type_id": 0}}, special("<tool>")]});
        let t = read(&ends, &about, &config).unwrap();
        assert_eq!((t.encode("a", false), t.passage("a")), (vec![2, 0], vec![2, 0, 7].into()));
        let mask = json!({"id": 12, "content": "<mask>", "lstrip": true, "special": true});
        plain["added_tokens"].as_array_mut().unwrap().push(mask);
        let t = read(&plain, &about, &json!({"vocab_size": 13})).unwrap();
        assert_eq!(t.encode_raw("a  <mask> a", true), [2, 0, 12, 2, 0]);
        for (step, key, value) in [(0, "individual_digits", false), (1, "add_prefix_space", true), (1, "use_regex", false), (0, "type", true)] {
            let mut other = smollm.clone();
            other["pre_tokenizer"]["pretokenizers"][step][key] = json!(value);
            assert!(read(&other, &about, &config).is_err(), "{key}");
        }
    }

    /// Written by scripts/gen_vocabularies.py: the ids are those of `tokenizers`, and for RWKV those of its original.
    #[test]
    fn vocabularies_without_merges() {
        let all: Json = serde_json::from_str(include_str!("../../../tests/data/vocabularies.json")).unwrap();
        for (name, one) in all.as_object().unwrap() {
            let t = match one["tokens"].as_array() {
                Some(tokens) => {
                    let text = |t: &Json| Value::String(t.as_str().unwrap().into());
                    let kinds = (0..tokens.len()).map(|i| Value::I32(if i == 0 { CONTROL } else { NORMAL }));
                    Tokenizer::from_metadata(&Metadata::from([
                        ("tokenizer.ggml.model".into(), Value::String("rwkv".into())),
                        ("tokenizer.ggml.token_type".into(), Value::Array(kinds.collect())),
                        ("tokenizer.ggml.tokens".into(), Value::Array(tokens.iter().map(text).collect())),
                    ]))
                }
                // What closes a text is the separator of Jina v2 for Chinese.
                None => read(&one["tokenizer"], &if name == "words" { json!({"sep_token": "</s>", "unk_token": "<unk>"}) } else { Json::Null }, &Json::Null),
            };
            let t = t.unwrap();
            for case in one["cases"].as_array().unwrap() {
                let (text, ids) = (case[0].as_str().unwrap(), |i: usize| -> Vec<u64> {
                    case[i].as_array().unwrap().iter().map(|id| id.as_u64().unwrap()).collect()
                });
                let got = |ids: Vec<u32>| -> Vec<u64> { ids.into_iter().map(u64::from).collect() };
                assert_eq!(got(t.encode_raw(text, true)), ids(1), "{name} {text:?}");
                assert_eq!(got(t.encode(text, true)), ids(2), "{name} {text:?}");
                if name == "rwkv" {
                    assert_eq!(t.decode(&t.encode(text, false), false), text);
                }
            }
        }
        let t = read(&all["wordpiece"]["tokenizer"], &Json::Null, &Json::Null).unwrap();
        assert_eq!(t.decode(&t.encode("The QUICK foxes", false), false), " the quick foxes");
        let t = read(&all["unigram"]["tokenizer"], &Json::Null, &Json::Null).unwrap();
        assert_eq!(t.decode(&t.encode(" The  quick foxes", false), false), " The quick foxes");
        // What would cut in another way.
        for (name, part, key, value) in [
            ("wordpiece", "normalizer", "type", json!("Lowercase")),
            ("wordpiece", "normalizer", "handle_chinese_chars", json!(false)),
            ("wordpiece", "pre_tokenizer", "type", json!("Whitespace")),
            ("wordpiece", "model", "continuing_subword_prefix", json!("@@")),
            ("wordpiece", "model", "max_input_chars_per_word", json!(50)),
            ("wordpiece", "post_processor", "type", json!("Other")),
            ("unigram", "normalizer", "normalizers", json!([{"type": "NFKC"}])),
            ("unigram", "pre_tokenizer", "pretokenizers", json!([{"type": "WhitespaceSplit"}])),
            ("unigram", "model", "unk_id", Json::Null),
        ] {
            let mut file = all[name]["tokenizer"].clone();
            file[part][key] = value;
            assert!(read(&file, &Json::Null, &Json::Null).is_err(), "{name} {part} {key}");
        }
        // Without a token for some byte.
        let tokens = ["a", "b", "\\x0"].map(|t| Value::String(t.into())).to_vec();
        for n in [2, 3] {
            let few = Metadata::from([
                ("tokenizer.ggml.model".into(), Value::String("rwkv".into())),
                ("tokenizer.ggml.tokens".into(), Value::Array(tokens[..n].to_vec())),
            ]);
            assert!(Tokenizer::from_metadata(&few).is_err());
        }
    }

    /// A map of characters that says `A` is `b`, in the file as in base64.
    #[test]
    fn unigram_with_a_map_of_characters() {
        let mut units = [0u32; 256];
        units[0x41] = 0x41 | 1 << 8 | 0x80 << 10;
        let map = [&1024u32.to_le_bytes()[..], &units.map(u32::to_le_bytes).concat(), b"b\0"].concat();
        const DIGITS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let text = map.chunks(3).map(|c| {
            let all = c.iter().chain(&[0, 0]).take(3).fold(0, |all, &b| all << 8 | b as usize);
            let digit = |i: usize| if i <= c.len() { DIGITS[all >> (18 - 6 * i) & 63] as char } else { '=' };
            (0..4).map(digit).collect::<String>()
        });
        let text: String = text.collect();
        assert_eq!(base64(&text), Some(map));
        assert_eq!((base64("YWI"), base64("YWI="), base64("Y"), base64("Y*==")), (Some(b"ab".to_vec()), Some(b"ab".to_vec()), None, None));
        let mut file = json!({
            "normalizer": {"type": "Precompiled", "precompiled_charsmap": text},
            "pre_tokenizer": {"type": "Metaspace", "replacement": SPACE, "prepend_scheme": "always"},
            "model": {"type": "Unigram", "unk_id": 0, "vocab": [["<unk>", 0], ["\u{2581}", -1], ["b", -2], ["\u{2581}b", -2.5]]},
        });
        assert!(read(&file, &Json::Null, &Json::Null).is_err());
        file["pre_tokenizer"] = json!([{"type": "WhitespaceSplit"}, file["pre_tokenizer"]]);
        file["pre_tokenizer"] = json!({"type": "Sequence", "pretokenizers": file["pre_tokenizer"]});
        let t = read(&file, &Json::Null, &Json::Null).unwrap();
        assert_eq!(t.encode(" A  Ab x", false), [3, 3, 2, 1, 0]);
        file["normalizer"]["precompiled_charsmap"] = json!("AAAA");
        assert!(read(&file, &Json::Null, &Json::Null).is_err());
    }

    /// Ids 0-2 special, the bytes of a line break and of `é`, and pieces.
    fn sentencepiece() -> Json {
        json!({
            "added_tokens": [{"id": 0, "content": "<unk>", "special": true},
                {"id": 1, "content": "<s>", "special": true},
                {"id": 13, "content": "▁▁▁", "special": false},
                {"id": 14, "content": "<unused0>", "special": false}],
            "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
            "pre_tokenizer": {"type": "Split", "pattern": {"String": " "}},
            "post_processor": {"type": "TemplateProcessing", "single": [
                {"SpecialToken": {"id": "<s>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}]},
            "model": {"type": "BPE", "byte_fallback": true, "unk_token": "<unk>",
                "vocab": {"<unk>": 0, "<s>": 1, "</s>": 2, "<0x0A>": 3, "<0xC3>": 4, "<0xA9>": 5,
                    "ab": 6, "▁a": 7, "▁ab": 8, "▁": 9, "a": 10, "b": 11, "ba": 12},
                "merges": ["a b", "▁ a", "▁ ab", "▁a b", ["b", "a"]]},
        })
    }

    #[test]
    fn sentencepiece_by_merges_or_by_scores() {
        let (file, config) = (sentencepiece(), json!({"vocab_size": 16}));
        let g = tokenizer_metadata(&file, &Json::Null, &config, &[]).unwrap();
        let kinds: Vec<i64> = g["tokenizer.ggml.token_type"]
            .as_array()
            .unwrap()
            .iter()
            .map(|k| k.as_i64().unwrap())
            .collect();
        assert_eq!(kinds, [3, 3, 1, 6, 6, 6, 1, 1, 1, 1, 1, 1, 1, 4, 3, 5]);
        let t = Tokenizer::from_metadata(&g).unwrap();
        // `a b` before `b a`, bytes for what has no piece, and spaces without their sign.
        assert_eq!(t.encode("bab ab\né   a", true), [1, 11, 6, 8, 3, 4, 5, 13, 10]);
        assert_eq!(t.decode(&[8, 3, 4, 5, 13, 10], false), " ab\né   a");

        // The scores of `tokenizer.model` decide if it is there: here `b a` comes first.
        let texts = file["model"]["vocab"].as_object().unwrap().keys();
        let pieces: Vec<Piece> = texts
            .enumerate()
            .map(|(i, text)| Piece {
                text: text.clone(),
                score: if text == "ba" { 0.0 } else { -(i as f32) },
                kind: [PieceKind::Unknown, PieceKind::Control, PieceKind::Control]
                    .get(i)
                    .copied()
                    .unwrap_or(PieceKind::Normal),
            })
            .collect();
        let g = tokenizer_metadata(&file, &Json::Null, &config, &pieces).unwrap();
        assert_eq!(g["tokenizer.ggml.token_type"].as_array().unwrap()[0].as_i64(), Some(2));
        let scores = g["tokenizer.ggml.scores"].as_array().unwrap();
        let scores: Vec<f64> = scores.iter().map(|s| s.as_f64().unwrap()).collect();
        assert_eq!((scores[0], scores[8], scores[13], scores[15]), (0.0, -8.0, -1000.0, -10000.0));
        let t = Tokenizer::from_metadata(&g).unwrap();
        assert_eq!(t.encode_raw("bab", true), [12, 11]);
        // Not if it is of another vocabulary.
        let mut other = pieces;
        other[10].text = "x".into();
        let t = tokenizer_metadata(&file, &Json::Null, &config, &other).unwrap();
        assert_eq!(Tokenizer::from_metadata(&t).unwrap().encode_raw("bab", true), [11, 6]);
    }

    #[test]
    fn merges_that_are_no_scores() {
        // `▁ab` comes from two merges that are not together, so no score of its own gives their order.
        let mut file = sentencepiece();
        file["model"]["merges"] = json!(["▁ a", "▁a b", "b a", "a b", "▁ ab"]);
        file["model"]["vocab"]["<|tool_response>"] = json!(15);
        file["added_tokens"].as_array_mut().unwrap().push(json!({"id": 15, "content": "<|tool_response>", "special": true}));
        file["post_processor"] = Json::Null;
        let g = tokenizer_metadata(&file, &json!({"bos_token": "<s>"}), &json!({"vocab_size": 16}), &[]).unwrap();
        assert_eq!(g["tokenizer.ggml.model"].as_str(), Some("gemma4"));
        let t = Tokenizer::from_metadata(&g).unwrap();
        assert_eq!(t.encode("bab ab\né   a", true), [1, 12, 11, 8, 3, 4, 5, 13, 10]);
        assert_eq!(t.decode(&[12, 11, 8, 3, 4, 5, 13, 10], false), "bab ab\né   a");
        // There `</s>` is text, and a call of a tool ends the answer.
        assert!(t.is_end(15) && !t.is_end(2));
    }

    #[test]
    fn characters_with_bytes_for_the_rest() {
        let file = json!({
            "added_tokens": [{"id": 0, "content": "<unk>", "special": true},
                {"id": 9, "content": "<|x|>", "special": true}],
            "normalizer": {"type": "Sequence", "normalizers": [
                {"type": "Replace", "pattern": {"String": " "}, "content": "\u{2581}"}]},
            "pre_tokenizer": null,
            "model": {"type": "BPE", "byte_fallback": true, "vocab": {"<unk>": 0, "a": 1, "b": 2,
                "\u{2581}": 3, "ab": 4, "\u{2581}a": 5, "<0x0A>": 6, "<0xC3>": 7, "<0xB1>": 8},
                "merges": ["\u{2581} a", "a b"]},
        });
        let read = |f: &Json| read(f, &Json::Null, &Json::Null);
        let t = read(&file).unwrap();
        // The space joins before the b does.
        let ids = t.encode_raw("ab ab<|x|>\nñ", true);
        assert_eq!(ids, [4, 5, 2, 9, 6, 7, 8]);
        assert_eq!(t.decode(&ids, false), "ab ab\nñ");
        // GLM's: the pieces have no scores and nothing goes before the text.
        let mut other = file;
        other["model"]["merges"] = json!(["b b"]);
        assert!(read(&other).is_err());
    }

    #[test]
    fn a_space_before_the_text() {
        let prepend = json!({"type": "Sequence", "normalizers": [{"type": "Prepend", "prepend": "▁"},
            {"type": "Replace", "pattern": {"String": " "}, "content": "▁"}]});
        let metaspace = |scheme: &str| {
            json!({"type": "Metaspace", "replacement": "▁", "prepend_scheme": scheme, "split": false})
        };
        let llama = json!({"tokenizer_class": "LlamaTokenizer", "legacy": false});
        let old = json!({"tokenizer_class": "LlamaTokenizer", "legacy": true});
        let none = Json::Null;
        let (a, spaced) = (10, 7);
        // What becomes of `a` alone, after a space and after a special token.
        for (normalizer, pre, about, kind, want) in [
            (prepend.clone(), none.clone(), &none, "llama", [vec![spaced], vec![9, spaced], vec![1, spaced]]),
            (prepend.clone(), none.clone(), &llama, "mistral", [vec![spaced], vec![9, spaced], vec![1, spaced]]),
            (prepend.clone(), none.clone(), &llama, "llama", [vec![spaced], vec![spaced], vec![1, a]]),
            (prepend, none.clone(), &old, "llama", [vec![spaced], vec![spaced], vec![1, spaced]]),
            (none.clone(), metaspace("first"), &none, "mistral", [vec![spaced], vec![spaced], vec![1, a]]),
            (none.clone(), metaspace("always"), &none, "mistral", [vec![spaced], vec![spaced], vec![1, spaced]]),
            (none.clone(), metaspace("never"), &none, "mistral", [vec![a], vec![spaced], vec![1, a]]),
        ] {
            let mut file = sentencepiece();
            (file["normalizer"], file["pre_tokenizer"]) = (normalizer, pre);
            let t = read(&file, about, &json!({"model_type": kind})).unwrap();
            let got = ["a", " a", "<s>a"].map(|text| t.encode_raw(text, true));
            assert_eq!(got, want, "{} {} {about} {kind}", file["normalizer"], file["pre_tokenizer"]);
        }

        // What would give other tokens is an error.
        for (key, value) in [
            ("normalizer", json!({"type": "NFKC"})),
            ("normalizer", none.clone()),
            ("pre_tokenizer", json!({"type": "Metaspace", "replacement": "▁", "prepend_scheme": "first"})),
            ("pre_tokenizer", json!({"type": "Whitespace"})),
        ] {
            let mut file = sentencepiece();
            file[key] = value.clone();
            assert!(read(&file, &none, &none).is_err(), "{key} {value}");
        }
        // A merge that is missing, and merges of a token that are not together.
        for merges in [
            json!(["a b", "▁ a", "▁ ab", "b a"]),
            json!(["a b", "▁ ab", "▁ a", "▁a b", "b a"]),
        ] {
            let mut file = sentencepiece();
            file["model"]["merges"] = merges.clone();
            assert!(read(&file, &none, &none).is_err(), "{merges}");
        }
    }
}
