//! `tokenizer.json` of Hugging Face in the keys of GGUF: byte-level BPE, and the BPE of SentencePiece
//! (LLaMA 2, Mistral and Gemma).

use super::{Metadata, bad, read_json};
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

/// The tokenizer of a directory in the keys of GGUF.
pub(super) fn tokenizer(dir: &Path, about: &Json, config: &Json) -> Result<Metadata> {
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
    if !class.starts_with("Qwen2Tokenizer") {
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
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": SPLITS[0].0}}, {"type": "ByteLevel", "use_regex": false}]},
        "model": {"type": "BPE", "vocab": read_json(&dir.join("vocab.json"))?,
            "merges": merges.collect::<Vec<_>>()},
    }))
}

/// The regular expressions that cut text into words, and llama.cpp's names for them. Where there are
/// several, one in each line, each one cuts what the ones before left.
pub(super) const SPLITS: [(&str, &str); 14] = [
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
];

/// The regular expression that a step of byte-level BPE cuts text by, as in [`SPLITS`].
fn cut(step: &Json) -> Result<Option<&str>> {
    let kind = step["type"].as_str();
    Ok(match kind {
        Some("Split") if step["pattern"]["Regex"].is_string() => step["pattern"]["Regex"].as_str(),
        Some("Digits") if step["individual_digits"] == true => Some(r"\p{N}"),
        Some("Punctuation") if step["behavior"] == "Contiguous" => Some("punctuation"),
        Some("ByteLevel") if step["add_prefix_space"] != true => {
            (step["use_regex"] != false).then_some(SPLITS[5].0)
        }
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
pub(super) fn tokenizer_metadata(
    file: &Json,
    about: &Json,
    config: &Json,
    pieces: &[Piece],
) -> Result<Metadata> {
    let model = &file["model"];
    let bytes = steps(&file["pre_tokenizer"], "pretokenizers");
    let byte_level = bytes.iter().any(|p| p["type"] == "ByteLevel");
    let sentencepiece = !byte_level && model["byte_fallback"] == true;
    if model["type"] != "BPE" || !(byte_level || sentencepiece) {
        return Err(wrong("only byte-level BPE and that of SentencePiece are supported"));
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
            let scores = scores_of_merges(vocabulary, &texts, &merges)?;
            let least = -(merges.len() as f32);
            Box::new(move |_, token| scores.get(token).copied().unwrap_or(least))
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
            _ if special => (text.into(), CONTROL, -1000.0),
            _ => (text.replace(SPACE, " "), USER_DEFINED, -1000.0),
        };
        ids.insert(text, id);
    }

    // A template that starts with a special token is what adds BOS.
    let first = steps(&file["post_processor"], "processors")
        .into_iter()
        .find_map(|p| p["single"][0]["SpecialToken"]["id"].as_str())
        .and_then(|token| ids.get(token).copied());
    // As text, or as an object that describes it.
    let named = |key: &str| {
        let token = &about[key];
        let text = token.as_str().or(token["content"].as_str())?;
        ids.get(text).copied()
    };
    // Several in LLaMA 3. The tokenizer knows the others by their names.
    let number = |key: &str| config[key].as_u64().or(config[key][0].as_u64());
    let special = [
        ("bos_token_id", first.or(named("bos_token")).or(number("bos_token_id"))),
        ("eos_token_id", named("eos_token").or(number("eos_token_id"))),
        ("unknown_token_id", named("unk_token")),
        ("padding_token_id", named("pad_token").or(number("pad_token_id"))),
    ];

    let mut out = Metadata::new();
    let mut put = |key: &str, v: Value| out.insert(format!("tokenizer.ggml.{key}"), v);
    if sentencepiece {
        let (prefix, scheme) = space_prefix(file, about, config)?;
        put("model", Value::String("llama".into()));
        put("pre", Value::String("default".into()));
        put("scores", Value::Array(all.iter().map(|t| Value::F32(t.2)).collect()));
        put("add_space_prefix", Value::Bool(prefix));
        if let Some(scheme) = scheme {
            put("metaspace_prepend_scheme", Value::String(scheme.into()));
        }
    } else {
        let normalizers = steps(&file["normalizer"], "normalizers");
        if let Some(step) = normalizers.iter().find(|step| step["type"] != "NFC") {
            return Err(wrong(format!("normalizer {step} is not supported")));
        }
        put("normalizer.nfc", Value::Bool(!normalizers.is_empty()));
        let cuts = bytes.iter().filter_map(|p| cut(p).transpose()).collect::<Result<Vec<_>>>()?.join("\n");
        let split = SPLITS.iter().find(|(r, _)| *r == cuts);
        let (_, pre) = split.ok_or_else(|| wrong(format!("words cut by {cuts:?} are not supported")))?;
        put("model", Value::String("gpt2".into()));
        put("pre", Value::String(pre.to_string()));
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

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::Tokenizer;

    pub fn small_tokenizer() -> Json {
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
        write("vocab.json", &small_tokenizer()["model"]["vocab"].to_string());
        write("merges.txt", "#version: 0.2\na b\nĠ ab\n");
        write("tokenizer_config.json", &about.to_string());
        let t = Tokenizer::from_hugging_face(&dir).unwrap();
        assert_eq!(t.encode("ab ab<|end|>", true), [3, 4, 8]);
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
        plain["normalizer"] = json!({"type": "NFKC"});
        assert!(read(&plain, &about, &config).is_err());
        plain["model"]["vocab"]["Ã©"] = json!(6);
        plain["model"]["vocab"]["Ã"] = json!(10);
        plain["model"]["vocab"]["©"] = json!(11);
        plain["model"]["merges"] = json!(["Ã ©"]);
        for (normalizer, want) in [(json!({"type": "NFC"}), &[6][..]), (Json::Null, &[])] {
            plain["normalizer"] = normalizer;
            let t = read(&plain, &about, &json!({"vocab_size": 12})).unwrap();
            assert_eq!(t.encode_raw("e\u{301}", false), want);
        }
        for (step, key, value) in [(0, "individual_digits", false), (1, "add_prefix_space", true), (1, "use_regex", false), (0, "type", true)] {
            let mut other = smollm.clone();
            other["pre_tokenizer"]["pretokenizers"][step][key] = json!(value);
            assert!(read(&other, &about, &config).is_err(), "{key}");
        }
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
