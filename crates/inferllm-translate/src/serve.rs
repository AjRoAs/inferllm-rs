//! `inferllm-rs translate serve` and `inferllm-rs translate list`: for another program, in lines of JSON.

use crate::llm::Kind;
use crate::{Glossary, Options, Protector, Translator, t5_languages};
use forja::Setup;
use serde_json::{Map, Value as Json, json};
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const FIELDS: [&str; 8] = ["id", "model", "text", "from", "to", "glossary", "keep", "context"];

/// A line of JSON for whoever started the program. If nobody reads any more, there is nothing to do.
fn say(what: Json) {
    let mut out = std::io::stdout().lock();
    if writeln!(out, "{what}").and_then(|()| out.flush()).is_err() {
        std::process::exit(1);
    }
}

fn memory(setup: &Setup) -> Json {
    let one = |device: &forja::Device| {
        let (own, all) = (device.memory_usage(), device.free_memory());
        json!({"id": device.id(), "name": device.name(), "used": own.map(|m| m.used), "peak": own.map(|m| m.peak),
            "idle": own.map(|m| m.idle), "free": all.map(|m| m.free), "total": all.map(|m| m.total)})
    };
    json!({"event": "memory", "devices": setup.devices.iter().map(one).collect::<Vec<_>>()})
}

/// Does the jobs of the standard input, one in each line, until it ends.
pub fn serve(setup: &Setup) -> Result<()> {
    let mut loaded = None;
    say(json!({"event": "ready", "device": setup.device.id()}));
    for line in std::io::stdin().lock().split(b'\n') {
        let line = line?;
        if line.trim_ascii().is_empty() {
            continue;
        }
        let start = Instant::now();
        let job = serde_json::from_slice::<Json>(&line);
        let id = job.as_ref().map_or(Json::Null, |j| j["id"].clone());
        let ended = job.map_err(|e| format!("no es JSON: {e}").into());
        say(match ended.and_then(|job| work(&job, &id, setup, &mut loaded)) {
            Ok(result) => {
                json!({"id": id, "event": "done", "result": result, "seconds": start.elapsed().as_secs_f64()})
            }
            Err(e) => json!({"id": id, "event": "error", "message": e.to_string()}),
        });
        say(memory(setup));
    }
    Ok(())
}

/// The translation of a job. `loaded` is the model of the last one.
fn work(job: &Json, id: &Json, setup: &Setup, loaded: &mut Option<(String, Translator)>) -> Result<Json> {
    let job = job.as_object().ok_or("un trabajo es un objeto de JSON")?;
    if let Some(odd) = job.keys().find(|k| !FIELDS.contains(&k.as_str())) {
        return Err(format!("no conozco el campo {odd}").into());
    }
    let needed = |name: &str| match job.get(name) {
        None | Some(Json::Null) => Err(format!("falta {name}")),
        Some(v) => v.as_str().ok_or_else(|| format!("{name} {v}: debe ser un texto")),
    };
    let (model, text, from, to) = (needed("model")?, needed("text")?, needed("from")?, needed("to")?);
    let pair =
        |term: String| Glossary::pair(&term).ok_or_else(|| format!("glossary: {term:?} no es término=traducción"));
    let glossary = texts(job, "glossary")?.into_iter().map(pair).collect::<std::result::Result<Vec<_>, _>>()?;
    let context = match job.get("context").filter(|v| !v.is_null()) {
        None => 0,
        Some(v) => v.as_u64().ok_or_else(|| format!("context {v}: debe ser un entero, 0 o más"))? as usize,
    };
    let options = Options {
        protector: Protector::new(texts(job, "keep")?),
        glossary: Glossary::new(glossary),
        context,
        join_lines: false,
    };
    let path = Path::new(model);
    if let Some((a, b)) = pair_of(path).filter(|(a, b)| (a.as_str(), b.as_str()) != (from, to)) {
        return Err(format!("{model} traduce de {a} a {b}, no de {from} a {to}").into());
    }
    if loaded.as_ref().is_none_or(|(last, _)| last != model) {
        // The last one goes before the new one comes.
        *loaded = None;
        let _ = setup.device.release_memory();
        if !path.exists() {
            return Err(format!("no está el modelo {model}").into());
        }
        say(json!({"id": id, "event": "loading", "part": name(path)}));
        *loaded = Some((model.into(), Translator::open(path, from, to, setup)?));
    }
    let translator = &mut loaded.as_mut().expect("it was just loaded").1;
    translator.between(from, to)?;
    let id = id.clone();
    translator.progress =
        Some(Box::new(move |step, steps| say(json!({"id": id, "event": "step", "step": step, "steps": steps}))));
    let out = translator.translate(text, &options)?;
    Ok(json!({"text": out.text, "warnings": out.warnings.iter().map(crate::cli::told).collect::<Vec<_>>()}))
}

/// A list of texts, empty if it is not there.
fn texts(job: &Map<String, Json>, name: &str) -> Result<Vec<String>> {
    let Some(value) = job.get(name).filter(|v| !v.is_null()) else { return Ok(Vec::new()) };
    let all = value.as_array().and_then(|l| l.iter().map(|v| v.as_str().map(String::from)).collect());
    all.ok_or_else(|| format!("{name} {value}: debe ser una lista de textos").into())
}

fn name(path: &Path) -> String {
    let name = if path.is_dir() { path.file_name() } else { path.file_stem() };
    name.unwrap_or_default().to_string_lossy().into()
}

/// The languages of an OPUS-MT, which only its name says: `opus-mt-es-en`, `opus-mt-tc-big-en-es`.
fn pair_of(path: &Path) -> Option<(String, String)> {
    let name = name(path);
    let mut parts = name.strip_prefix("opus-mt-")?.rsplit('-');
    let (to, from) = (parts.next()?, parts.next()?);
    Some((from.into(), to.into()))
}

/// Writes the models in `dirs`, and what each one takes.
pub fn list(dirs: &[PathBuf]) -> Result<()> {
    let mut models = Vec::new();
    dirs.iter().for_each(|d| find(d, 4, &mut models));
    say(json!({"models": models}));
    Ok(())
}

/// Adds the models in `path`, itself or up to `depth` directories below.
fn find(path: &Path, depth: usize, models: &mut Vec<Json>) {
    if let Some(model) = describe(path) {
        return models.push(model);
    }
    if depth == 0 || path.is_file() {
        return;
    }
    let files = match std::fs::read_dir(path) {
        Ok(files) => files,
        Err(e) => return eprintln!("{}: {e}", path.display()),
    };
    let mut files: Vec<PathBuf> = files.flatten().map(|f| f.path()).collect();
    files.sort();
    files.iter().for_each(|f| find(f, depth - 1, models));
}

fn describe(path: &Path) -> Option<Json> {
    let config = std::fs::read(path.join("config.json")).ok();
    let config: Json = config.and_then(|c| serde_json::from_slice(&c).ok()).unwrap_or_default();
    // One that is asked for a translation may be any Qwen3.5, but for its name.
    let asked = |kind: &Kind| *kind == Kind::HyMt2 || name(path).to_lowercase().contains("translate");
    let (from, to, context) = match config["model_type"].as_str() {
        Some("marian") => match pair_of(path) {
            Some((from, to)) => (Some(vec![from]), Some(vec![to]), false),
            None => (None, None, false),
        },
        Some("t5") => {
            let codes = t5_languages(path).ok().filter(|c| !c.is_empty())?;
            (Some(codes.clone()), Some(codes), false)
        }
        Some("hunyuan_v1_dense") => languages(Kind::HyMt2),
        Some("qwen3_5") => languages(Some(Kind::IndexTranslate).filter(asked)?),
        None if path.extension().is_some_and(|e| e == "gguf") => languages(Kind::of(path).ok().filter(asked)?),
        _ => return None,
    };
    let language = |name: &str, codes: Option<Vec<String>>| match codes {
        Some(codes) => {
            let mut field = json!({"name": name, "type": "choice", "options": codes, "required": true});
            if let [only] = &codes[..] {
                field["default"] = only.as_str().into();
            }
            field
        }
        None => json!({"name": name, "type": "text", "required": true}),
    };
    let mut fields = vec![
        json!({"name": "text", "type": "text", "required": true}),
        language("from", from),
        language("to", to),
        json!({"name": "glossary", "type": "list"}),
        json!({"name": "keep", "type": "list"}),
    ];
    if context {
        fields.push(json!({"name": "context", "type": "integer", "min": 0, "default": 0}));
    }
    let full = std::path::absolute(path).ok()?;
    Some(json!({"path": full, "name": name(path), "task": "translate", "bytes": size(path), "fields": fields}))
}

/// Those of a language model, which also takes the lines before.
fn languages(kind: Kind) -> (Option<Vec<String>>, Option<Vec<String>>, bool) {
    let codes: Vec<String> = kind.languages().into_iter().map(String::from).collect();
    (Some(codes.clone()), Some(codes), true)
}

/// What a file takes, or all those of a directory.
fn size(path: &Path) -> u64 {
    if path.is_dir() {
        return std::fs::read_dir(path).into_iter().flatten().flatten().map(|f| size(&f.path())).sum();
    }
    path.metadata().map_or(0, |m| m.len())
}
