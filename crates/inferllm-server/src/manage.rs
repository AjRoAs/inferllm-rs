//! The models of the server: which one is loaded, the files of its directory, and those that come
//! from Hugging Face. `GET /models`, `POST /models/load` and `POST /models/unload` have the names and
//! the form of llama.cpp's server with several models, but here only one is loaded at a time, and a
//! request to generate never loads another.
//!
//! What a client says never becomes a path: a model is one of those that the directory has, and a file
//! to download one of those that its repository has, with a name that [`plain`] takes. The system's
//! `curl` downloads, because this program has no TLS.

use super::*;
use inferllm_core::batch::{can_draft, directory, fingerprint, goes_back};
use inferllm_core::model::Config;
use inferllm_core::source::{Lora, Metadata, Naming};
use forja::Setup;
use forja::io::gguf::Value;
use std::fs;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::MutexGuard;

mod hub;
pub use hub::from_hub;

const SITE: &str = "https://huggingface.co";
/// Files that come at the same time.
const MAX_DOWNLOADS: usize = 4;
/// Repositories in each page of a search.
const FOUND: usize = 30;
/// Bytes of a file to read for the sizes of its model: converters write them before the tokens.
const HEADER: usize = 1 << 16;
/// What the end of a file is called until it is whole.
const PART: &str = ".part";

/// A model to load, and what it does not take from the [`Options`] of the server.
#[derive(Clone, Debug, Default)]
pub struct Wish {
    /// A GGUF file or a directory of Hugging Face.
    pub path: PathBuf,
    /// The name that the answers give. By default, the one of the file.
    pub name: Option<String>,
    /// As `--device` and `--quant`. An empty `quant` is the weights as they are in the file.
    pub device: Option<String>,
    pub quant: Option<String>,
    /// Tokens of a text, 0 for all that the model takes.
    pub context: Option<usize>,
    /// Times that the layers that repeat run, for a model that has them.
    pub loops: Option<usize>,
    /// A chat template in Jinja in place of the one of the model.
    pub template: Option<String>,
    /// What the vector of a text is made of, in place of what the file says.
    pub pooling: Option<Pooling>,
    /// LoRA adapters, for all the texts.
    pub loras: Vec<Lora>,
    /// A small model that guesses what comes next: see [`Batch::draft`].
    pub draft: Option<PathBuf>,
}

/// A device, and the id that its memory is asked by, if any.
pub(super) type Known = (Json, Option<String>);

/// A model in memory.
pub struct Loaded {
    pub(super) model: Model,
    pub(super) draft: Option<Model>,
    /// Which files of [`Options::disk`] are its own.
    pub(super) print: Option<u64>,
    pub(super) face: Arc<Face>,
    pub(super) setup: Setup,
    /// What [`Face::orders`] sends.
    pub(super) inbox: Receiver<Order>,
}

/// What the threads of the connections see of the model.
pub(super) struct Face {
    pub tokenizer: Tokenizer,
    pub template: Option<Template>,
    pub name: String,
    pub vocabulary: usize,
    /// Bytes of the longest token.
    pub longest: usize,
    pub context: usize,
    /// Why it does not write, if it only reads.
    pub unable: Option<String>,
    /// See [`Model::answers`].
    pub answers: Option<(usize, u32)>,
    /// What it needs to write by diffusion, if it does.
    pub diffusion: Option<inferllm_core::diffusion::Masked>,
    /// What the vector of a text is made of, and whether it gives scores to pairs of them.
    pub pooling: Option<Pooling>,
    pub ranks: bool,
    /// See [`Model::classes`].
    pub classes: Vec<String>,
    /// What it reads for one of those pairs, for [`Tokenizer::pair`].
    pub pairs: Option<String>,
    /// Whether it goes back only to some positions: see [`Text::mark`].
    pub linear: bool,
    /// Whether a small model, or what was written before, guesses for it.
    pub drafts: bool,
    /// The device and the types.
    pub about: String,
    pub wish: Wish,
    /// The strength of each adapter for the texts that do not say another.
    pub strengths: Mutex<Vec<f32>>,
    /// Whether each of them can change.
    pub free: Vec<bool>,
    /// The adapters that came later, each with the name that requests give as `model`, and its place after those.
    pub adapters: Mutex<Vec<(String, usize)>>,
    /// To read them.
    naming: Naming,
    /// What the slots were doing after the last step.
    pub slots: Mutex<Vec<Option<Working>>>,
    /// How many texts waited for one.
    pub waiting: AtomicUsize,
    /// To its thread.
    pub orders: Sender<Order>,
    /// When it was last asked for, in requests.
    pub used: AtomicU64,
    /// Requests that it is answering.
    pub holds: AtomicUsize,
}

/// The model of a request, which does not leave for another request while this is there, and the adapter that the
/// request names, with its place.
pub(super) struct Hold(pub Arc<Face>, pub Option<(String, usize)>);

impl Hold {
    /// With [`State`] locked: who chooses the model that leaves looks at it.
    pub fn new(face: &Arc<Face>) -> Hold {
        face.holds.fetch_add(1, Relaxed);
        Hold(face.clone(), None)
    }
}

impl Drop for Hold {
    fn drop(&mut self) {
        self.0.holds.fetch_sub(1, Relaxed);
    }
}

impl Face {
    /// How many texts have a slot and how many wait for one.
    pub fn busy(&self) -> (usize, usize) {
        let slots = self.slots.lock().unwrap_or_else(PoisonError::into_inner);
        (slots.iter().flatten().count(), self.waiting.load(Relaxed))
    }

    pub fn adapters(&self) -> MutexGuard<'_, Vec<(String, usize)>> {
        self.adapters.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The adapter with a name, and its place.
    pub fn adapter(&self, name: &str) -> Option<(String, usize)> {
        self.adapters().iter().find(|(own, _)| own == name).cloned()
    }

    /// Whether a request that names a model means this one.
    pub fn is(&self, name: &str) -> bool {
        self.name == name || called(&self.wish.path, name)
    }
}

/// Whether a name is that of a file or directory, or its id in `GET /models`.
pub(super) fn called(path: &Path, name: &str) -> bool {
    let file = path.file_name().unwrap_or_default().to_string_lossy();
    file == name || file.strip_suffix(".gguf") == Some(name)
}

impl Loaded {
    /// The device and the types that it computes with.
    pub fn describe(&self) -> &str {
        &self.face.about
    }
}

impl Options {
    /// Loads a model as these options and `wish` say.
    pub fn load(&self, wish: &Wish) -> forja::Result<Loaded> {
        let mut args = self.setup.clone();
        for (name, value) in [("--device=", &wish.device), ("--quant=", &wish.quant)] {
            if let Some(value) = value {
                args.retain(|a| !a.starts_with(name));
                args.extend(Some(value).filter(|v| !v.is_empty()).map(|v| format!("{name}{v}")));
            }
        }
        let setup = Setup::from_args(&mut args)?;
        let mut source = Source::open_with(&wish.path, &setup, &wish.loras, false)?;
        if let Some(loops) = wish.loops {
            source.set_loops(loops)?;
        }
        if let Some(layers) = self.experts {
            source.experts_on_cpu(layers);
        }
        if self.keep_layers {
            source.keep_layers();
        }
        if self.copy_experts {
            source.copy_experts();
        }
        let pairs = source.pairs().map(str::to_string);
        let (tokenizer, whole, naming) = (source.tokenizer()?, source.config()?.context, source.naming()?);
        let template = match &wish.template {
            Some(text) => Some(source.template_of(text)?),
            None => source.template().inspect_err(|e| eprintln!("no conversations, only completions: {e}")).ok(),
        };
        // The second is what to keep room for if the model is split. The whole context of the model is
        // a limit, that all the texts will not reach at once.
        let (context, room) = match wish.context.or(self.context) {
            None | Some(0) => (whole, whole),
            Some(n) => (n.min(whole), n.min(whole).saturating_mul(self.parallel)),
        };
        // Files come from outside: one that breaks something ends its loading, not the server.
        let place = || {
            forja::attempt(|| {
                // First, for the large one to see what memory is left.
                let small = match &wish.draft {
                    Some(path) => {
                        let small = Source::open(path, &setup)?;
                        Some((small.tokenizer()?, small.place(&setup, room, self.cache)?.load()?))
                    }
                    None => None,
                };
                let model = source.place(&setup, room, self.cache)?.load()?;
                if self.ngram.is_some() {
                    goes_back(&model)?;
                }
                if let Some((tokens, small)) = &small {
                    can_draft((&model, &tokenizer), (small, tokens))?;
                }
                Ok((model, small.map(|(_, small)| small)))
            })
        };
        let model = catch_unwind(AssertUnwindSafe(place));
        let model = model.unwrap_or_else(|_| Err(forja::Error::Format("the model is not valid".into())));
        let (mut model, draft) = model.and_then(|model| model).inspect_err(|_| release(&setup))?;
        model.config.pooling = wish.pooling.or(model.config.pooling);
        let print = match &self.disk {
            Some(dir) => {
                directory(dir)?;
                let paths: Vec<_> = [&wish.path].into_iter().chain(wish.loras.iter().map(|l| &l.path)).cloned().collect();
                Some(fingerprint(&paths, &format!("{setup:?} {:?} {:?}", model.config, self.cache))?)
            }
            None => None,
        };
        let file = wish.path.file_name().map(|n| n.to_string_lossy().trim_end_matches(".gguf").to_string());
        let (orders, inbox) = channel();
        let face = Face {
            name: wish.name.clone().or(file).unwrap_or("model".into()),
            template,
            vocabulary: model.vocabulary(),
            longest: tokenizer.longest(),
            context,
            unable: model.writes().err().map(|why| why.to_string()),
            answers: model.answers(),
            diffusion: model.config.diffusion,
            pooling: model.config.pooling,
            ranks: model.ranks(),
            classes: model.classes().to_vec(),
            pairs,
            linear: !model.session(None).can_rewind(),
            drafts: draft.is_some() || self.ngram.is_some(),
            about: setup.describe(),
            wish: wish.clone(),
            strengths: Mutex::new(wish.loras.iter().map(|l| l.strength).collect()),
            free: model.adapters().map(|(_, free)| free).collect(),
            adapters: Mutex::default(),
            naming,
            slots: Mutex::new(vec![None; self.parallel]),
            waiting: AtomicUsize::new(0),
            orders,
            used: AtomicU64::new(0),
            holds: AtomicUsize::new(0),
            tokenizer,
        };
        Ok(Loaded { model, draft, print, face: Arc::new(face), setup, inbox })
    }
}

/// Gives back the memory of what is no longer used.
pub(super) fn release(setup: &Setup) {
    for device in setup.devices.iter() {
        if let Err(e) = device.release_memory() {
            eprintln!("{}: {e}", device.name());
        }
    }
}

/// What there is and what is coming.
#[derive(Default)]
pub(super) struct State {
    pub loaded: Vec<Arc<Face>>,
    pub loading: Option<PathBuf>,
    /// The last one that could not be loaded, why, and whether it only lacked memory.
    pub failed: Option<(PathBuf, String, bool)>,
    /// What requests wait for, once for each.
    pub wanted: Vec<PathBuf>,
    /// The device has no memory for one more model beside those there are.
    pub tight: bool,
}

impl State {
    /// Whether a model can leave without cutting any answer.
    pub fn idle(&self, face: &Face) -> bool {
        face.holds.load(Relaxed) == 0 && !self.wanted.iter().any(|path| same(path, &face.wish.path))
    }
}

/// A model that can be loaded.
struct Found {
    /// The name of its file or directory.
    id: String,
    path: PathBuf,
    /// Its files, none if it is a directory.
    files: Vec<PathBuf>,
    bytes: u64,
    /// It is a LoRA adapter, which is not loaded alone.
    adapter: bool,
}

/// The name of a file in parts without its number, which one it is and how many there are:
/// `NAME-00001-of-00003.gguf`.
fn part_of(name: &str) -> Option<(&str, u32, u32)> {
    let (rest, of) = name.strip_suffix(".gguf")?.rsplit_once("-of-")?;
    let (base, part) = rest.rsplit_once('-')?;
    let number = |s: &str| s.parse().ok().filter(|_| s.len() == 5 && s.bytes().all(|b| b.is_ascii_digit()));
    Some((base, number(part)?, number(of)?))
}

/// The files that make one, with their sizes.
type Parts = Vec<(String, u64)>;
/// The name of the first of them, and all.
type Whole = (String, Parts);

/// Puts together the parts of each file: the name of the first, and all with their sizes.
fn whole_files(all: Parts) -> Vec<Whole> {
    let mut out: Vec<Whole> = Vec::new();
    let mut all = all;
    all.sort();
    for (name, size) in all {
        let same = |first: &str| match (part_of(first), part_of(&name)) {
            (Some((a, _, m)), Some((b, _, n))) => (a, m) == (b, n),
            _ => false,
        };
        match out.last_mut().filter(|(first, _)| same(first)) {
            Some((_, parts)) => parts.push((name, size)),
            None => out.push((name.clone(), vec![(name, size)])),
        }
    }
    out
}

/// The models of a directory: GGUF files, and directories with a `config.json`.
fn models(dir: &Path) -> io::Result<Vec<Found>> {
    let (mut files, mut out) = (Vec::new(), Vec::new());
    for entry in fs::read_dir(dir)?.flatten() {
        let (path, Ok(id)) = (entry.path(), entry.file_name().into_string()) else {
            continue;
        };
        if path.join("config.json").is_file() {
            let sizes = fs::read_dir(&path).into_iter().flatten().flatten().filter_map(|f| f.metadata().ok());
            out.push(Found { id, bytes: sizes.map(|m| m.len()).sum(), path, files: Vec::new(), adapter: false });
        } else if id.ends_with(".gguf") && path.is_file() {
            files.push((id, fs::metadata(&path).map_or(0, |m| m.len())));
        }
    }
    out.extend(whole_files(files).into_iter().map(|(id, parts)| Found {
        adapter: is_adapter(&dir.join(&id)),
        path: dir.join(&id),
        id,
        bytes: parts.iter().map(|(_, size)| size).sum(),
        files: parts.iter().map(|(name, _)| dir.join(name)).collect(),
    }));
    out.sort_by_cached_key(|m| m.id.to_lowercase());
    Ok(out)
}

pub(super) fn same(a: &Path, b: &Path) -> bool {
    a == b || matches!((a.canonicalize(), b.canonicalize()), (Ok(a), Ok(b)) if a == b)
}

/// Whether a name can go in an address and in a path, and be nothing else for `curl`.
fn plain(name: &str) -> bool {
    let known = |b: u8| b.is_ascii_alphanumeric() || b"._-".contains(&b);
    !name.is_empty() && name.len() <= 200 && !name.starts_with(['.', '-']) && !name.ends_with('.') && name.bytes().all(known)
}

/// `OWNER/NAME`, from that or from the address of a page of the repository.
fn repository(text: &str) -> Result<String, Refusal> {
    let text = text.trim();
    let names: Vec<&str> = match text.strip_prefix(SITE).and_then(|rest| rest.strip_prefix('/')) {
        Some(rest) => rest.split(['/', '?', '#']).take(2).collect(),
        None => text.split('/').collect(),
    };
    match names[..] {
        [owner, name] if plain(owner) && plain(name) => Ok(format!("{owner}/{name}")),
        _ => bad(format!("{text:?} is not a repository: write OWNER/NAME or its address in {SITE}")),
    }
}

fn curl() -> Command {
    let mut curl = Command::new("curl");
    // -q: what the user has in `.curlrc` is for other uses.
    curl.args(["-q", "--silent", "--show-error", "--fail", "--location", "--max-redirs", "5"]);
    curl.args(["--proto", "=https", "--proto-redir", "=https", "--connect-timeout", "20"]);
    curl.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    curl
}

fn no_curl(e: io::Error) -> String {
    format!("curl, which downloads the models, does not start: {e}")
}

fn gateway(why: String) -> Refusal {
    Refusal(502, why, None)
}

/// Starts `curl` with the token of a user of the site, if there is one. It goes through its input: every user of the
/// machine sees the command line. `curl` does not give it to the other sites where this one sends it.
fn start(curl: &mut Command, token: Option<&str>) -> Result<Child, String> {
    let Some(token) = token else {
        return curl.spawn().map_err(no_curl);
    };
    // It is written inside quotes.
    if !token.bytes().all(|b| b.is_ascii_alphanumeric() || b"_-.".contains(&b)) {
        return Err("the token of Hugging Face has characters that no token has".into());
    }
    let mut child = curl.args(["--config", "-"]).stdin(Stdio::piped()).spawn().map_err(no_curl)?;
    // One that ends without reading says why by itself.
    let _ = child.stdin.take().map(|mut to| io::Write::write_fmt(&mut to, format_args!( "header = \"Authorization: Bearer {token}\"\n")));
    Ok(child)
}

/// What `curl` says when it fails, and what to do.
fn refused(why: &[u8], token: Option<&str>) -> String {
    let why = String::from_utf8_lossy(why).trim().to_string();
    let more = match why.rsplit(' ').next() {
        Some("429") => " (too many requests: wait some minutes)",
        Some("401") if token.is_some() => " (there is no such repository, or the token is not valid)",
        Some("403") if token.is_some() => " (accept the conditions of the repository in its page first)",
        Some("401" | "403") => " (there is no such repository, or it asks for permission: see HF_TOKEN in docs/CLI.md)",
        _ => "",
    };
    why + more
}

/// What the site answers, after its headers if `more` asks for them.
fn fetch(address: &str, more: &[&str], token: Option<&str>) -> Result<Vec<u8>, Refusal> {
    let mut curl = curl();
    curl.args(["--max-time", "30", "--max-filesize", "16M"]).args(more).arg(address);
    let out = start(&mut curl, token).and_then(|child| child.wait_with_output().map_err(no_curl)).map_err(gateway)?;
    if !out.status.success() {
        return Err(gateway(refused(&out.stderr, token)));
    }
    Ok(out.stdout)
}

/// A search of repositories with GGUF files.
#[derive(Default)]
struct Search {
    text: String,
    adapters: bool,
    /// Parameters of the model at most.
    most: Option<usize>,
    /// As the site calls it.
    sort: &'static str,
    /// Where the page before ended, as [`next_page`] gives it.
    after: Option<String>,
}

impl Search {
    fn address(&self) -> String {
        let mut out = format!("{SITE}/api/models?limit={FOUND}&filter=gguf&gated=false&sort={}", self.sort);
        for field in ["downloads", "likes", "lastModified", "gguf", "siblings"] {
            out += &format!("&expand={field}");
        }
        if self.adapters {
            out += "&base_model_relation=adapter";
        }
        if let Some(most) = self.most {
            out += &format!("&num_parameters=min:0,max:{most}");
        }
        if !self.text.is_empty() {
            out += "&search=";
            for b in self.text.bytes() {
                match b {
                    b if b.is_ascii_alphanumeric() => out.push(b.into()),
                    b => out += &format!("%{b:02X}"),
                }
            }
        }
        if let Some(after) = &self.after {
            out += &format!("&cursor={after}");
        }
        out
    }

    fn run(&self) -> Result<Json, Refusal> {
        let answer = fetch(&self.address(), &["--dump-header", "-"], None)?;
        // JSON has no bare line ends inside, so the last empty line is the end of the headers.
        let end = answer.windows(4).rposition(|w| w == b"\r\n\r\n").map_or(0, |at| at + 4);
        let (headers, body) = answer.split_at(end);
        let all: Vec<Json> = serde_json::from_slice(body).map_err(|e| gateway(format!("{SITE}: {e}")))?;
        let one = |m: &Json| {
            let repo = m["id"].as_str().filter(|id| repository(id).is_ok())?;
            let arch = m["gguf"]["architecture"].as_str();
            let names = m["siblings"].as_array().into_iter().flatten().filter_map(|f| f["rfilename"].as_str());
            let names = names.filter(|name| is_remote_gguf(name)).map(|name| (name.to_string(), 0)).collect();
            let files: Vec<String> = whole_files(names).into_iter().map(|(first, _)| first).collect();
            Some(json!({"repo": repo, "files": files, "downloads": m["downloads"], "likes": m["likes"], "modified": m["lastModified"],
                "parameters": m["gguf"]["total"], "context": m["gguf"]["context_length"], "architecture": arch,
                "supported": arch.map(|a| !self.adapters && inferllm_core::architectures().any(|known| known == a))}))
        };
        let models: Vec<Json> = all.iter().filter_map(one).collect();
        Ok(json!({"models": models, "next": next_page(&String::from_utf8_lossy(headers))}))
    }
}

/// Whether a text is a place in a search, with nothing that ends it inside an address.
fn is_cursor(text: &str) -> bool {
    let known = |b: u8| b.is_ascii_alphanumeric() || b"%_-=.".contains(&b);
    !text.is_empty() && text.len() <= 4096 && text.bytes().all(known)
}

/// Where the next page starts, from the header `Link`.
fn next_page(headers: &str) -> Option<String> {
    let link = headers.lines().rfind(|l| l.get(..5).is_some_and(|name| name.eq_ignore_ascii_case("link:")))?;
    let next = link.split(',').find(|part| part.contains("rel=\"next\""))?;
    let cursor = next.split_once("cursor=")?.1.split(['&', '>']).next()?;
    is_cursor(cursor).then(|| cursor.to_string())
}

/// Whether a file is a LoRA adapter and not a model: `general.type` says it, among the first metadata.
/// shortcut: looks only at the first 4 KiB, where converters write it; read the metadata if one does not.
fn is_adapter(path: &Path) -> bool {
    let mut start = Vec::new();
    let read = fs::File::open(path).and_then(|f| io::Read::read_to_end(&mut io::Read::take(f, 4096), &mut start));
    let says = b"general.type\x08\0\0\0\x07\0\0\0\0\0\0\0adapter";
    read.is_ok() && start.windows(says.len()).any(|w| w == says)
}

/// Whether a path of a repository is a GGUF file with a name that can be used here.
fn is_remote_gguf(path: &str) -> bool {
    path.ends_with(".gguf") && path.split('/').all(plain)
}

/// The metadata that is whole at the start of a GGUF file. forja only reads whole files.
fn first_metadata(start: &[u8]) -> Metadata {
    fn take<'a>(rest: &mut &'a [u8], n: u64) -> Option<&'a [u8]> {
        let (head, tail) = rest.split_at_checked(usize::try_from(n).ok()?)?;
        *rest = tail;
        Some(head)
    }
    fn number<const N: usize>(rest: &mut &[u8]) -> Option<[u8; N]> {
        take(rest, N as u64)?.try_into().ok()
    }
    fn text(rest: &mut &[u8]) -> Option<String> {
        let len = u64::from_le_bytes(number(rest)?);
        Some(String::from_utf8_lossy(take(rest, len)?).into_owned())
    }
    fn value(rest: &mut &[u8], kind: u32) -> Option<Value> {
        Some(match kind {
            0 => Value::U8(number::<1>(rest)?[0]),
            1 => Value::I8(i8::from_le_bytes(number(rest)?)),
            2 => Value::U16(u16::from_le_bytes(number(rest)?)),
            3 => Value::I16(i16::from_le_bytes(number(rest)?)),
            4 => Value::U32(u32::from_le_bytes(number(rest)?)),
            5 => Value::I32(i32::from_le_bytes(number(rest)?)),
            6 => Value::F32(f32::from_le_bytes(number(rest)?)),
            7 => Value::Bool(number::<1>(rest)?[0] != 0),
            8 => Value::String(text(rest)?),
            9 => {
                let kind = u32::from_le_bytes(number(rest)?);
                let len = u64::from_le_bytes(number(rest)?);
                // One inside another has no use here, and would have no end.
                if kind == 9 {
                    return None;
                }
                Value::Array((0..len).map(|_| value(rest, kind)).collect::<Option<_>>()?)
            }
            10 => Value::U64(u64::from_le_bytes(number(rest)?)),
            11 => Value::I64(i64::from_le_bytes(number(rest)?)),
            12 => Value::F64(f64::from_le_bytes(number(rest)?)),
            _ => return None,
        })
    }
    let mut out = Metadata::new();
    let mut rest = start;
    // The mark, the version, and how many tensors and values there are.
    if take(&mut rest, 24).is_none_or(|head| !head.starts_with(b"GGUF")) {
        return out;
    }
    let mut next = || {
        let key = text(&mut rest)?;
        let kind = u32::from_le_bytes(number(&mut rest)?);
        Some((key, value(&mut rest, kind)?))
    };
    while let Some((key, value)) = next() {
        out.insert(key, value);
    }
    out
}

/// What the start of a file says of its model: the bytes that each token of a text takes in the cache,
/// or why it cannot be loaded. Neither if it does not say it.
fn look_inside(start: &[u8], cache: DType) -> (Option<usize>, Option<String>) {
    let known = first_metadata(start);
    if let Some(why) = inferllm_core::tokenizer::refused(&known) {
        return (None, Some(why.to_string()));
    }
    // A file that breaks something has no answer.
    match catch_unwind(|| Config::from_metadata(&known)) {
        Ok(Ok(config)) => (config.token_bytes(cache), None),
        // The tokenizer comes after the sizes: with it, nothing is missing because of the cut.
        Ok(Err(why)) if known.keys().any(|key| key.starts_with("tokenizer.")) => (None, Some(why.to_string())),
        _ => (None, None),
    }
}

/// The GGUF files of a repository, those in parts together, with the size of each part.
fn remote_files(repo: &str, token: Option<&str>) -> Result<Vec<Whole>, Refusal> {
    let answer = fetch(&format!("{SITE}/api/models/{repo}/tree/main?recursive=true"), &[], token);
    let answer = answer.map_err(|e| gateway(format!("{repo}: {}", e.1)))?;
    let all: Vec<Json> = serde_json::from_slice(&answer).map_err(|e| gateway(format!("{repo}: {e}")))?;
    let file = |f: &Json| {
        let (path, size) = (f["path"].as_str()?, f["size"].as_u64()?);
        is_remote_gguf(path).then(|| (path.to_string(), size))
    };
    Ok(whole_files(all.iter().filter_map(file).collect()))
}

/// Files that are coming from a repository.
pub(super) struct Download {
    id: u64,
    repo: String,
    /// Those of the repository, with their sizes.
    parts: Parts,
    dir: PathBuf,
    /// Of a user of the site, for the repositories that ask for permission.
    token: Option<String>,
    stop: AtomicBool,
    /// Why it stopped.
    error: Mutex<Option<String>>,
}

/// The name that a file of a repository has here.
fn local(file: &str) -> &str {
    file.rsplit('/').next().unwrap_or(file)
}

impl Download {
    /// Where a file goes when it is whole, and until then: with the name of the repository, because
    /// going on with a file of the same name from another one would mix them.
    fn places(&self, file: &str) -> [PathBuf; 2] {
        let from = format!("{}/{file}{PART}", self.repo).replace('/', "--");
        [self.dir.join(local(file)), self.dir.join(from)]
    }

    fn done(&self) -> u64 {
        let size = |file: &str| self.places(file).iter().find_map(|p| fs::metadata(p).ok()).map_or(0, |m| m.len());
        self.parts.iter().map(|(file, _)| size(file)).sum()
    }

    fn run(&self) -> Result<(), String> {
        let because = |e: io::Error| e.to_string();
        for (file, size) in &self.parts {
            let [whole, part] = self.places(file);
            if whole.exists() {
                continue;
            }
            let length = |path: &Path| fs::metadata(path).map_or(0, |m| m.len());
            if length(&part) > *size {
                fs::remove_file(&part).map_err(because)?;
            }
            if length(&part) < *size {
                let address = format!("{SITE}/{}/resolve/main/{file}", self.repo);
                let mut curl = curl();
                curl.args(["--retry", "5", "--speed-limit", "1", "--speed-time", "60", "--continue-at", "-"]);
                let mut child = start(curl.arg("--output").arg(&part).arg(address), self.token.as_deref())?;
                let status = loop {
                    if self.stop.load(Relaxed) {
                        let _ = child.kill();
                        let _ = child.wait();
                        return Err("cancelled".into());
                    }
                    match child.try_wait().map_err(because)? {
                        Some(status) => break status,
                        None => std::thread::sleep(Duration::from_millis(200)),
                    }
                };
                if !status.success() {
                    let mut why = Vec::new();
                    let _ = child.stderr.take().map(|mut e| io::Read::read_to_end(&mut e, &mut why));
                    return Err(format!("{file}: {}", refused(&why, self.token.as_deref())));
                }
            }
            let mut start = [0; 4];
            let read = fs::File::open(&part).and_then(|mut f| io::Read::read_exact(&mut f, &mut start));
            if read.is_err() || length(&part) != *size || &start != b"GGUF" {
                let _ = fs::remove_file(&part);
                return Err(format!("{file}: what came is not the file of the repository"));
            }
            fs::rename(&part, &whole).map_err(because)?;
        }
        Ok(())
    }

    fn forget(&self) {
        for (file, _) in &self.parts {
            let _ = fs::remove_file(&self.places(file)[1]);
        }
    }

    fn failure(&self) -> Option<String> {
        self.error.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }
}

/// The method of a path of this module, `None` if it is not one.
pub(super) fn method(path: &str) -> Option<&'static str> {
    match path {
        "/models" => Some("GET"),
        "/models/load" | "/models/unload" | "/models/search" | "/models/files" | "/models/download" | "/models/cancel"
        | "/models/delete" | "/v1/load_lora_adapter" | "/v1/unload_lora_adapter" => Some("POST"),
        _ => None,
    }
}

impl Host<'_> {
    pub(super) fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn downloads(&self) -> MutexGuard<'_, Vec<Arc<Download>>> {
        self.downloads.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The directory of the models, for what needs one.
    fn directory(&self) -> Result<&Path, Refusal> {
        let none = || Refusal(400, "the server has no directory of models: start it with --models-dir".into(), None);
        self.options.models.as_deref().ok_or_else(none)
    }

    /// The models of the directory, and the one that the server started with.
    fn found(&self) -> Result<Vec<Found>, Refusal> {
        let mut all = match &self.options.models {
            Some(dir) => models(dir).map_err(|e| Refusal(500, format!("{}: {e}", dir.display()), None))?,
            None => Vec::new(),
        };
        if let Some(Wish { path, .. }) = &self.start
            && !all.iter().any(|m| same(&m.path, path))
        {
            let id = path.file_name().map_or("model".into(), |n| n.to_string_lossy().into_owned());
            let bytes = fs::metadata(path).ok().filter(|m| m.is_file()).map_or(0, |m| m.len());
            all.insert(0, Found { id, path: path.clone(), files: Vec::new(), bytes, adapter: false });
        }
        Ok(all)
    }

    fn find(&self, body: &Map<String, Json>) -> Result<Found, Refusal> {
        let Some(id) = body.get("model").and_then(Json::as_str) else {
            return bad("model must be the id of one of GET /models");
        };
        let found = self.found()?.into_iter().find(|m| m.id == id);
        found.ok_or_else(|| Refusal(404, format!("there is no model {id:?}"), Some("model_not_found")))
    }

    /// How to load a file: the one that the server started with keeps its name and its template.
    fn wish_of(&self, path: PathBuf) -> Wish {
        let start = self.start.clone().filter(|s| same(&s.path, &path));
        start.unwrap_or(Wish { path, ..Wish::default() })
    }

    /// The models that a request can name although they are not loaded, and what they are called.
    pub(super) fn loadable(&self) -> Result<Vec<(String, Wish)>, Refusal> {
        let all = self.found()?.into_iter().filter(|m| !m.adapter).map(|m| {
            let wish = self.wish_of(m.path);
            let id = m.id.strip_suffix(".gguf").unwrap_or(&m.id).to_string();
            (wish.name.clone().unwrap_or(id), wish)
        });
        Ok(all.collect())
    }

    /// Loads the model that a request names, or waits for who is loading it. It waits until there is room without
    /// cutting the answers of others.
    pub(super) fn bring(&self, name: &str, gone: &dyn Fn() -> bool) -> Result<Hold, Refusal> {
        self.guarded()?;
        let found = self.loadable()?.into_iter().find(|(known, wish)| known == name || called(&wish.path, name));
        let Some((_, wish)) = found else {
            return Err(Refusal(404, format!("there is no model {name:?}"), Some("model_not_found")));
        };
        self.state().wanted.push(wish.path.clone());
        let end = self.wait_for(&wish, gone);
        let mut state = self.state();
        if let Some(at) = state.wanted.iter().position(|path| *path == wish.path) {
            state.wanted.swap_remove(at);
        }
        end
    }

    /// shortcut: a model that never stops answering is never replaced; give turns if that happens.
    fn wait_for(&self, wish: &Wish, gone: &dyn Fn() -> bool) -> Result<Hold, Refusal> {
        let mut tried = false;
        while !gone() {
            let mut state = self.state();
            if let Some(face) = state.loaded.iter().find(|face| same(&face.wish.path, &wish.path)) {
                self.touch(face);
                return Ok(Hold::new(face));
            }
            if let Some(path) = &state.loading {
                tried |= same(path, &wish.path);
            } else {
                if let Some((_, why, memory)) = state.failed.as_ref().filter(|(path, ..)| same(path, &wish.path))
                    && (tried || !memory)
                {
                    // One that is not valid would empty the memory again and again.
                    return Err(Refusal(500, format!("the model could not be loaded: {why}"), Some("model_not_loaded")));
                }
                let room = !state.tight && state.loaded.len() < self.options.models_max.max(1);
                if room || state.loaded.is_empty() || state.loaded.iter().any(|face| state.idle(face)) {
                    (state.loading, state.tight, tried) = (Some(wish.path.clone()), false, true);
                    let _ = self.changes.send(Change::Load(Box::new(wish.clone()), true));
                }
            }
            drop(state);
            std::thread::sleep(Duration::from_millis(20));
        }
        Err(Refusal(503, "nobody waits for the model".into(), None))
    }

    /// An error if anyone who reaches the server could change what it does for all.
    pub(super) fn guarded(&self) -> Result<(), Refusal> {
        if !self.local && self.options.key.is_none() {
            let why = "a server that others can reach needs an API key to manage its models";
            return Err(Refusal(403, why.into(), None));
        }
        Ok(())
    }

    pub(super) fn manage(&self, path: &str, r: &Request) -> Result<Json, Refusal> {
        if path == "/models" {
            return self.list();
        }
        self.guarded()?;
        let body = object(&r.body)?;
        let text = |name: &str| match body.get(name) {
            None | Some(Json::Null) => Ok(None),
            Some(Json::String(s)) => Ok(Some(s.clone())),
            Some(_) => bad(format!("{name} must be a text")),
        };
        let number = |name: &str| match body.get(name) {
            None | Some(Json::Null) => Ok(None),
            Some(v) => match v.as_u64() {
                Some(n) => Ok(Some(n as usize)),
                None => bad(format!("{name} must be a whole number")),
            },
        };
        match path {
            "/models/load" => {
                let found = self.find(&body)?;
                if found.adapter {
                    return bad(format!("{} is a LoRA adapter: start the server with its model and --lora", found.id));
                }
                let mut wish = self.wish_of(found.path);
                wish.device = text("device")?.filter(|d| !d.is_empty()).or(wish.device);
                wish.quant = text("quant")?.or(wish.quant);
                wish.context = number("context")?.or(wish.context);
                wish.loops = number("loops")?.or(wish.loops);
                let mut state = self.state();
                if state.loading.is_some() {
                    return Err(Refusal(409, "another model is being loaded".into(), None));
                }
                state.loading = Some(wish.path.clone());
                state.failed = None;
                let _ = self.changes.send(Change::Load(Box::new(wish), false));
            }
            "/models/unload" => {
                let name = text("model")?;
                let state = self.state();
                if state.loading.is_some() {
                    return Err(Refusal(409, "a model is being loaded".into(), None));
                }
                let face = match name {
                    Some(name) => match state.loaded.iter().find(|face| face.is(&name)) {
                        Some(face) => Some(face.clone()),
                        None => return Err(Refusal(404, format!("the model {name:?} is not loaded"), Some("model_not_found"))),
                    },
                    None => None,
                };
                let _ = self.changes.send(Change::Unload(face));
            }
            "/v1/load_lora_adapter" => {
                let (Some(name), Some(path)) = (text("lora_name")?, text("lora_path")?) else {
                    return bad("lora_name and lora_path are needed");
                };
                if flag(body.get("load_inplace"), "load_inplace")? {
                    return bad("load_inplace is not supported: unload the adapter first");
                }
                self.load_adapter(name, Path::new(&path), text("model")?)?;
            }
            "/v1/unload_lora_adapter" => {
                let name = text("lora_name")?.unwrap_or_default();
                let state = self.state();
                let Some((face, (_, place))) = state.loaded.iter().find_map(|face| Some((face, face.adapter(&name)?))) else {
                    return Err(Refusal(404, format!("there is no adapter {name:?}"), Some("model_not_found")));
                };
                face.adapters().retain(|(own, _)| *own != name);
                let _ = face.orders.send(Order::Forget(place));
            }
            "/models/search" => {
                let sort = match text("sort")?.as_deref().unwrap_or("trending") {
                    "trending" => "trendingScore",
                    "downloads" => "downloads",
                    "likes" => "likes",
                    "modified" => "lastModified",
                    "created" => "createdAt",
                    other => return bad(format!("sort {other:?} is not trending, downloads, likes, modified or created")),
                };
                let adapters = match text("kind")?.as_deref().unwrap_or("model") {
                    "model" => false,
                    "adapter" => true,
                    other => return bad(format!("kind {other:?} is not model or adapter")),
                };
                let search = text("search")?.unwrap_or_default().trim().to_string();
                if search.len() > 200 {
                    return bad("search takes 200 bytes at most");
                }
                let after = text("cursor")?;
                if after.as_deref().is_some_and(|c| !is_cursor(c)) {
                    return bad("cursor must be the next of another search");
                }
                return Search { text: search, adapters, most: number("max_parameters")?, sort, after }.run();
            }
            "/models/files" => {
                let repo = repository(&text("repo")?.unwrap_or_default())?;
                let token = self.options.hub_token.as_deref();
                let files = remote_files(&repo, token)?;
                let one = |(file, parts): &Whole| {
                    let size: u64 = parts.iter().map(|(_, size)| size).sum();
                    json!({"file": file, "size": size, "parts": parts.len()})
                };
                // Any of the files of the model has its sizes, but not those that only see images.
                let first = files.iter().map(|(file, _)| file).find(|file| !local(file).to_lowercase().contains("mmproj"));
                let cache = self.options.cache.unwrap_or(DType::F32);
                let range = format!("0-{}", HEADER - 1);
                let start = first.map(|file| fetch(&format!("{SITE}/{repo}/resolve/main/{file}"), &["--range", &range], token));
                // Without it, only the size of the context is not known.
                let start = start.and_then(Result::ok).unwrap_or_default();
                let (each, problem) = look_inside(&start, cache);
                return Ok(json!({"repo": repo, "token_bytes": each, "problem": problem, "files": files.iter().map(one).collect::<Vec<_>>()}));
            }
            "/models/download" => {
                let dir = self.directory()?.to_path_buf();
                let repo = repository(&text("repo")?.unwrap_or_default())?;
                let file = text("file")?.unwrap_or_default();
                let Some((_, parts)) = remote_files(&repo, self.options.hub_token.as_deref())?.into_iter().find(|(name, _)| *name == file) else {
                    return Err(Refusal(404, format!("{repo} has no GGUF file {file:?}"), None));
                };
                self.download(repo, parts, dir)?;
            }
            "/models/cancel" => {
                let id = number("id")?.map(|id| id as u64);
                let mut all = self.downloads();
                let Some(at) = all.iter().position(|d| Some(d.id) == id) else {
                    return Err(Refusal(404, "there is no such download".into(), None));
                };
                if all[at].failure().is_some() {
                    all.remove(at).forget();
                } else {
                    // Its thread does the rest.
                    all[at].stop.store(true, Relaxed);
                }
            }
            "/models/delete" => {
                let dir = self.directory()?;
                let found = self.find(&body)?;
                if found.files.is_empty() || !found.files.iter().all(|f| f.parent() == Some(dir)) {
                    return bad("only the GGUF files of the directory of models can be deleted");
                }
                // Held until the end: nobody can load it meanwhile.
                let state = self.state();
                if state.loaded.iter().map(|f| &f.wish.path).chain(&state.loading).any(|p| same(p, &found.path)) {
                    return Err(Refusal(409, "the model is loaded: unload it first".into(), None));
                }
                for file in &found.files {
                    fs::remove_file(file).map_err(|e| Refusal(500, format!("{}: {e}", file.display()), None))?;
                }
            }
            other => return Err(Refusal(404, format!("there is no {other}"), None)),
        }
        Ok(json!({"success": true}))
    }

    /// Adds to a model an adapter of [`Options::loras`], which requests then name as `model`.
    fn load_adapter(&self, name: String, path: &Path, model: Option<String>) -> Result<(), Refusal> {
        let Some(dir) = &self.options.loras else {
            return Err(Refusal(403, "start the server with --lora-dir to load adapters".into(), None));
        };
        // A link out of it is out of it. Says the same of what is not there, for nobody to ask for files of others.
        let inside = fs::canonicalize(dir).and_then(|dir| Ok((fs::canonicalize(dir.join(path))?, dir)));
        let Some((path, _)) = inside.ok().filter(|(path, dir)| path.starts_with(dir)) else {
            return bad(format!("there is no {path:?} in the directory of adapters"));
        };
        let face = {
            let state = self.state();
            match &model {
                Some(model) => state.loaded.iter().find(|face| face.is(model)),
                None if state.loaded.len() > 1 => return bad("model must say which of the loaded ones it is for"),
                None => state.loaded.first(),
            }
            .map(Hold::new)
        };
        let Some(Hold(face, _)) = &face else {
            return Err(Refusal(404, "its model is not loaded".into(), Some("model_not_found")));
        };
        // Here and not in the thread of the model, for the others to go on writing meanwhile.
        let open = || forja::attempt(|| face.naming.open(&path)).and_then(|adapter| adapter);
        let adapter = catch_unwind(AssertUnwindSafe(open));
        let adapter = adapter.unwrap_or_else(|_| Err(forja::Error::Format("the adapter is not valid".into())));
        let adapter = adapter.map_err(|e| Refusal(400, e.to_string(), None))?;
        let known = |(known, wish): &(String, Wish)| *known == name || called(&wish.path, &name);
        let taken = name.is_empty()
            || self.loadable().unwrap_or_default().iter().any(known)
            || self.state().loaded.iter().any(|f| f.is(&name) || f.adapter(&name).is_some());
        if taken {
            return bad(format!("the name {name:?} is of another model or adapter, or empty"));
        }
        let (answer, place) = channel();
        let _ = face.orders.send(Order::Adapt(name, Box::new(adapter), answer));
        match place.recv() {
            Ok(Ok(())) => Ok(()),
            Ok(Err(why)) => bad(why),
            Err(_) => Err(Refusal(503, "the model was unloaded".into(), Some("model_not_loaded"))),
        }
    }

    fn list(&self) -> Result<Json, Refusal> {
        let found = self.found()?;
        let state = self.state();
        let one = |m: &Found| {
            let is = |p: Option<&PathBuf>| p.is_some_and(|p| same(p, &m.path));
            let current = state.loaded.iter().find(|f| is(Some(&f.wish.path)));
            let value = match (is(state.loading.as_ref()), current) {
                (true, _) => "loading",
                (false, Some(_)) => "loaded",
                (false, None) => "unloaded",
            };
            let mut out = json!({"id": m.id, "object": "model", "created": self.started, "owned_by": "inferllm-rs",
                "path": m.path.to_string_lossy(), "size": m.bytes, "deletable": !m.files.is_empty(), "adapter": m.adapter,
                "status": {"value": value}});
            if let Some((_, why, _)) = state.failed.as_ref().filter(|(path, ..)| is(Some(path))) {
                out["status"]["failed"] = true.into();
                out["status"]["error"] = why.as_str().into();
            }
            if let Some(face) = current {
                out["meta"] = json!({"n_ctx": face.context, "n_vocab": face.vocabulary, "setup": face.about});
            }
            out
        };
        let data: Vec<Json> = found.iter().map(one).collect();
        drop(state);
        let coming = |d: &Arc<Download>| {
            let bytes: u64 = d.parts.iter().map(|(_, size)| size).sum();
            json!({"id": d.id, "repo": d.repo, "file": d.parts[0].0, "size": bytes, "done": d.done(), "error": d.failure()})
        };
        let known = self.devices.get().map_or(&[][..], Vec::as_slice);
        if known.is_empty() {
            let devices = self.devices.clone();
            std::thread::spawn(move || {
                devices.get_or_init(|| {
                    let all = forja::Device::list();
                    // The CPU and Vulkan tell their memory without opening the device. To open the others takes
                    // seconds and some of that memory, so they are asked through Vulkan, or not at all.
                    let same = |d: &forja::DeviceInfo| {
                        let twin = all.iter().find(|v| v.id.starts_with("gpu:") && v.pci.is_some() && v.pci == d.pci);
                        twin.or(Some(d).filter(|d| d.id == "cpu")).map(|d| d.id.clone())
                    };
                    let real = all.iter().filter(|d| d.kind != forja::DeviceKind::SoftwareGpu);
                    real.map(|d| (json!({"id": d.id, "name": d.name}), same(d))).collect()
                });
            });
        }
        let with_memory = |(device, asks): &Known| {
            let (mut device, memory) = (device.clone(), asks.as_deref().and_then(forja::Device::memory));
            device["memory"] = memory.map(|m| m.total).into();
            device["free"] = memory.map(|m| m.free).into();
            device
        };
        let devices: Vec<Json> = known.iter().map(with_memory).collect();
        let device = self.options.setup.iter().find_map(|a| a.strip_prefix("--device=")).unwrap_or("cpu");
        Ok(json!({"object": "list", "data": data, "devices": devices,
            "defaults": {"device": device, "context": self.options.context.filter(|&n| n > 0)},
            "models_max": self.options.models_max.max(1),
            "directory": self.options.models.as_ref().map(|d| d.to_string_lossy()),
            "downloads": self.downloads().iter().map(coming).collect::<Vec<_>>()}))
    }

    fn download(&self, repo: String, parts: Parts, dir: PathBuf) -> Result<(), Refusal> {
        let conflict = |why: String| Err(Refusal(409, why, None));
        if parts.iter().all(|(file, _)| dir.join(local(file)).exists()) {
            return conflict(format!("{} is already in the directory", local(&parts[0].0)));
        }
        let mut all = self.downloads();
        // One that failed starts again where it was.
        all.retain(|d| d.failure().is_none() || local(&d.parts[0].0) != local(&parts[0].0));
        if all.iter().any(|d| d.parts.iter().any(|(a, _)| parts.iter().any(|(b, _)| local(a) == local(b)))) {
            return conflict(format!("{} is already coming", local(&parts[0].0)));
        }
        if all.iter().filter(|d| d.failure().is_none()).count() >= MAX_DOWNLOADS {
            return conflict(format!("{MAX_DOWNLOADS} downloads at once are the most"));
        }
        let id = self.answers.fetch_add(1, Relaxed);
        let token = self.options.hub_token.clone();
        let one = Download { id, repo, parts, dir, token, stop: AtomicBool::new(false), error: Mutex::new(None) };
        let one = Arc::new(one);
        all.push(one.clone());
        let list = self.downloads.clone();
        std::thread::spawn(move || {
            let end = one.run();
            let mut list = list.lock().unwrap_or_else(PoisonError::into_inner);
            match end {
                Err(why) if !one.stop.load(Relaxed) => {
                    *one.error.lock().unwrap_or_else(PoisonError::into_inner) = Some(why);
                }
                end => {
                    if end.is_err() {
                        one.forget();
                    }
                    list.retain(|d| d.id != one.id);
                }
            }
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repositories_and_names() {
        let ok = |text: &str| repository(text).ok();
        for text in ["a/b-GGUF", "https://huggingface.co/a/b-GGUF", " https://huggingface.co/a/b-GGUF/tree/main?x=1 "] {
            assert_eq!(ok(text).as_deref(), Some("a/b-GGUF"), "{text}");
        }
        for text in [
            "", "a", "a/b/c", "/b", "a/", "../b", "a/..", "-o/b", "a/-o", "a/b c", "a/b?x", "a/b%2f", "a/b\n",
            "http://huggingface.co/a/b", "https://huggingface.co.evil.example/a/b", "https://evil.example/a/b",
        ] {
            let trimmed = text == "a/b\n";
            assert_eq!(ok(text).is_some(), trimmed, "{text:?}");
        }
        for name in ["", ".", "..", ".x", "-x", "x.", "a\\b", "a:b", "a/b", "ñ"] {
            assert!(!plain(name), "{name:?}");
        }
    }

    #[test]
    fn searches() {
        let text = "qwen 3&sort=x#ñ".to_string();
        let one = Search { text, adapters: true, most: Some(8), sort: "likes", after: Some("ab%3D".into()) }.address();
        let end = "&base_model_relation=adapter&num_parameters=min:0,max:8&search=qwen%203%26sort%3Dx%23%C3%B1&cursor=ab%3D";
        assert!(one.starts_with("https://huggingface.co/api/models?") && one.ends_with(end), "{one}");
        let link = |rest: &str| format!("HTTP/1.1 200 OK\r\nLink: <https://huggingface.co/api/models?a=1&cursor={rest}\r\n\r\n");
        assert_eq!(next_page(&link("eyJ%3D>; rel=\"next\"")).as_deref(), Some("eyJ%3D"));
        for none in [link("a b>; rel=\"next\""), link("a>; rel=\"prev\""), "HTTP/1.1 200 OK\r\n\r\n".into()] {
            assert_eq!(next_page(&none), None, "{none}");
        }
    }

    /// The start of a file, cut anywhere, gives the values that are whole and never fails.
    #[test]
    fn metadata_of_a_cut_file() {
        let text = |s: &str| [&(s.len() as u64).to_le_bytes()[..], s.as_bytes()].concat();
        let mut file = [&b"GGUF\x03\0\0\0"[..], &[0; 16]].concat();
        file.extend([text("general.architecture"), 8u32.to_le_bytes().to_vec(), text("qwen3")].concat());
        let sizes = [("block_count", 36), ("embedding_length", 4096), ("attention.head_count", 32)];
        for (key, n) in sizes.into_iter().chain([("attention.head_count_kv", 8), ("attention.key_length", 128)]) {
            file.extend([text(&format!("qwen3.{key}")), 4u32.to_le_bytes().to_vec(), u32::to_le_bytes(n).to_vec()].concat());
        }
        let known = file.len();
        file.extend([text("tokenizer.ggml.model"), 8u32.to_le_bytes().to_vec(), text("gpt2")].concat());
        assert_eq!(look_inside(&file, DType::F16), (Some(2 * 36 * 8 * 128 * 2), None));
        // Its pre-tokenizer, when it is there.
        for (pre, taken) in [("qwen2", true), ("other", false)] {
            let file = [&file[..], &text("tokenizer.ggml.pre"), &8u32.to_le_bytes(), &text(pre)].concat();
            let (each, problem) = look_inside(&file, DType::F16);
            assert_eq!((each.is_some(), problem.is_none()), (taken, taken), "{problem:?}");
            assert!(taken || problem.unwrap().contains("other"));
        }
        let plamo = [&file[..known], &text("tokenizer.ggml.model"), &8u32.to_le_bytes(), &text("plamo2")].concat();
        assert!(look_inside(&plamo, DType::F16).1.unwrap().contains("plamo2"));
        // The same, of an architecture that there is not, and without the end.
        let other = file.windows(5).position(|w| w == b"qwen3").unwrap();
        file[other + 4] = b'9';
        assert!(look_inside(&file, DType::F16).1.unwrap().contains("qwen9"));
        assert_eq!(look_inside(&file[..known], DType::F16), (None, None));
        file[other + 4] = b'3';
        // A list that says it is longer than any file, and a list of lists.
        let list = |kind: u32| [text("list"), [9, kind].map(u32::to_le_bytes).concat(), u64::MAX.to_le_bytes().to_vec()].concat();
        for end in [list(8), list(9), list(4), Vec::new()] {
            file.truncate(known);
            file.extend(end);
            let config = Config::from_metadata(&first_metadata(&file)).unwrap();
            assert_eq!(config.token_bytes(DType::F32), Some(2 * 36 * 8 * 128 * 4));
            assert_eq!(config.token_bytes(DType::F16), Some(2 * 36 * 8 * 128 * 2));
            assert_eq!(config.token_bytes(DType::Q8_0), Some(2 * 36 * 8 * 136));
        }
        for cut in 0..known {
            let some = first_metadata(&file[..cut]);
            assert!(some.len() < 6, "{cut}");
        }
    }

    /// A download never goes on with what came from another place.
    #[test]
    fn unfinished_files_do_not_mix() {
        let part = |repo: &str, file: &str| {
            let (repo, dir) = (repo.into(), PathBuf::from("dir"));
            let one = Download { id: 0, repo, parts: Vec::new(), dir, token: None, stop: AtomicBool::new(false), error: Mutex::new(None) };
            one.places(file)
        };
        let all = [part("a/b", "x.gguf"), part("a/c", "x.gguf"), part("a/b", "d/x.gguf")];
        for (i, [whole, unfinished]) in all.iter().enumerate() {
            assert_eq!(whole, &PathBuf::from("dir").join("x.gguf"));
            assert_eq!(unfinished.parent(), Some(Path::new("dir")));
            assert!(all[..i].iter().all(|[_, other]| other != unfinished));
        }
    }

    #[test]
    fn files_in_parts_are_one() {
        assert_eq!(part_of("a-b-00002-of-00010.gguf"), Some(("a-b", 2, 10)));
        for name in ["a.gguf", "a-1-of-2.gguf", "a-00001-of-00002", "a-+0001-of-00002.gguf"] {
            assert_eq!(part_of(name), None, "{name}");
        }
        let names = ["b-00002-of-00002.gguf", "a.gguf", "b-00001-of-00002.gguf", "c-00001-of-00002.gguf", "b.gguf"];
        let all = whole_files(names.iter().map(|n| (n.to_string(), 5)).collect());
        let all: Vec<_> = all.iter().map(|(name, parts)| (name.as_str(), parts.len())).collect();
        let want = [("a.gguf", 1), ("b-00001-of-00002.gguf", 2), ("b.gguf", 1), ("c-00001-of-00002.gguf", 1)];
        assert_eq!(all, want);
    }
}
