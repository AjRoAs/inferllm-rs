//! What the texts of a [`Batch`] have read, in files, to go on after the program starts again. Each file is a
//! safetensors with the tensors of a [`Session`], and its tokens in the metadata: at the start only the headers are
//! read. The threads that write and read are others, so no text waits for the disk but the one that needs a file.
//!
//! The files are not to be trusted: one that does not have the sum, the types and the shapes that it should is deleted
//! and its text is read again.

use super::*;
use forja::{Tensor, io};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{ErrorKind, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::thread::JoinHandle;
use std::time::{Duration, SystemTime};

/// A file has to save this many tokens to be worth writing or reading.
pub(super) const LONG: usize = 256;
/// Enough for a state to have nothing beside what it needs: see [`Session::pack`].
pub(super) const PROBE: usize = 64;
/// The end of the names. Before it go the model and the tokens, 16 digits each.
const END: &str = ".kv.safetensors";
/// Changes with what the files have.
const VERSION: &str = "1";

/// Not against somebody who wants to deceive, only against damage.
#[derive(Clone, Copy)]
struct Sum(u64);

impl Sum {
    fn new() -> Sum {
        Sum(0xcbf2_9ce4_8422_2325)
    }
    fn word(&mut self, word: u64) {
        self.0 = (self.0 ^ word).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        self.0 ^= self.0 >> 32;
    }
    fn bytes(&mut self, bytes: &[u8]) {
        self.word(bytes.len() as u64);
        let (words, rest) = bytes.as_chunks::<8>();
        words.iter().for_each(|w| self.word(u64::from_le_bytes(*w)));
        rest.iter().for_each(|&b| self.word(b as u64));
    }
}

/// A number for a model: of its files, or those in its directories, their sizes, dates and some of their bytes, and of
/// `rest`, all else that changes what it computes.
pub fn fingerprint(paths: &[PathBuf], rest: &str) -> Result<u64> {
    const BLOCK: usize = 4096;
    let mut files = Vec::new();
    for path in paths {
        if path.is_dir() {
            let mut inside = fs::read_dir(path)?.map(|e| Ok(e?.path())).collect::<Result<Vec<_>>>()?;
            inside.sort();
            files.extend(inside.into_iter().filter(|p| p.is_file()));
        } else {
            files.push(path.clone());
        }
    }
    let mut sum = Sum::new();
    sum.bytes(rest.as_bytes());
    sum.bytes(env!("CARGO_PKG_VERSION").as_bytes());
    for path in files {
        let mut file = File::open(path)?;
        let about = file.metadata()?;
        let (len, date) = (about.len(), about.modified()?.duration_since(SystemTime::UNIX_EPOCH).unwrap_or_default());
        sum.word(len);
        sum.word(date.as_nanos() as u64);
        let mut block = Vec::with_capacity(BLOCK);
        for i in 0..256 {
            block.clear();
            file.seek(SeekFrom::Start(len / 256 * i))?;
            file.by_ref().take(BLOCK as u64).read_to_end(&mut block)?;
            sum.bytes(&block);
        }
    }
    Ok(sum.0)
}

/// What is known of a file from its header.
#[derive(Clone)]
struct Entry {
    path: PathBuf,
    seen: Vec<u32>,
    strengths: Vec<f32>,
    /// Where the text can go back to, for a state that does not go back to any position.
    points: Option<Vec<usize>>,
}

impl Entry {
    fn reachable(&self, len: usize) -> usize {
        match &self.points {
            Some(points) if len < self.seen.len() => points.iter().copied().rfind(|&at| at <= len).unwrap_or(0),
            _ => len,
        }
    }

    /// Whether what it has is all in a text of `strengths` that starts with `seen`.
    fn within(&self, seen: &[u32], strengths: &[f32]) -> bool {
        self.strengths == strengths && seen.starts_with(&self.seen)
    }

    fn metadata(&self, tensors: &BTreeMap<String, Tensor>) -> BTreeMap<String, String> {
        let words = |all: &mut dyn Iterator<Item = u64>| all.map(|n| n.to_string()).collect::<Vec<_>>().join(" ");
        let mut all = BTreeMap::from([
            ("version".to_string(), VERSION.to_string()),
            ("tokens".to_string(), words(&mut self.seen.iter().map(|&t| t as u64))),
            ("strengths".to_string(), words(&mut self.strengths.iter().map(|s| s.to_bits() as u64))),
        ]);
        if let Some(points) = &self.points {
            all.insert("points".to_string(), words(&mut points.iter().map(|&p| p as u64)));
        }
        let mut sum = Sum::new();
        for (key, value) in &all {
            sum.bytes(key.as_bytes());
            sum.bytes(value.as_bytes());
        }
        for (name, t) in tensors {
            sum.bytes(name.as_bytes());
            t.shape().iter().for_each(|&n| sum.word(n as u64));
            sum.bytes(&t.to_bytes());
        }
        all.insert("sum".to_string(), format!("{:016x}", sum.0));
        all
    }

    /// From the header, without looking at the sum.
    fn open(path: PathBuf) -> Result<Entry> {
        let all = io::read_metadata(&path)?;
        if all.get("version").is_none_or(|v| v != VERSION) {
            return Err(Error::Format("another version".into()));
        }
        let words = |key: &str| {
            let numbers = all.get(key).map(|text| text.split_whitespace().map(str::parse::<u32>).collect());
            numbers.transpose().map_err(|_| Error::Format(format!("{key} are not numbers")))
        };
        let needed = |key: &str| words(key)?.ok_or_else(|| Error::Format(format!("without {key}")));
        let (seen, strengths): (Vec<u32>, Vec<u32>) = (needed("tokens")?, needed("strengths")?);
        let points = words("points")?.map(|all| all.into_iter().map(|p| p as usize).collect::<Vec<_>>());
        if seen.is_empty() || points.iter().flatten().any(|&p| p == 0 || p > seen.len()) {
            return Err(Error::Format("positions that are not there".into()));
        }
        if !points.iter().all(|p| p.is_sorted_by(|a, b| a < b)) {
            return Err(Error::Format("points out of order".into()));
        }
        Ok(Entry { path, seen, strengths: strengths.into_iter().map(f32::from_bits).collect(), points })
    }

    /// All of it, if it is whole and as `like`.
    fn read(&self, like: &Session) -> Result<Session> {
        let tensors = io::load(&self.path, &Device::cpu())?;
        if io::read_metadata(&self.path)? != self.metadata(&tensors) {
            return Err(Error::Format("the sum is another".into()));
        }
        let session = Session::unpack(like, self.seen.len(), self.points.as_deref().unwrap_or_default(), tensors)?;
        // The date says when it was last of use.
        let _ = File::options().append(true).open(&self.path).and_then(|f| f.set_modified(SystemTime::now()));
        Ok(session)
    }
}

/// Whether a file has a name of ours.
fn ours(path: &Path) -> bool {
    let name = path.file_name().and_then(|n| n.to_str()).and_then(|n| n.strip_suffix(END));
    let digits = |part: &str| part.len() == 16 && part.bytes().all(|b| b.is_ascii_hexdigit());
    name.and_then(|n| n.split_once('-')).is_some_and(|(model, tokens)| digits(model) && digits(tokens))
}

/// Deletes the files of any model used longest ago until the others take `most` bytes, and says which ones.
fn trim(dir: &Path, most: u64) -> Result<Vec<PathBuf>> {
    let mut all = Vec::new();
    for entry in fs::read_dir(dir)?.flatten().filter(|e| ours(&e.path())) {
        // Another program may delete them too.
        if let Ok(about) = entry.metadata() {
            all.push((about.modified()?, about.len(), entry.path()));
        }
    }
    all.sort();
    let mut total: u64 = all.iter().map(|(_, len, _)| len).sum();
    let mut gone = Vec::new();
    for (_, len, path) in all {
        if total <= most {
            break;
        }
        let _ = fs::remove_file(&path);
        total -= len;
        gone.push(path);
    }
    Ok(gone)
}

/// The directory of the files, for the one that is its own and nobody else: they say what the users wrote.
pub fn directory(path: &Path) -> Result<()> {
    let mut new = fs::DirBuilder::new();
    new.recursive(true);
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut new, 0o700);
    Ok(new.create(path)?)
}

pub(super) struct Disk {
    dir: PathBuf,
    /// Bytes of all the files.
    most: u64,
    model: u64,
    /// A sequence of [`PROBE`] tokens, on the host: the types and shapes of its tensors are those of any other.
    like: Session,
    entries: Vec<Entry>,
    /// What is being written, which returns the files that it deleted.
    writing: Option<(Entry, JoinHandle<Result<Vec<PathBuf>>>)>,
    reading: Option<(Entry, JoinHandle<Result<Session>>)>,
    /// After a failure to write.
    broken: bool,
    /// How many adapters the model was loaded with. The texts with others are not written: after the server starts again
    /// their places can be of different ones.
    pub adapters: usize,
}

impl Disk {
    pub fn open(dir: &Path, most: u64, model: u64, like: Session) -> Result<Disk> {
        directory(dir)?;
        let mut entries = Vec::new();
        for file in fs::read_dir(dir)?.flatten() {
            let path = file.path();
            let left = path.to_str().and_then(|p| p.strip_suffix(".tmp")).is_some_and(|p| ours(Path::new(p)));
            let age = || file.metadata().ok()?.modified().ok()?.elapsed().ok();
            if left && age().is_some_and(|age| age > Duration::from_secs(3600)) {
                // Of a program that did not get to its end.
                let _ = fs::remove_file(&path);
            }
            if ours(&path) && file.file_name().to_string_lossy().starts_with(&format!("{model:016x}")) {
                match Entry::open(path.clone()) {
                    Ok(entry) => entries.push(entry),
                    Err(e) => discard(&path, &e),
                }
            }
        }
        Ok(Disk { dir: dir.to_path_buf(), most, model, like, entries, writing: None, reading: None, broken: false, adapters: 0 })
    }

    /// Whether there is no need to write a text: it is in a file already, it is short or it does not fit.
    pub fn has(&self, seen: &[u32], strengths: &[f32], bytes: usize) -> bool {
        let whole = |e: &Entry| e.strengths == strengths && e.seen.starts_with(seen) && e.reachable(seen.len()) == seen.len();
        seen.len() < LONG || strengths.len() > self.adapters || bytes as u64 > self.most || self.entries.iter().any(whole)
    }

    /// Whether it can write now. If it is writing, it will be able later.
    pub fn free(&mut self) -> bool {
        self.poll();
        !self.broken && self.writing.is_none()
    }

    pub fn is_writing(&self) -> bool {
        self.writing.is_some()
    }

    /// Starts to write a session that is on the host.
    pub fn write(&mut self, session: &Session, seen: &[u32], strengths: &[f32]) {
        let (tensors, points) = session.pack(&self.like);
        let mut name = Sum::new();
        seen.iter().for_each(|&t| name.word(t as u64));
        strengths.iter().for_each(|s| name.word(s.to_bits() as u64));
        let path = self.dir.join(format!("{:016x}-{:016x}{END}", self.model, name.0));
        let entry = Entry { path, seen: seen.to_vec(), strengths: strengths.to_vec(), points };
        // Those that save little beside this one.
        let within = |e: &&Entry| {
            e.path != entry.path && e.within(seen, strengths) && entry.reachable(e.seen.len()) + LONG > e.seen.len()
        };
        let old: Vec<PathBuf> = self.entries.iter().filter(within).map(|e| e.path.clone()).collect();
        let (new, dir, most) = (entry.clone(), self.dir.clone(), self.most);
        let write = move || {
            io::save_with_metadata(&new.path, &tensors, &new.metadata(&tensors))?;
            old.iter().for_each(|path| drop(fs::remove_file(path)));
            Ok([old, trim(&dir, most)?].concat())
        };
        self.writing = Some((entry, std::thread::spawn(write)));
    }

    /// Notes what has been written.
    fn poll(&mut self) {
        let Some((entry, done)) = self.writing.take_if(|(_, thread)| thread.is_finished()) else { return };
        match done.join().unwrap_or_else(|_| Err(Error::Format("the thread that writes failed".into()))) {
            Ok(gone) => {
                self.entries.retain(|e| e.path != entry.path);
                self.entries.push(entry);
                self.entries.retain(|e| !gone.contains(&e.path));
            }
            Err(e) => {
                eprintln!("{}: {e}; no more conversations will be written", self.dir.display());
                self.broken = true;
            }
        }
    }

    /// Whether a text of these tokens has to wait for a file, which it starts to read, because it saves many more than
    /// the `kept` that are in memory.
    pub fn wait(&mut self, tokens: &[u32], strengths: &[f32], kept: usize) -> bool {
        self.poll();
        let have = |e: &Entry| if e.strengths == strengths { e.reachable(common(&e.seen, tokens)) } else { 0 };
        let best = self.entries.iter().max_by_key(|e| have(e)).filter(|e| have(e) >= kept + LONG);
        let Some(entry) = best else { return false };
        if self.reading.is_none() {
            let (one, like) = (entry.clone(), self.like.clone());
            self.reading = Some((entry.clone(), std::thread::spawn(move || one.read(&like))));
        }
        true
    }

    pub fn is_reading(&self) -> bool {
        self.reading.is_some()
    }

    /// What has been read, with its tokens and strengths.
    pub fn arrived(&mut self) -> Option<(Session, Vec<u32>, Vec<f32>)> {
        let (entry, done) = self.reading.take_if(|(_, thread)| thread.is_finished())?;
        match done.join().unwrap_or_else(|_| Err(Error::Format("the thread that reads failed".into()))) {
            Ok(session) => Some((session, entry.seen, entry.strengths)),
            Err(e) => {
                self.entries.retain(|e| e.path != entry.path);
                discard(&entry.path, &e);
                None
            }
        }
    }
}

impl Drop for Disk {
    /// A file half written would be of no use.
    fn drop(&mut self) {
        if let Some((_, thread)) = self.writing.take() {
            let _ = thread.join();
        }
    }
}

fn discard(path: &Path, why: &Error) {
    // Another program with the same directory may have deleted it.
    if !matches!(why, Error::Io(e) if e.kind() == ErrorKind::NotFound) {
        eprintln!("{}: {why}; it is deleted, and its text will be read again", path.display());
        let _ = fs::remove_file(path);
    }
}
