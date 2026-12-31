//! A model by the name of its repository, as `-hf` of llama.cpp: it comes once and stays in a folder of the user.

use super::*;
use std::io::{IsTerminal, Write};

/// What is wanted when nothing is said, in order. After these, the first file.
const USUAL: [&str; 2] = ["Q4_K_M", "Q8_0"];
/// In the names of the files that go with a model and are not one: images, guesses of tokens and quantizing.
const OTHERS: [&str; 6] = ["mmproj", "mtp-", "dflash-", "eagle3-", "dspark-", "imatrix"];

/// Where the models go: `INFERLLM_CACHE`, or `inferllm-rs` in the cache folder of the user.
fn folder() -> Result<PathBuf, String> {
    let var = |name: &str| std::env::var_os(name).filter(|v| !v.is_empty()).map(PathBuf::from);
    if let Some(dir) = var("INFERLLM_CACHE") {
        return Ok(dir);
    }
    let base = if cfg!(windows) {
        var("LOCALAPPDATA")
    } else {
        let cache = if cfg!(target_os = "macos") { "Library/Caches" } else { ".cache" };
        var("XDG_CACHE_HOME").or_else(|| Some(var("HOME")?.join(cache)))
    };
    Ok(base.ok_or("there is no cache folder: say one in INFERLLM_CACHE")?.join("inferllm-rs"))
}

/// The file that is asked for: by its name, by its quantization, or the usual one.
fn choose<'a>(all: &'a [Whole], quant: Option<&str>, file: Option<&str>) -> Option<&'a Whole> {
    if let Some(file) = file {
        return all.iter().find(|(name, _)| name == file);
    }
    let models = || all.iter().filter(|(name, _)| !OTHERS.iter().any(|other| local(name).contains(other)));
    // Whole words, so that F16 is not BF16.
    let has = |name: &str, quant: &str| {
        let (name, quant) = (name.to_ascii_lowercase(), quant.to_ascii_lowercase());
        name.match_indices(&quant).any(|(at, _)| {
            (at == 0 || name[..at].ends_with(['-', '.', '/'])) && name[at + quant.len()..].starts_with(['-', '.'])
        })
    };
    let find = |quant: &str| models().find(|(name, _)| has(name, quant));
    match quant {
        Some(quant) => find(quant),
        None => USUAL.into_iter().find_map(find).or_else(|| models().next()),
    }
}

/// The files of a repository that are whole in its folder.
fn here(dir: &Path, inside: &str, out: &mut Parts) {
    for entry in fs::read_dir(dir).into_iter().flatten().flatten() {
        let Ok(name) = entry.file_name().into_string() else { continue };
        let name = format!("{inside}{name}");
        match fs::metadata(entry.path()) {
            Ok(about) if about.is_dir() => here(&entry.path(), &format!("{name}/"), out),
            Ok(about) if is_remote_gguf(&name) => out.push((name, about.len())),
            _ => {}
        }
    }
}

/// The path of the model that `OWNER/NAME[:QUANTIZATION]` or its `file` say, which comes from Hugging Face if it is
/// not here. Without connection, or with `offline`, the one that is here. `token` is that of a user of the site, for the
/// repositories that ask for permission.
pub fn from_hub(text: &str, file: Option<&str>, token: Option<&str>, offline: bool) -> Result<PathBuf, String> {
    // The colon of an address is not that of a quantization.
    let (name, quant) = match text.rsplit_once(':').filter(|(_, quant)| !quant.contains('/')) {
        Some((name, quant)) => (name, Some(quant)),
        None => (text, None),
    };
    if quant == Some("") {
        return Err(format!("{text}: there is no quantization after the colon"));
    }
    let token = token.map(str::trim).filter(|token| !token.is_empty());
    // It is written inside quotes for `curl`.
    if token.is_some_and(|token| !token.bytes().all(|b| b.is_ascii_alphanumeric() || b"_-.".contains(&b))) {
        return Err("the token of Hugging Face has characters that no token has".into());
    }
    let repo = repository(name).map_err(|e| e.1)?;
    let dir = folder()?.join(repo.replace('/', "--"));
    let path = |name: &str| dir.join(name);
    let wanted = file.or(quant).unwrap_or("a model");
    let cached = || {
        let mut all = Vec::new();
        here(&dir, "", &mut all);
        let whole = |(name, parts): &Whole| part_of(name).is_none_or(|(_, _, of)| parts.len() == of as usize);
        let all: Vec<Whole> = whole_files(all).into_iter().filter(whole).collect();
        choose(&all, quant, file).map(|(name, _)| path(name))
    };
    if offline {
        return cached().ok_or_else(|| format!("{repo}: {wanted} is not in {}", dir.display()));
    }
    let all = match remote_files(&repo, token) {
        Ok(all) => all,
        Err(Refusal(_, why, _)) => {
            let found = cached().ok_or(&why)?;
            eprintln!("warning: {why}. Using {}", found.display());
            return Ok(found);
        }
    };
    let Some((first, parts)) = choose(&all, quant, file) else {
        let names: Vec<&str> = all.iter().map(|(name, _)| name.as_str()).collect();
        return Err(match names.is_empty() {
            true => format!("{repo} has no GGUF files. A directory of Hugging Face has to be downloaded apart, and goes in -m"),
            false => format!("{repo} has not {wanted}. Its files: {}", names.join(", ")),
        });
    };
    let size = |name: &str| fs::metadata(path(name)).ok().map(|about| about.len());
    if parts.iter().all(|(name, _)| size(name).is_some()) {
        if parts.iter().any(|(name, bytes)| size(name) != Some(*bytes)) {
            eprintln!("warning: {repo} has changed since {} came: delete it to have the new one", path(first).display());
        }
        return Ok(path(first));
    }
    // Before many gigabytes come for nothing.
    let range = format!("0-{}", HEADER - 1);
    let start = fetch(&format!("{SITE}/{repo}/resolve/main/{first}"), &["--range", &range], token).map_err(|e| e.1)?;
    if let Some(why) = look_inside(&start, DType::F32).1 {
        return Err(format!("{first}: {why}"));
    }
    // The parts of a file are all in the same folder.
    let inside = path(first).parent().unwrap_or(&dir).to_path_buf();
    let because = |e: io::Error| format!("{}: {e}", inside.display());
    fs::create_dir_all(&inside).map_err(because)?;
    // Another program that asks for the same waits, and finds it whole. Where files have no locks, it goes on without.
    let lock = fs::File::create(inside.join(".lock")).map_err(because)?;
    let _ = lock.lock();
    let one = Download {
        id: 0,
        repo: repo.clone(),
        parts: parts.clone(),
        dir: inside,
        token: token.map(str::to_string),
        stop: AtomicBool::new(false),
        error: Mutex::new(None),
    };
    let total: u64 = parts.iter().map(|(_, bytes)| bytes).sum();
    let gib = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
    eprintln!("downloading {repo}/{first}, {:.2} GiB, to {}", gib(total), one.dir.display());
    let ended = AtomicBool::new(false);
    std::thread::scope(|threads| {
        if io::stderr().is_terminal() {
            threads.spawn(|| {
                while !ended.load(Relaxed) {
                    eprint!("\r{:.2} of {:.2} GiB ", gib(one.done()), gib(total));
                    let _ = io::stderr().flush();
                    std::thread::sleep(Duration::from_millis(500));
                }
                eprintln!();
            });
        }
        let end = one.run();
        ended.store(true, Relaxed);
        end
    })
    .map_err(|why| format!("{why} (asked again, it goes on where it was)"))?;
    Ok(path(first))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_file_that_is_asked_for() {
        let all = |names: &[&str]| whole_files(names.iter().map(|n| (n.to_string(), 5)).collect());
        let some = all(&[
            "BF16/m-BF16.gguf", "m-F16.gguf", "m-Q4_K_S.gguf", "m.q8_0.gguf", "mmproj-m-Q4_K_M.gguf", "imatrix-Q4_K_M.gguf",
            "m-Q2_K-00001-of-00002.gguf", "m-Q2_K-00002-of-00002.gguf",
        ]);
        let get = |quant, file| choose(&some, quant, file).map(|(name, parts)| (name.as_str(), parts.len()));
        assert_eq!(get(None, None), Some(("m.q8_0.gguf", 1)));
        assert_eq!(get(Some("f16"), None), Some(("m-F16.gguf", 1)));
        assert_eq!(get(Some("bf16"), None), Some(("BF16/m-BF16.gguf", 1)));
        assert_eq!(get(Some("Q2_K"), None), Some(("m-Q2_K-00001-of-00002.gguf", 2)));
        for none in ["Q4_K_M", "Q4_K", "K_S", "Q6_K"] {
            assert_eq!(get(Some(none), None), None, "{none}");
        }
        assert_eq!(get(Some("f16"), Some("mmproj-m-Q4_K_M.gguf")), Some(("mmproj-m-Q4_K_M.gguf", 1)));
        assert_eq!(get(None, Some("other.gguf")), None);
        let first = all(&["mmproj-a.gguf", "b-Q3_K.gguf", "c-IQ2.gguf"]);
        assert_eq!(choose(&first, None, None).unwrap().0, "b-Q3_K.gguf");
        assert_eq!(choose(&all(&["m-Q8_0.gguf", "m-Q4_K_M.gguf"]), None, None).unwrap().0, "m-Q4_K_M.gguf");
        assert!(choose(&all(&["mmproj-a.gguf"]), None, None).is_none());
    }
}
