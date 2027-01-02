//! Conversations that go on from the files of another run.

mod small;
#[path = "small/texts.rs"]
mod texts;

use forja::DType;
use inferllm_rs::batch::{Batch, Request, directory, fingerprint};
use inferllm_rs::{Model, Source, Tokenizer};
use small::{Dir, setup};
use std::path::{Path, PathBuf};
use std::time::Duration;
use texts::{All, Got, finish, greedy, open, open_heads, tokens};

fn kept(name: &str) -> (Model, Tokenizer) {
    let source = Source::open(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data").join(name), &setup()).unwrap();
    let mut model = source.load().unwrap();
    model.config.context = 4096;
    (model, source.tokenizer().unwrap())
}

fn files(dir: &Path) -> Vec<PathBuf> {
    let mut all: Vec<_> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).collect();
    all.sort();
    all
}

fn save(batch: &mut Batch) {
    while batch.save() {
        std::thread::sleep(Duration::from_millis(1));
    }
}

fn ask(batch: &mut Batch, prompt: &[u32], mark: Option<usize>) -> Got {
    let mut all = All::new();
    let id = batch.submit(Request { ignore_end: true, mark, ..greedy(prompt.to_vec(), 12) }).unwrap();
    finish(batch, &mut all);
    all.remove(&id).unwrap()
}

/// With every kind of state, what one run read is there for the next one, and the text is the same.
#[test]
fn another_run_goes_on_from_the_files() {
    let mut models = vec![("small", open("disk")), ("one", open_heads("disk-heads", 1, 1))];
    models.extend(["small-qwen35", "small-qwen4moe", "small-mamba", "small-mamba2", "small-rwkv7", "small-granitehybrid", "small-falcon-h1", "small-dory", "small-qwen3moe"].map(|name| (name, kept(name))));
    for (name, (model, tokenizer)) in models {
        let text = |n, seed| -> Vec<u32> { tokens(n, seed).iter().map(|t| t % model.vocabulary() as u32).collect() };
        for cache in [None, Some(if name == "one" { DType::Q8_0 } else { DType::F16 })] {
            let dir = Dir::new(&format!("disk-{name}-{cache:?}"));
            let run = |most: u64, id: u64| Batch::new(&model, &tokenizer, 2, 4096, cache).disk(&dir.0, most, id).unwrap();
            let without = |prompt: &[u32], mark| ask(&mut Batch::new(&model, &tokenizer, 1, 4096, cache), prompt, mark);
            let first = text(600, 3);
            let mut batch = run(u64::MAX, 1);
            let begun = ask(&mut batch, &first, Some(590));
            ask(&mut batch, &text(40, 4), None);
            save(&mut batch);
            assert_eq!(files(&dir.0).len(), 1, "{name}: the short one is not worth it");
            assert!(!batch.save());
            // The same prompt again, the next turn, and one that leaves the text halfway.
            let next = [&first[..], &begun.tokens, &text(5, 5)].concat();
            let half = [&first[..400], &text(9, 6)].concat();
            let linear = !model.session(None).can_rewind();
            for (prompt, all) in [(&first, if linear { 590 } else { 599 }), (&next, 611), (&half, if linear { 0 } else { 400 })] {
                let want = without(prompt, Some(prompt.len() - 2));
                let got = ask(&mut run(u64::MAX, 1), prompt, Some(prompt.len() - 2));
                assert_eq!((got.cached, &got.tokens), (all, &want.tokens), "{name}, {cache:?}, {} tokens", prompt.len());
            }
            // The next turn takes the place of the one before, and another model does not see it.
            let mut batch = run(u64::MAX, 1);
            ask(&mut batch, &next, None);
            save(&mut batch);
            assert_eq!(files(&dir.0).len(), 1, "{name}");
            assert_eq!(ask(&mut run(u64::MAX, 2), &next, None).cached, 0);
            // Damaged anywhere, it is read again and the file goes.
            let whole = std::fs::read(&files(&dir.0)[0]).unwrap();
            let path = files(&dir.0).remove(0);
            for at in [4, 30, whole.len() / 2, whole.len() - 1] {
                let mut bad = whole.clone();
                bad[at] ^= 5;
                std::fs::write(&path, bad).unwrap();
                let got = ask(&mut run(u64::MAX, 1), &next, None);
                assert_eq!((got.cached, got.tokens), (0, without(&next, None).tokens), "{name}, byte {at}");
                assert!(files(&dir.0).is_empty(), "{name}, byte {at}");
            }
            std::fs::write(&path, &whole[..whole.len() - 9]).unwrap();
            assert_eq!(ask(&mut run(u64::MAX, 1), &next, None).cached, 0);
            assert!(files(&dir.0).is_empty());
            // There is room for two: the one used longest ago goes, and not what is of others.
            std::fs::write(dir.0.join("notes.txt"), "mine").unwrap();
            let mut batch = run(u64::MAX, 1);
            ask(&mut batch, &text(600, 9), None);
            save(&mut batch);
            let size = files(&dir.0).iter().map(|f| f.metadata().unwrap().len()).max().unwrap();
            let mut batch = run(size * 5 / 2, 1);
            std::thread::sleep(Duration::from_millis(15));
            for seed in 10..14 {
                ask(&mut batch, &text(600, seed), None);
                save(&mut batch);
                std::thread::sleep(Duration::from_millis(15));
            }
            assert_eq!(files(&dir.0).len(), 3, "{name}");
            let mut batch = run(u64::MAX, 1);
            assert_eq!(ask(&mut batch, &text(600, 11), None).cached, 0);
            assert!(ask(&mut batch, &[text(600, 12), text(12, 1)].concat(), None).cached >= if linear { 0 } else { 600 });
        }
    }
}

/// A file of another shape with a good sum is not taken, and one text that waits for a file does not stop another.
#[test]
fn a_file_of_other_shapes_is_not_taken() {
    let (dir, long) = (Dir::new("disk-shapes"), tokens(700, 8));
    let ((one, tokenizer), (other, _)) = (open("disk-one"), kept("small-qwen3moe"));
    let mut batch = Batch::new(&one, &tokenizer, 1, 4096, None).disk(&dir.0, u64::MAX, 7).unwrap();
    let want = ask(&mut batch, &long, None);
    save(&mut batch);
    // In another type.
    let mut batch = Batch::new(&one, &tokenizer, 1, 4096, Some(DType::F16)).disk(&dir.0, u64::MAX, 7).unwrap();
    assert_eq!(ask(&mut batch, &long, None).cached, 0);
    assert!(files(&dir.0).is_empty());
    let mut batch = Batch::new(&one, &tokenizer, 2, 4096, None).disk(&dir.0, u64::MAX, 7).unwrap();
    ask(&mut batch, &long, None);
    save(&mut batch);
    let text: Vec<u32> = long.iter().map(|t| t % other.vocabulary() as u32).collect();
    let _ = ask(&mut Batch::new(&other, &tokenizer, 1, 4096, None).disk(&dir.0, u64::MAX, 7).unwrap(), &text, None);

    let mut batch = Batch::new(&one, &tokenizer, 1, 4096, None).disk(&dir.0, u64::MAX, 7).unwrap();
    let ids = [&long, &tokens(30, 1), &long].map(|p| {
        batch.submit(Request { ignore_end: true, ..greedy(p.clone(), 12) }).unwrap()
    });
    let mut all = All::new();
    finish(&mut batch, &mut all);
    assert_eq!((&all[&ids[0]].tokens, &all[&ids[2]].tokens), (&want.tokens, &want.tokens));
    assert!(ids.iter().all(|id| all[id].tokens.len() == 12));
}

/// The number of a model changes with its files and with how it runs.
#[test]
fn a_model_has_its_number() {
    let dir = Dir::new("disk-print");
    directory(&dir.0).unwrap();
    let path = dir.0.join("weights");
    std::fs::write(&path, vec![1; 100_000]).unwrap();
    let of = |rest: &str| fingerprint(std::slice::from_ref(&dir.0), rest).unwrap();
    let first = of("f32");
    assert_eq!(first, of("f32"));
    assert_ne!(first, of("f16"));
    let date = std::fs::metadata(&path).unwrap().modified().unwrap();
    let mut bytes = vec![1; 100_000];
    bytes[0] = 2;
    std::fs::write(&path, bytes).unwrap();
    std::fs::File::options().append(true).open(&path).unwrap().set_modified(date).unwrap();
    assert_ne!(first, of("f32"));
    assert!(fingerprint(&[dir.0.join("none")], "").is_err());
}
