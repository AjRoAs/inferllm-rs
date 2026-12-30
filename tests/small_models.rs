//! Qwen3.5 and Hy-MT2 with tiny random weights against transformers: scripts/gen_small_models.py
//! writes them. Real models are in docs/RESULTADOS.md.

use forja::{Device, Setup};
use inferllm_rs::Source;
use std::path::PathBuf;

fn setup() -> Setup {
    let id = std::env::var("FORJA_TEST_DEVICE").unwrap_or_else(|_| "cpu".into());
    Setup::new(&Device::open(&id).unwrap())
}

fn dir(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(name)
}

/// The tokens of the case, and the logits after each one.
fn case(name: &str) -> (Vec<u32>, Vec<Vec<f32>>) {
    let text = std::fs::read_to_string(dir(name).join("logits.json")).unwrap();
    let v: serde_json::Value = serde_json::from_str(&text).unwrap();
    let of = |k: &str| v[k].clone();
    (
        serde_json::from_value(of("ids")).unwrap(),
        serde_json::from_value(of("logits")).unwrap(),
    )
}

fn close(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    let worst = got
        .iter()
        .zip(want)
        .map(|(a, b)| if a.is_nan() { f32::MAX } else { (a - b).abs() });
    let worst = worst.fold(0.0, f32::max);
    // The logits go up to 30. transformers in f32 is at 1.4e-4 of these, which are in f64, with
    // Qwen3.5, and at 1.2e-5 with Hy-MT2. CUDA FMA on Mixtral lands around 1.2e-4.
    let most = if what.contains("qwen35") {
        1e-3
    } else if what.contains("mixtral") {
        2e-4
    } else {
        1e-4
    };
    assert!(worst < most, "{what}: {worst}");
}

#[test]
fn logits_are_those_of_transformers() {
    for name in ["small-qwen35", "small-hunyuan", "small-mixtral", "small-mamba"] {
        let source = Source::open(dir(name), &setup()).unwrap();
        let model = source.load().unwrap();
        let (ids, want) = case(name);
        let all = model.logits(&ids, 0, ids.len()).to_vec();
        close(&all, &want.concat(), &format!("{name}, whole"));

        // In parts of several lengths, with what a session remembers.
        let mut session = model.session(None);
        let mut at = 0;
        let chunks: &[usize] = if ids.len() == 40 {
            &[1, 2, 7, 1, 1, 13, 3, 12]
        } else {
            &[1, 2, 7, 1, 1, 10, 3, 7]
        };
        for &len in chunks {
            let got = model.forward(&ids[at..at + len], &mut session).to_vec();
            at += len;
            close(&got, &want[at - 1], &format!("{name}, up to {at}"));
            assert_eq!(session.len(), at);
        }
        assert_eq!(at, ids.len());

        // Back to an earlier position, or to the start if the model cannot go there.
        let mut fork = session.clone();
        let kept = fork.truncate(17);
        let linear = matches!(name, "small-qwen35" | "small-mamba");
        assert_eq!(kept, if linear { 0 } else { 17 });
        assert_eq!(fork.len(), kept);
        close(
            &model.forward(&ids[kept..], &mut fork).to_vec(),
            &want[at - 1],
            &format!("{name}, again"),
        );
        assert_eq!((session.truncate(100), session.len()), (at, at));
    }
}

/// Dory 2.0 against its graph in f64, which scripts/gen_small_dory.py has, with the loops of the file
/// and with others.
#[test]
fn layers_that_repeat() {
    let text = std::fs::read_to_string(dir("small-dory").join("logits.json")).unwrap();
    let case: serde_json::Value = serde_json::from_str(&text).unwrap();
    let ids: Vec<u32> = serde_json::from_value(case["ids"].clone()).unwrap();
    for loops in [3, 1] {
        let want: Vec<Vec<f32>> = serde_json::from_value(case["loops"][loops.to_string()].clone()).unwrap();
        let mut source = Source::open(dir("small-dory").join("model.gguf"), &setup()).unwrap();
        if loops != 3 {
            source.set_loops(loops).unwrap();
        }
        let model = source.load().unwrap();
        close(&model.logits(&ids, 0, ids.len()).to_vec(), &want.concat(), &format!("{loops} loops, whole"));
        close(&model.logits(&ids, 7, 3).to_vec(), &want[7..10].concat(), &format!("{loops} loops, some"));

        let (mut session, mut at) = (model.session(None), 0);
        for len in [1, 2, 7, 1, 1, 10, 3, 7] {
            let got = model.forward(&ids[at..at + len], &mut session).to_vec();
            at += len;
            close(&got, &want[at - 1], &format!("{loops} loops, up to {at}"));
        }
        assert_eq!((session.len(), session.truncate(17), session.len()), (32, 0, 0));
        close(&model.forward(&ids, &mut session).to_vec(), &want[31], &format!("{loops} loops, again"));
    }
    let mut source = Source::open(dir("small-dory").join("model.gguf"), &setup()).unwrap();
    assert!(source.set_loops(0).is_err() && source.set_loops(5).is_err());
    assert!(Source::open(dir("small-mamba"), &setup()).unwrap().set_loops(1).is_err());
}

/// A GGUF file made from the directory gives the same.
#[test]
fn converted_models_are_the_same() {
    for name in ["small-qwen35", "small-hunyuan", "small-mixtral", "small-mamba"] {
        let path =
            std::env::temp_dir().join(format!("inferllm-{name}-{}.gguf", std::process::id()));
        Source::open(dir(name), &Setup::default())
            .unwrap()
            .save(&path)
            .unwrap();
        let source = Source::open(&path, &setup()).unwrap();
        let (model, tokenizer) = (source.load(), source.tokenizer());
        std::fs::remove_file(&path).unwrap();
        let (ids, want) = case(name);
        close(
            &model.unwrap().logits(&ids, 0, ids.len()).to_vec(),
            &want.concat(),
            name,
        );
        let tokenizer = tokenizer.unwrap();
        if matches!(name, "small-qwen35" | "small-hunyuan") {
            assert_eq!(
                tokenizer.encode("a<think><|end|>", true),
                [b'a' as u32, 303, 300],
                "{name}"
            );
        }
        assert!(tokenizer.is_end(300));
    }
}
