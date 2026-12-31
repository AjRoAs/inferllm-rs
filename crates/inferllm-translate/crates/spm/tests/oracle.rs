//! Against Google's library: see scripts/gen_spm_fixtures.py. `SPM_CASES=model:cases[,...]` adds
//! other models.

use spm::Spm;

fn check(model: &[u8], cases: &str, name: &str) {
    let spm = Spm::from_bytes(model).unwrap();
    let mut wrong = 0;
    for line in cases.lines() {
        let (text, ids, pieces, back, some, some_text): (String, Vec<u32>, Vec<String>, String, Vec<u32>, String) =
            serde_json::from_str(line).unwrap();
        let tokens = spm.encode(&text);
        let got: Vec<u32> = tokens.iter().map(|t| t.id).collect();
        let surfaces: Vec<&str> = tokens.iter().map(|t| t.text.as_str()).collect();
        for (what, got, want) in [
            ("ids", format!("{got:?}"), format!("{ids:?}")),
            ("pieces", format!("{surfaces:?}"), format!("{pieces:?}")),
            ("decode", format!("{:?}", spm.decode(&ids)), format!("{back:?}")),
            ("decode any", format!("{some:?} {:?}", spm.decode(&some)), format!("{some:?} {some_text:?}")),
        ] {
            if got != want {
                wrong += 1;
                if wrong < 6 {
                    eprintln!("{name}: {what} of {text:?}\n  got  {got}\n  want {want}");
                }
            }
        }
    }
    assert!(cases.lines().count() > 200);
    assert_eq!(wrong, 0, "{name}: {wrong} differences");
}

macro_rules! oracle {
    ($($test:ident $file:literal)*) => {$(
        #[test]
        fn $test() {
            check(
                include_bytes!(concat!("data/", $file, ".model")),
                include_str!(concat!("data/", $file, ".jsonl")),
                $file,
            );
        }
    )*};
}

oracle! {
    unigram "unigram"
    bpe "bpe"
    bpe_with_byte_fallback "bpe-bytes"
    unigram_without_first_space "unigram-bare"
}

#[test]
fn models_named_in_the_environment() {
    for pair in std::env::var("SPM_CASES").unwrap_or_default().split(',').filter(|p| !p.is_empty()) {
        let (model, cases) = pair.split_once(':').unwrap();
        check(&std::fs::read(model).unwrap(), &std::fs::read_to_string(cases).unwrap(), pair);
    }
}

/// A damaged file is an error, or a model that still encodes: never a panic.
#[test]
fn damaged_files() {
    let good = include_bytes!("data/unigram.model");
    let mut seed = 1u64;
    let mut random = |n: usize| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as usize % n
    };
    for round in 0..400 {
        let mut bad = good.to_vec();
        for _ in 0..1 + round % 8 {
            let i = random(bad.len());
            bad[i] = random(256) as u8;
        }
        if round % 5 == 0 {
            bad.truncate(random(good.len()));
        }
        if let Ok(spm) = Spm::from_bytes(&bad) {
            let ids = spm.encode_ids("Hola, señor: ½ ﬁn “x” 中文 [UNO] e\u{301}  fin");
            spm.decode(&ids);
        }
    }
}
