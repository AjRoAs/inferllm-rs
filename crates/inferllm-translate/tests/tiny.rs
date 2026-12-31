//! Two tiny models with random weights against transformers (scripts/gen_tiny_fixtures.py), on the
//! CPU and on every GPU that is visible. `TRANSLATE_RS_TEST_DEVICES=cpu,cuda:0` chooses others;
//! one that does not open is a failure.

use forja::{DType, Device, Setup};
use std::path::PathBuf;
use inferllm_translate::llm::Hints;
use inferllm_translate::{Engine, Error, Glossary, Options, Protector, Translator};

fn devices() -> Vec<Device> {
    let ids: Vec<String> = match std::env::var("TRANSLATE_RS_TEST_DEVICES") {
        Ok(ids) => ids.split(',').map(str::to_string).collect(),
        // llvmpipe is a CPU that passes for a GPU.
        Err(_) => Device::list().into_iter().filter(|d| !d.name.contains("llvmpipe")).map(|d| d.id).collect(),
    };
    assert!(!ids.is_empty());
    ids.iter().map(|id| Device::open(id).unwrap_or_else(|e| panic!("{id}: {e}"))).collect()
}

fn open(name: &str, setup: &Setup) -> Translator {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data").join(name);
    Translator::open(&dir, "es", "en", setup).unwrap()
}

type Case = (String, Vec<u32>, Vec<(Vec<u32>, f32)>, String);

fn cases(name: &str) -> Vec<Case> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data").join(name).join("cases.jsonl");
    let parse = |line: &str| {
        let v: serde_json::Value = serde_json::from_str(line).unwrap();
        let get = |k: &str| v[k].clone();
        (
            serde_json::from_value(get("source")).unwrap(),
            serde_json::from_value(get("input")).unwrap(),
            serde_json::from_value(get("beams")).unwrap(),
            serde_json::from_value(get("text")).unwrap(),
        )
    };
    std::fs::read_to_string(path).unwrap().lines().map(parse).collect()
}

/// Every hypothesis, with its score, alone and in batches.
#[test]
fn same_beams_as_transformers() {
    for device in devices() {
        for name in ["tiny-a", "tiny-b", "tiny-t5"] {
            let mut t = open(name, &Setup::new(&device));
            let cases = cases(name);
            let sources: Vec<Vec<u32>> = cases.iter().map(|c| t.encode(&c.0).unwrap()).collect();
            for (source, c) in sources.iter().zip(&cases) {
                assert_eq!(*source, c.1, "{:?}", c.0);
            }
            for batch in [1, 7, 60] {
                t.batch = batch;
                let all = t.hypotheses(&sources).unwrap();
                for (got, c) in all.iter().zip(&cases) {
                    let context = || format!("{name} on {}, batch {batch}: {:?}", device.name(), c.0);
                    assert_eq!(got.len(), c.2.len(), "{}", context());
                    for (h, (tokens, score)) in got.iter().zip(&c.2) {
                        assert_eq!(h.tokens, *tokens, "{}", context());
                        assert!((h.score - score).abs() < 2e-5, "{}: {} {score}", context(), h.score);
                    }
                    assert_eq!(t.decode(&got[0].tokens), c.3);
                }
            }
        }
    }
}

/// A model that writes nonsense loses every mark, and even so the text keeps what it must.
#[test]
fn documents_keep_their_parts() {
    let mut setup = Setup::default();
    setup.recipe = setup.recipe.quantize(DType::Q8_0).unwrap();
    let t = open("tiny-a", &setup);
    let text = "# Título\r\n\r\n  - Ver https://example.com/a?b=1.234,5 y escriba a ana@example.org, gracias.\n\
                \t1. Hola {nombre}. Otra frase.\n\n\n<p>Un <b>texto</b></p>\n```\nlet x = 1;\n```\n1.234,56 | --- \n   \n";
    let out = t.translate(text, &Options::default()).unwrap().text;
    let shape = |s: &str| -> Vec<(usize, bool)> {
        s.split_inclusive('\n').map(|l| (l.len() - l.trim_start().len(), l.ends_with("\r\n"))).collect()
    };
    assert_eq!(shape(&out), shape(text));
    for kept in [
        "# ",
        "\r\n\r\n  - ",
        "https://example.com/a?b=1.234,5",
        "ana@example.org",
        "\n\t1. ",
        "{nombre}",
        "\n\n\n<p>",
        "<b>",
        "</b></p>\n```\nlet x = 1;\n```\n1.234,56 | --- \n   \n",
    ] {
        assert_eq!(out.matches(kept).count(), text.matches(kept).count(), "{kept:?} in {out:?}");
    }
    let options =
        Options { protector: Protector::new(["Marca Azul".to_string()]), join_lines: true, ..Options::default() };
    let out = t.translate("La\nMarca Azul\nes así", &options).unwrap().text;
    assert!(out.contains("Marca Azul") && !out.contains('\n'), "{out:?}");
}

#[test]
fn odd_texts() {
    let t = open("tiny-b", &Setup::default());
    let same = |s: &str| assert_eq!(t.translate(s, &Options::default()).unwrap().text, s);
    ["", "\n", " \r\n\r\n", "...", "¿?", "1998", "😀", "https://example.com", "```\nsin cerrar"]
        .iter()
        .for_each(|s| same(s));
    // Longer than the model takes, with and without spaces, and with special tokens as text.
    for s in ["palabra ".repeat(400), "ñ".repeat(900), format!("<a href='{}'>x</a> y", "z ".repeat(900))] {
        t.translate(&s, &Options::default()).unwrap();
    }
    let ids = t.encode("a </s> <pad> <unk>").unwrap();
    let (end, text) = ids.split_last().unwrap();
    assert!(!text.contains(end));
    assert!(matches!(t.sentences(&[&"ñ ".repeat(900)]), Err(Error::TooLong { .. })));
    assert_eq!(t.sentences(&[]).unwrap(), Vec::<String>::new());
}

/// Wrong files are errors, not panics.
#[test]
fn damaged_models() {
    let good = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/tiny-a");
    let dir = std::env::temp_dir().join(format!("translate-rs-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let files = ["config.json", "generation_config.json", "vocab.json", "source.spm", "model.safetensors"];
    let mut failures = 0;
    for (i, broken) in files.iter().enumerate() {
        for change in 0..3 {
            for f in files {
                std::fs::copy(good.join(f), dir.join(f)).unwrap();
            }
            let path = dir.join(broken);
            let bytes = std::fs::read(&path).unwrap();
            match change {
                0 => std::fs::write(&path, &bytes[..bytes.len() / 2]).unwrap(),
                1 => std::fs::write(&path, b"{}").unwrap(),
                _ => std::fs::remove_file(&path).unwrap(),
            }
            let opened = Translator::open(&dir, "", "", &Setup::default());
            // Without generation settings those of config.json are used, if they are there.
            assert!(opened.is_err() || i == 1, "{broken} {change}");
            failures += opened.is_err() as usize;
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(failures >= 12);
}

fn glossary() -> Glossary {
    Glossary::new([("red", "grid"), ("Marca Azul", "Blue Brand")].map(|(a, b)| (a.to_string(), b.to_string())))
}

/// A tiny language model of the tests of inferllm-rs, with a chat template and room for long prompts.
fn language_model(name: &str) -> Translator {
    let from = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/data").join(name);
    // Tests run at the same time in one process, and several open the same model.
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let next = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("translate-rs-{name}-{}-{next}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for f in ["model.safetensors", "tokenizer.json", "tokenizer_config.json"] {
        std::fs::copy(from.join(f), dir.join(f)).unwrap();
    }
    let config = std::fs::read_to_string(from.join("config.json")).unwrap();
    let longer = config.replace("\"max_position_embeddings\": 512", "\"max_position_embeddings\": 8192");
    assert_ne!(config, longer);
    std::fs::write(dir.join("config.json"), longer).unwrap();
    let template = "{% for m in messages %}{{ m.content }}{% endfor %}{% if add_generation_prompt %}:{% endif %}";
    std::fs::write(dir.join("chat_template.jinja"), template).unwrap();
    let mut t = Translator::open(&dir, "es", "en", &Setup::default()).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    t.search.max_length = 48;
    t
}

/// Whatever the model writes, the terms of the glossary and what is kept come out.
#[test]
fn glossary_holds_with_any_model() {
    let text = "# Red\n\nLa red de Marca Azul está en https://example.com/red hoy.\n- Otra red, {red}.\n";
    for name in ["tiny-a", "tiny-b", "small-hunyuan", "small-qwen35"] {
        let language = name.starts_with("small");
        let t = if language { language_model(name) } else { open(name, &Setup::default()) };
        for context in [0, 2] {
            let options = Options { glossary: glossary(), context, ..Options::default() };
            let out = t.translate(text, &options);
            if context > 0 && !language {
                assert!(matches!(out, Err(Error::Unsupported(_))));
                continue;
            }
            let out = out.unwrap().text;
            assert_eq!(out.lines().count(), 4, "{name}: {out:?}");
            assert!(out.starts_with("# Grid\n\n") && out.contains("\n- "), "{name}: {out:?}");
            for part in ["grid", "Blue Brand", "https://example.com/red", "{red}"] {
                assert!(out.contains(part), "{name}: {part} in {out:?}");
            }
        }
    }
}

#[test]
fn requests_say_terms_and_context() {
    for name in ["small-hunyuan", "small-qwen35"] {
        let t = language_model(name);
        let Engine::Llm(llm) = &t.engine else { panic!("{name} is a language model") };
        let hints = Hints { terms: vec![("red".into(), "grid".into())], context: "Lo de antes.".into() };
        let (plain, full) = (llm.request("Hola", &Hints::default()), llm.request("Hola", &hints));
        assert!(plain.ends_with("\n\nHola") && !plain.contains("red"));
        assert!(["red", "grid", "Lo de antes.", "Hola"].iter().all(|p| full.contains(p)), "{full}");
        // The template puts a colon after the question.
        assert_eq!(t.decode(&t.encode("Hola").unwrap()), format!("{plain}:"));
    }
}

#[test]
fn spaces_do_not_change_the_tokens_of_t5() {
    let t = open("tiny-t5", &Setup::default());
    assert_eq!(t.encode("  uno  dos   tres ").unwrap(), t.encode("uno dos tres").unwrap());
}

#[test]
fn unknown_languages_are_errors() {
    let data = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/tiny-t5");
    let opened = Translator::open(&data, "es", "ca", &Setup::default());
    assert!(matches!(opened, Err(Error::Language { .. })));
}
