//! Models of Hugging Face, importance matrices and calibration, on a small random model written
//! by `small`. What they do on a real one is in docs/RESULTADOS.md.

mod small;

use forja::calibrate::{Gptq, Groups, Order};
use forja::io::{self, Imatrix};
use forja::{DType, Device, Tensor};
use inferllm_rs::model::observe;
use inferllm_rs::quantize::{Method, quantize};
use inferllm_rs::source::hugging_face_name;
use inferllm_rs::{Model, Source, text};
use serde_json::json;
use small::{Dir, setup, write};
use std::collections::BTreeMap;

/// Text with some repetition.
fn sample() -> String {
    let words = [
        "hello",
        "there",
        "42",
        "the",
        "end,",
        "help",
        "\n",
        "quantized",
    ];
    let mut state = 7u32;
    let mut word = |_| {
        state = state.wrapping_mul(1103515245).wrapping_add(12345);
        words[(state >> 16) as usize % words.len()]
    };
    (0..1500).map(&mut word).collect::<Vec<_>>().join(" ")
}

/// Mean square of the differences between the logits of two models.
fn distance(a: &Model, b: &Model, chunks: &[Vec<u32>]) -> f32 {
    let one = |c: &Vec<u32>| {
        let d = &a.logits(c, 0, c.len()) - &b.logits(c, 0, c.len());
        d.square().mean().item()
    };
    chunks.iter().map(one).sum::<f32>() / chunks.len() as f32
}

#[test]
fn a_directory_is_read_as_a_gguf_file() {
    let dir = Dir::new("read");
    write(&dir, 2);
    let source = Source::open(&dir.0, &setup()).unwrap();
    let tokenizer = source.tokenizer().unwrap();
    assert_eq!(
        tokenizer.encode("hello<|im_end|>", true),
        [257, b'l' as u32, b'o' as u32, 258]
    );
    assert_eq!(tokenizer.eos, Some(258));
    assert!(tokenizer.is_end(258));
    let model = source.load().unwrap();
    let c = &model.config;
    assert_eq!(
        (c.arch.as_str(), c.layers, c.heads, c.kv_heads, c.head_dim),
        ("qwen2", 2, 4, 2, 16)
    );

    // A whole text at once gives what token after token does.
    let chunk = &text::chunks(&tokenizer, &sample(), 32, 1).unwrap()[0];
    let all = model.logits(chunk, 0, 32);
    let mut session = model.session(None);
    for (i, &t) in chunk.iter().enumerate() {
        let one = model.forward(&[t], &mut session).to_vec();
        for (a, b) in one.iter().zip(all.narrow(0, i, 1).to_vec()) {
            assert!((a - b).abs() < 1e-3, "token {i}: {a} and {b}");
        }
    }

    // The perplexity is that of the definition.
    let chunks = text::chunks(&tokenizer, &sample(), 32, 3).unwrap();
    assert_eq!(chunks.len(), 3);
    let p = text::perplexity(&model, &chunks, None, |_, _| {});
    let mut sum = 0.0f64;
    for c in &chunks {
        let logits = model.logits(c, 0, 32).to_vec();
        for i in 16..31 {
            let row = &logits[i * 259..][..259];
            let total: f64 = row.iter().map(|&v| (v as f64).exp()).sum();
            sum += total.ln() - row[c[i + 1] as usize] as f64;
        }
    }
    assert_eq!(p.tokens, 45);
    assert!((p.value / (sum / 45.0).exp() - 1.0).abs() < 1e-4, "{p:?}");
    let cached = |cache| text::perplexity(&model, &chunks, Some(cache), |_, _| {}).value;
    assert!((cached(DType::F32) / p.value - 1.0).abs() < 1e-4);
    assert!((cached(DType::F16) / p.value - 1.0).abs() < 1e-2);
    assert!(text::chunks(&tokenizer, "hello", 32, 1).is_err());

    // What it cannot run is an error, not a wrong result.
    let config = dir.0.join("config.json");
    let good = std::fs::read_to_string(&config).unwrap();
    for (from, to) in [
        ("qwen2", "mamba"),
        (
            "\"rope_theta\"",
            "\"rope_scaling\":{\"type\":\"yarn\"},\"rope_theta\"",
        ),
    ] {
        assert!(good.contains(from));
        std::fs::write(&config, good.replace(from, to)).unwrap();
        assert!(Source::open(&dir.0, &setup()).is_err(), "{to}");
    }
}

#[test]
fn importance_matrices_have_the_names_of_the_weights() {
    let dir = Dir::new("imatrix");
    write(&dir, 2);
    let mut setup = setup();
    let source = Source::open(&dir.0, &setup).unwrap();
    let (model, tokenizer) = (source.load().unwrap(), source.tokenizer().unwrap());
    let chunks = text::chunks(&tokenizer, &sample(), 64, 8).unwrap();
    let matrix = text::importance(&model, &chunks, false, |_| {}).unwrap();
    assert_eq!(
        (matrix.entries.len(), matrix.chunks(), matrix.chunk_size),
        (14, 8, 64)
    );
    let with_output = text::importance(&model, &chunks, true, |_| {}).unwrap();
    assert_eq!(with_output.entries.len(), 15);
    // The first layer sees the embedding, normalized.
    let mut first = Imatrix::new(64);
    let see = |name: &str, x: &Tensor| {
        if name == "blk.0.attn_k.weight" {
            first.add(name, x).unwrap();
        }
    };
    observe(see, || {
        chunks.iter().for_each(|c| drop(model.logits(c, 0, 64)))
    });
    let name = "blk.0.attn_k.weight";
    assert_eq!(first.entries[name], matrix.entries[name]);
    // Outside of `observe` nobody looks.
    model.logits(&chunks[0], 0, 64);
    assert_eq!(first.entries[name].counts, [512.0]);

    let file = dir.0.join("m.imatrix.gguf");
    matrix.save(&file).unwrap();
    setup.recipe = io::Recipe::parse("blk=q8_0").unwrap();
    setup.imatrix = Some(Imatrix::open(&file).unwrap().into());
    let open = Source::open(&dir.0, &setup).unwrap();
    assert_eq!(open.weights.tensor(name).unwrap().dtype(), DType::Q8_0);
    open.load().unwrap().logits(&chunks[0], 0, 64);
}

#[test]
fn calibrated_models_are_written_and_read_back() {
    for kv_heads in [2, 4] {
        let dir = Dir::new(&format!("calibrate-{kv_heads}"));
        write(&dir, kv_heads);
        let setup = setup();
        let source = Source::open(&dir.0, &setup).unwrap();
        let (exact, tokenizer) = (source.load().unwrap(), source.tokenizer().unwrap());
        let chunks = text::chunks(&tokenizer, &sample(), 64, 24).unwrap();
        let (fit, test) = chunks.split_at(16);
        let groups = Groups {
            bits: 4,
            size: 32,
            symmetric: false,
        };
        let gptq = |order| {
            Method::Gptq(Gptq {
                order,
                ..Gptq::new(groups)
            })
        };

        // Every weight to its nearest value.
        let mut plain = BTreeMap::new();
        for name in source
            .weights
            .names()
            .filter(|n| n.starts_with("blk.") && n.ends_with(".weight"))
        {
            let w = source.weights.tensor(name).unwrap();
            let w = if w.rank() == 2 {
                groups.rounded(&w).unwrap()
            } else {
                w
            };
            plain.insert(
                hugging_face_name("qwen2", name).unwrap(),
                w.to_device(&Device::cpu()),
            );
        }
        let out = Dir::new(&format!("nearest-{kv_heads}"));
        source.save_as(&out.0, plain, json!(null)).unwrap();
        let nearest = Source::open(&out.0, &setup).unwrap().load().unwrap();
        let baseline = distance(&nearest, &exact, test);
        assert!(baseline > 0.0);

        for (i, method) in [
            gptq(Order::Groups),
            gptq(Order::Energy),
            Method::Awq(groups),
        ]
        .into_iter()
        .enumerate()
        {
            let mut model = source.load().unwrap();
            let mut layers = 0;
            let changed = quantize(&mut model, fit, method, |_| layers += 1).unwrap();
            assert_eq!(layers, 2);
            let loss = distance(&model, &exact, test);
            assert!(
                loss < 0.8 * baseline,
                "{method:?}, {kv_heads}: {loss}, nearest {baseline}"
            );
            let out = Dir::new(&format!("out-{kv_heads}-{i}"));
            source.save_as(&out.0, changed, method.config()).unwrap();
            let again = Source::open(&out.0, &setup).unwrap();
            assert!(!again.weights.names().any(|n| n.ends_with("qweight")));
            // A quantized layer has its weight once, and the rest of the model is as it was.
            let file = io::Weights::open(&out.0).unwrap();
            assert_eq!(file.names().count(), source.weights.names().count());
            let off = distance(&again.load().unwrap(), &model, test);
            assert!(off < 1e-6 * baseline, "{method:?}: {off} after writing it");
            assert!(
                source
                    .save_as(&dir.0, BTreeMap::new(), json!(null))
                    .is_err()
            );
        }
    }
}

/// A program that ends with the test.
struct Running(std::process::Child);

impl Drop for Running {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// `-hf` downloads a model once, and goes on without connection. A script in place of `curl` is the site.
#[cfg(unix)]
#[test]
fn a_model_by_the_name_of_its_repository() {
    use std::os::unix::fs::PermissionsExt;
    let (made, site, cache) = (Dir::new("hub-made"), Dir::new("hub-site"), Dir::new("hub-cache"));
    write(&made, 2);
    std::fs::create_dir(site.0.join("Q8")).unwrap();
    let file = site.0.join("Q8/small-Q8_0.gguf");
    Source::open(&made.0, &setup()).unwrap().save(&file).unwrap();
    let size = std::fs::metadata(&file).unwrap().len();
    std::fs::write(site.0.join("bad-F16.gguf"), "<html>").unwrap();
    let list = json!([
        {"path": "README.md", "size": 5}, {"path": "Q8/small-Q8_0.gguf", "size": size}, {"path": "bad-F16.gguf", "size": size},
    ]);
    std::fs::write(site.0.join("list"), list.to_string()).unwrap();
    // Writes what it is asked for, and goes on with what there is as `--continue-at -`.
    let script = r#"#!/bin/sh
for a; do case $a in https://*) last=$a ;; esac; [ "$before" = --output ] && out=$a; before=$a; done
echo "$last" >> "$SITE/asked"
case " $* " in *" --config - "*) sent=$(cat) ;; esac
case $last in */tree/*) [ -e "$SITE/listed" ] && sent='header = "Authorization: Bearer hf_good"' ;; esac
[ -e "$SITE/closed" ] && [ "$sent" != 'header = "Authorization: Bearer hf_good"' ] &&
    { echo "curl: (22) The requested URL returned error: 401" >&2; exit 22; }
[ -e "$SITE/down" ] && { echo "curl: (6) Could not resolve host" >&2; exit 6; }
case $last in
https://huggingface.co/api/models/own/small-GGUF/tree/main*) cat "$SITE/list" ;;
https://huggingface.co/own/small-GGUF/resolve/main/*)
    file=$SITE/${last#*resolve/main/}
    if [ "$out" ]; then
        there=0; [ -e "$out" ] && there=$(wc -c < "$out")
        tail -c +$((there + 1)) "$file" >> "$out"
    else head -c 65536 "$file"; fi ;;
*) echo "curl: (22) The requested URL returned error: 404" >&2; exit 22 ;;
esac
"#;
    std::fs::write(site.0.join("curl"), script).unwrap();
    std::fs::set_permissions(site.0.join("curl"), std::fs::Permissions::from_mode(0o755)).unwrap();
    let token = std::cell::Cell::new(None);
    let run = |model: &[&str]| {
        let mut command = std::process::Command::new(env!("CARGO_BIN_EXE_inferllm-rs"));
        command.args(["tokenize", "-p", "hello"]).args(model).env("INFERLLM_CACHE", &cache.0).env("SITE", &site.0);
        command.env_remove("HF_TOKEN").envs(token.get().map(|token| ("HF_TOKEN", token)));
        let path = format!("{}:{}", site.0.display(), std::env::var("PATH").unwrap());
        let out = command.env("PATH", path).output().unwrap();
        let asked = std::fs::read_to_string(site.0.join("asked")).unwrap_or_default().lines().count();
        let _ = std::fs::remove_file(site.0.join("asked"));
        let text = |bytes: &[u8]| String::from_utf8_lossy(bytes).into_owned();
        (out.status.success(), text(&out.stdout), text(&out.stderr), asked)
    };
    let want = run(&["-m", file.to_str().unwrap()]);
    assert!(want.0 && want.3 == 0, "{}", want.2);
    assert!(!run(&["-hf", "own/small-GGUF", "--offline"]).0);
    // One that asks for permission.
    std::fs::write(site.0.join("closed"), "").unwrap();
    assert!(run(&["-hf", "own/small-GGUF"]).2.contains("HF_TOKEN"));
    for (wrong, why) in [("hf_bad", "the token is not valid"), ("a\"\nurl=x", "characters that no token has")] {
        token.set(Some(wrong));
        let said = run(&["-hf", "own/small-GGUF"]).2;
        assert!(said.contains(why) && !said.contains(wrong), "{said}");
    }
    let given = run(&["-hf", "own/small-GGUF", "-hft", "hf_good"]);
    assert_eq!((given.0, &given.1, given.3), (true, &want.1, 3), "{}", given.2);
    std::fs::remove_dir_all(&cache.0).unwrap();
    token.set(Some("hf_good"));
    // Some of it came before.
    let folder = cache.0.join("own--small-GGUF/Q8");
    std::fs::create_dir_all(&folder).unwrap();
    let part = folder.join("own--small-GGUF--Q8--small-Q8_0.gguf.part");
    std::fs::write(&part, &std::fs::read(&file).unwrap()[..1000]).unwrap();
    // The list, the start and the file.
    let first = run(&["-hf", "own/small-GGUF"]);
    assert_eq!((first.0, &first.1, first.3), (true, &want.1, 3), "{}", first.2);
    assert!(!part.exists());
    assert_eq!(std::fs::read(folder.join("small-Q8_0.gguf")).unwrap(), std::fs::read(&file).unwrap());
    std::fs::remove_file(site.0.join("closed")).unwrap();
    token.set(None);
    let again = run(&["-hf", "https://huggingface.co/own/small-GGUF:q8_0"]);
    assert_eq!((again.0, &again.1, again.3), (true, &want.1, 1), "{}", again.2);
    for (model, why) in [
        (vec!["-hf", "own/small-GGUF:Q4_K_M"], "Its files: Q8/small-Q8_0.gguf, bad-F16.gguf"),
        (vec!["-hf", "own/small-GGUF", "-hff", "bad-F16.gguf"], "is not the file of the repository"),
        (vec!["-hf", "own/other"], "404"),
        (vec!["-hf", "small"], "is not a repository"),
        (vec!["-hf", "own/small-GGUF", "-m", "x"], "cannot go together"),
        (vec!["-m", "x", "--offline"], "are for the model of -hf"),
        (vec!["-m", "x", "-hft", "y"], "or for --models-dir"),
    ] {
        let (ok, _, said, _) = run(&model);
        assert!(!ok && said.contains(why), "{model:?}: {said}");
    }
    // Any command, without connection to ask.
    let bin = |line: &[&str]| {
        let mut command = std::process::Command::new(env!("CARGO_BIN_EXE_inferllm-rs"));
        let out = command.args(line).arg("--offline").env("INFERLLM_CACHE", &cache.0).env_remove("HF_TOKEN").output().unwrap();
        let text = |bytes: &[u8]| String::from_utf8_lossy(bytes).into_owned();
        (out.status.success(), text(&out.stdout), text(&out.stderr))
    };
    // The draft model, that here is the same one.
    let line = ["generate", "--device", "cpu", "-p", "hello", "-n", "8", "--temp", "0", "-hf", "own/small-GGUF"];
    let alone = bin(&line);
    assert!(alone.0, "{}", alone.2);
    let path = file.to_str().unwrap();
    for more in [vec!["-hfd", "own/small-GGUF:q8_0"], vec!["-hfd", "own/small-GGUF", "-md", "Q8/small-Q8_0.gguf"]] {
        let both = bin(&[&line[..], &more].concat());
        assert_eq!((both.0, &both.1), (true, &alone.1), "{}", both.2);
        assert!(both.2.contains("speculative") && !alone.2.contains("speculative"), "{}", both.2);
    }
    // -hft and --offline can be only for it.
    let mixed = bin(&["generate", "--device", "cpu", "-p", "hello", "-n", "8", "--temp", "0", "-m", path, "-hfd", "own/small-GGUF"]);
    assert_eq!((mixed.0, &mixed.1), (true, &alone.1), "{}", mixed.2);
    for (line, why) in [
        (vec!["generate", "-hfd", "own/small-GGUF"], "-hfd is for the model of"),
        (vec!["generate", "-m", path, "-hfd", "own/small-GGUF", "-hff", "x"], "are for the model of -hf"),
        (vec!["generate", "-m", path, "-hfd", "own/small-GGUF", "-md", "x.gguf"], "x.gguf is not in"),
    ] {
        let (ok, _, said) = bin(&line);
        assert!(!ok && said.contains(why), "{line:?}: {said}");
    }
    // The manager of models of the server, with the token and without it.
    std::fs::write(site.0.join("closed"), "").unwrap();
    for token in [None, Some("hf_good")] {
        let models = Dir::new("hub-models");
        let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        let mut command = std::process::Command::new(env!("CARGO_BIN_EXE_inferllm-rs"));
        command.args(["serve", "--device", "cpu", "--port", &port.to_string(), "--models-dir"]).arg(&models.0);
        command.env("SITE", &site.0).env("PATH", format!("{}:{}", site.0.display(), std::env::var("PATH").unwrap()));
        command.env_remove("HF_TOKEN").envs(token.map(|token| ("HF_TOKEN", token)));
        let _server = Running(command.stderr(std::process::Stdio::null()).spawn().unwrap());
        let ask = |line: &str, body: &str| {
            use std::io::{Read, Write};
            let end = std::time::Instant::now() + std::time::Duration::from_secs(60);
            let mut to = loop {
                match std::net::TcpStream::connect(("127.0.0.1", port)) {
                    Ok(to) => break to,
                    Err(e) => assert!(std::time::Instant::now() < end, "{e}"),
                }
                std::thread::sleep(std::time::Duration::from_millis(20));
            };
            let head = format!("Host: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close", body.len());
            write!(to, "{line} HTTP/1.1\r\n{head}\r\n\r\n{body}").unwrap();
            let mut said = String::new();
            to.read_to_string(&mut said).unwrap();
            said
        };
        let wanted = r#"{"repo": "own/small-GGUF", "file": "Q8/small-Q8_0.gguf"}"#;
        let files = ask("POST /models/files", wanted);
        let said = ask("POST /models/download", wanted);
        if token.is_none() {
            assert!(files.contains("see HF_TOKEN") && said.contains("see HF_TOKEN"), "{files}\n{said}");
            // The site lists the files of those that ask for permission, and does not give them.
            std::fs::write(site.0.join("listed"), "").unwrap();
            ask("POST /models/download", wanted);
        } else {
            assert!(files.contains("\"token_bytes\":") && !files.contains("\"token_bytes\":null"), "{files}");
        }
        let end = std::time::Instant::now() + std::time::Duration::from_secs(60);
        let there = loop {
            let all = ask("GET /models", "");
            assert!(!all.contains("hf_good"));
            if all.contains("see HF_TOKEN") || models.0.join("small-Q8_0.gguf").exists() {
                break models.0.join("small-Q8_0.gguf").exists();
            }
            assert!(std::time::Instant::now() < end, "{all}");
            std::thread::sleep(std::time::Duration::from_millis(20));
        };
        assert_eq!(there, token.is_some());
    }
    std::fs::remove_file(site.0.join("closed")).unwrap();
    std::fs::write(site.0.join("down"), "").unwrap();
    let down = run(&["-hf", "own/small-GGUF"]);
    assert_eq!((down.0, &down.1), (true, &want.1), "{}", down.2);
    assert!(down.2.contains("Could not resolve host"), "{}", down.2);
    let offline = run(&["-hf", "own/small-GGUF", "-hff", "Q8/small-Q8_0.gguf", "--offline"]);
    assert_eq!((offline.0, &offline.1, offline.3), (true, &want.1, 0), "{}", offline.2);
}
