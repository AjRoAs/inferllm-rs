//! Tiny models with random weights against transformers: scripts/gen_small_models.py writes them, and
//! scripts/gen_small_lora.py their adapters. Real models are in docs/RESULTADOS.md.

use forja::io::{Adapter, Recipe, gguf};
use forja::{Device, Setup, Tensor};
use forja::nn::KvPool;
use inferllm_rs::batch::{Batch, Event, Request};
use inferllm_rs::diffusion::{Canvas, Options, Order, diffuse};
use inferllm_rs::model::{Next, Part};
use inferllm_rs::{Lora, Passage, Pooling, Sampler, Source, gguf_names};
use std::path::PathBuf;

/// One of each architecture at least, and Dory 2.0 apart.
const MODELS: [&str; 70] = [
    "small-llama",
    "small-mixtral",
    "small-mistral3",
    "small-mistral4",
    "small-qwen2",
    "small-qwen3",
    "small-qwen2moe",
    "small-qwen3moe",
    "small-qwen35",
    "small-qwen35-heads",
    "small-qwen3next",
    "small-qwen35moe",
    "small-qwen4",
    "small-qwen4moe",
    "small-gemma",
    "small-gemma2",
    "small-gemma3",
    "small-gemma4",
    "small-gemma4-dense",
    "small-gemma4-moe",
    "small-hunyuan",
    "small-hunyuan-moe",
    "small-minimax-m2",
    "small-hy_v3",
    "small-mamba",
    "small-mamba2",
    "small-granite",
    "small-granitehybrid",
    "small-granitehybrid-experts",
    "small-falcon-h1",
    "small-falcon-h1-tied",
    "small-jamba",
    "small-lfm2",
    "small-lfm2moe",
    "small-lfm3",
    "small-smollm3",
    "small-ernie4_5",
    "small-seed_oss",
    "small-arcee",
    "small-phi3",
    "small-glm4",
    "small-exaone4",
    "small-olmo",
    "small-olmo2",
    "small-olmo3",
    "small-command-r",
    "small-cohere2",
    "small-phi2",
    "small-stablelm",
    "small-stablelm-parallel",
    "small-gptneox",
    "small-gptneox-serial",
    "small-starcoder2",
    "small-nemotron",
    "small-deepseek2",
    "small-deepseek3",
    "small-glm4moe",
    "small-dots1",
    "small-olmoe",
    "small-granitemoe",
    "small-granitemoe-shared",
    "small-granite_swa",
    "small-granitemoe_swa",
    "small-ernie4_5-moe",
    "small-cohere2moe",
    "small-cohere2moe-sigmoid",
    "small-gpt-oss",
    "small-mellum",
    "small-exaone-moe",
    "small-flint",
];

/// Those that give the vector of a text or the score of a pair.
const ENCODERS: [&str; 16] = [
    "small-neo-bert",
    "small-nomic-bert-moe",
    "small-bert-classes",
    "small-jina-bert-v2",
    "small-jina-reranker",
    "small-jina-bert-v3",
    "small-t5encoder",
    "small-t5",
    "small-flan-t5",
    "small-bert",
    "small-xlm-roberta",
    "small-nomic-bert",
    "small-modern-bert",
    "small-eurobert",
    "small-gemma-embedding",
    "small-qwen3-score",
];

/// Those that write by diffusion.
const DIFFUSION: [&str; 4] = ["small-dream", "small-llada", "small-llada-moe", "small-rnd1"];

/// Those with experts.
const EXPERTS: [&str; 27] = [
    "small-qwen2moe",
    "small-qwen3moe",
    "small-hunyuan-moe",
    "small-minimax-m2",
    "small-hy_v3",
    "small-mixtral",
    "small-deepseek2",
    "small-deepseek3",
    "small-mistral4",
    "small-glm4moe",
    "small-dots1",
    "small-olmoe",
    "small-granitemoe",
    "small-granitemoe-shared",
    "small-granitemoe_swa",
    "small-ernie4_5-moe",
    "small-cohere2moe",
    "small-cohere2moe-sigmoid",
    "small-gpt-oss",
    "small-gemma4-moe",
    "small-qwen35moe",
    "small-qwen4moe",
    "small-qwen3next",
    "small-lfm2moe",
    "small-mellum",
    "small-exaone-moe",
    "small-flint",
];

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
    let text = std::fs::read_to_string(dir(name.trim_end_matches("/model.gguf")).join("logits.json")).unwrap();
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
    } else if what.contains("qwen3next, merged") {
        // With its adapter, transformers in f32 is at up to 2.8e-4 of its logits in f64 when its weights change in their last bit.
        5e-4
    } else if what.contains("mixtral") {
        2e-4
    } else {
        1e-4
    };
    assert!(worst < most, "{what}: {worst}");
}

#[test]
fn every_architecture_has_a_small_model() {
    let of = |path: PathBuf| {
        let source = Source::open(path, &Setup::default()).unwrap();
        source.metadata["general.architecture"].as_str().unwrap().to_string()
    };
    let mut have: Vec<String> = MODELS.iter().map(|name| of(dir(name))).collect();
    have.extend(ENCODERS.iter().chain(&DIFFUSION).map(|name| of(dir(name))));
    have.extend(["small-dory", "small-rwkv7"].map(|name| of(dir(name).join("model.gguf"))));
    for arch in inferllm_rs::architectures() {
        assert!(have.iter().any(|a| a == arch), "{arch} has no small model: see scripts/gen_small_models.py");
    }
}

/// The logits of a text with blanks, and what the code of LLaDA and of Dream writes from it.
#[test]
fn diffusion_is_that_of_its_authors() {
    for name in DIFFUSION {
        let (ids, want) = case(name);
        let text = std::fs::read_to_string(dir(name).join("logits.json")).unwrap();
        let v: serde_json::Value = serde_json::from_str(&text).unwrap();
        let prompt: Vec<u32> = serde_json::from_value(v["prompt"].clone()).unwrap();
        let path = std::env::temp_dir().join(format!("inferllm-{name}-{}.gguf", std::process::id()));
        Source::open(dir(name), &Setup::default()).unwrap().save(&path).unwrap();
        for from in [dir(name), path.clone()] {
            let source = Source::open(&from, &setup()).unwrap();
            let tokenizer = source.tokenizer().unwrap();
            let model = source.load().unwrap();
            assert!(model.writes().is_ok() && model.continues().is_err(), "{name}");
            let states = model.vectors(&[ids.clone().into()], Pooling::None).unwrap();
            close(&model.output(&states[0]).to_vec(), &want.concat(), name);
            for text in v["texts"].as_array().unwrap() {
                let (max, want): (_, Vec<u32>) = (text["length"].as_u64().unwrap() as usize, serde_json::from_value(text["tokens"].clone()).unwrap());
                let options = Options {
                    steps: text["steps"].as_u64().map(|n| n as usize),
                    block: text["block"].as_u64().map(|n| n as usize),
                    eps: text["eps"].as_f64().map(|n| n as f32),
                    guidance: text["guidance"].as_f64().unwrap_or(0.0) as f32,
                    order: match text["order"].as_str() {
                        Some("entropy") => Order::Entropy,
                        Some("margin") => Order::Margin,
                        _ => Order::Confidence,
                    },
                    ..Options::default()
                };
                // The best of one candidate goes the other way, and has to be the same.
                for sampler in [Sampler::greedy(), Sampler::new(1e-6, 0, 1.0, 0.0, 1)] {
                    let same = sampler.temperature == 0.0;
                    if !same && options.steps != Some(max) {
                        continue;
                    }
                    let mut canvas = Canvas::new(&model, &sampler, &prompt, max, &options).unwrap();
                    let (mut out, mut steps) = (Vec::new(), 0);
                    while !canvas.is_over() {
                        out.extend(canvas.step(&model).unwrap());
                        steps += 1;
                    }
                    assert!(steps <= options.steps.unwrap(), "{name}");
                    if same {
                        assert_eq!(out, want, "{name}, {text}");
                    } else {
                        // All are as sure then, so they go in order.
                        assert!(out.len() == max && !out.contains(&299), "{name}");
                    }
                }
                let end = want.iter().position(|&t| tokenizer.is_end(t)).unwrap_or(max);
                let alone = diffuse(&model, &tokenizer, &Sampler::greedy(), &prompt, max, &options, |_| true).unwrap();
                assert_eq!(alone, want[..end], "{name}");
                // Three at once in two places, and one with less to write.
                let mut batch = Batch::new(&model, &tokenizer, 2, 512, None).diffusion(options).unwrap();
                let mut all = std::collections::HashMap::new();
                for _ in 0..3 {
                    let request = Request { prompt: prompt.clone(), max, sampler: Sampler::greedy(), ignore_end: true, grammar: None, strengths: None, mark: None };
                    all.insert(batch.submit(request).unwrap(), Vec::new());
                }
                assert_eq!((batch.waiting(), batch.working().len()), (1, 2));
                while !batch.is_idle() {
                    for (id, event) in batch.step() {
                        match event {
                            Event::Token(t) => all.get_mut(&id).unwrap().push(t),
                            Event::Start { cached: 0 } | Event::Length => {}
                            other => panic!("{other:?}"),
                        }
                    }
                }
                assert!(all.values().all(|out| *out == want), "{name}");
            }
            // What it cannot do is an error, and not another text.
            let greedy = Sampler::greedy;
            let mut penal = greedy();
            penal.repeat_penalty = 1.1;
            let options = Options::default();
            assert!(Canvas::new(&model, &penal, &prompt, 4, &options).is_err());
            assert!(Canvas::new(&model, &greedy(), &ids, 4, &options).is_err(), "blanks in the prompt");
            assert!(Canvas::new(&model, &greedy(), &prompt, 4, &Options { steps: Some(0), ..options.clone() }).is_err());
            assert!(inferllm_rs::batch::goes_back(&model).is_err());
            // Any order and any token, the same with the same seed.
            for order in [Order::Random, Order::Independent, Order::Entropy, Order::Margin] {
                let options = Options { order, steps: Some(5), order_temperature: 0.5, ..options.clone() };
                let run = || diffuse(&model, &tokenizer, &Sampler::new(0.9, 20, 0.9, 0.0, 3), &prompt, 20, &options, |_| true).unwrap();
                let out = run();
                assert!(out == run() && out.len() <= 20 && !out.contains(&299), "{name}");
            }
        }
        std::fs::remove_file(path).unwrap();
    }
}

/// A tensor that the model does not use would give other text without a word.
#[test]
fn tensors_that_nobody_reads_are_errors() {
    let temp = |what: &str| std::env::temp_dir().join(format!("inferllm-{what}-{}.gguf", std::process::id()));
    let (plain, path) = (temp("read"), temp("unread"));
    Source::open(dir("small-qwen3"), &Setup::default()).unwrap().save(&plain).unwrap();
    let source = Source::open(&plain, &Setup::default()).unwrap();
    let mut metadata = source.metadata.clone();
    let names: Vec<String> = source.weights.names().map(String::from).collect();
    let mut tensors: std::collections::BTreeMap<_, _> =
        names.into_iter().map(|n| (n.clone(), source.weights.tensor(&n).unwrap())).collect();
    drop(source);
    let mut load = |name: &str, layers: u32, guessing: u32| {
        metadata.insert("qwen3.block_count".into(), gguf::Value::U32(layers));
        metadata.insert("qwen3.nextn_predict_layers".into(), gguf::Value::U32(guessing));
        tensors.insert(name.into(), Tensor::zeros(&[48], &Device::cpu()));
        gguf::save(&path, &metadata, &tensors).unwrap();
        tensors.remove(name);
        Source::open(&path, &setup()).unwrap().load().map(|_| ()).map_err(|e| e.to_string())
    };
    let why = load("blk.1.ffn_norm.bias", 2, 0).unwrap_err();
    assert!(why.contains("blk.1.ffn_norm.bias"), "{why}");
    assert!(load("blk.2.attn_norm.weight", 2, 0).is_err());
    // Those of the layers that guess several tokens at once.
    load("blk.2.attn_norm.weight", 3, 1).unwrap();
    // The tensors are still in their file.
    drop(tensors);
    std::fs::remove_file(plain).unwrap();
    std::fs::remove_file(path).unwrap();
}

/// And those of scripts/gen_small_rwkv7.py, for the one that transformers does not have.
#[test]
fn logits_are_those_of_transformers() {
    for name in MODELS.into_iter().chain(["small-rwkv7/model.gguf"]) {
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

        // One by one: sparse attention and the convolutions go another way then, at every place of a group.
        let mut alone = model.session(None);
        for (i, id) in ids.iter().enumerate() {
            let got = model.forward(&[*id], &mut alone).to_vec();
            close(&got, &want[i], &format!("{name}, alone up to {}", i + 1));
        }

        // Back to an earlier position, or to the start if the model cannot go there.
        let mut fork = session.clone();
        let kept = fork.truncate(17);
        let states = ["small-qwen35", "small-qwen3next", "small-qwen4", "small-mamba", "small-rwkv7", "small-granitehybrid", "small-falcon-h1", "small-jamba", "small-lfm"];
        let linear = states.iter().any(|start| name.starts_with(start));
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

/// The states of a text, alone and with others, and its score, from the directory and from its copy in GGUF.
#[test]
fn whole_texts_are_those_of_transformers() {
    for name in ENCODERS {
        let text = std::fs::read_to_string(dir(name).join("states.json")).unwrap();
        let case: serde_json::Value = serde_json::from_str(&text).unwrap();
        let tokens: Vec<u32> = serde_json::from_value(case["ids"].clone()).unwrap();
        let want: Vec<Vec<f32>> = serde_json::from_value(case["states"].clone()).unwrap();
        let pair = Passage { tokens: tokens.clone(), second: case["second"].as_u64().unwrap() as usize };
        let other = Passage::from(tokens[3..20].to_vec());
        let path = std::env::temp_dir().join(format!("inferllm-{name}-{}.gguf", std::process::id()));
        Source::open(dir(name), &Setup::default()).unwrap().save(&path).unwrap();
        if name.contains("bert") && !name.contains("modern") && !name.contains("euro") || name == "small-jina-reranker" {
            // llama.cpp does not open it without this.
            let kinds = if ["small-xlm-roberta", "small-jina-bert-v3", "small-neo-bert", "small-nomic-bert-moe"].contains(&name) { 1 } else { 2 };
            let count = Source::open(&path, &setup()).unwrap().metadata.get("tokenizer.ggml.token_type_count").and_then(gguf::Value::as_u64);
            assert_eq!(count, Some(kinds), "{name}");
        }
        for from in [dir(name), path.clone()] {
            let mut model = Source::open(&from, &setup()).unwrap().load().unwrap();
            let ranks = case["score"].is_number();
            let answers = case["answer"].is_array();
            assert_eq!((model.ranks(), model.writes().is_ok(), model.answers().is_some()), (ranks, answers, answers), "{name}");
            assert!(model.continues().is_err(), "{name}");
            if let Some(want) = case["score"].as_f64() {
                for pairs in [&[pair.clone()][..], &[other.clone(), pair.clone()]] {
                    close(&model.scores(pairs).unwrap()[pairs.len() - 1..], &[want as f32], &format!("{name}, score"));
                }
            } else {
                assert!(model.scores(std::slice::from_ref(&pair)).is_err(), "{name}");
            }
            if case["classes"].is_array() {
                let want: Vec<f32> = serde_json::from_value(case["classes"].clone()).unwrap();
                close(&model.classes_of(&[other.clone(), pair.clone()]).unwrap()[1], &want, &format!("{name}, classes"));
                assert_eq!(model.classes(), ["bad", "so so", "good"]);
            } else {
                assert!(model.classes().is_empty() && model.classes_of(std::slice::from_ref(&pair)).is_err(), "{name}");
            }
            if ranks || case["classes"].is_array() {
                assert!(model.vectors(std::slice::from_ref(&pair), Pooling::Mean).is_err(), "{name}");
            }
            // The file does not say how to make vectors, as it has a classifier.
            model.config.pooling = Some(Pooling::Mean);
            let alone = model.vectors(std::slice::from_ref(&pair), Pooling::None).unwrap();
            close(&alone[0].to_vec(), &want.concat(), &format!("{name}, states"));
            let mean: Vec<f32> = (0..want[0].len()).map(|i| want.iter().map(|row| row[i]).sum::<f32>() / want.len() as f32).collect();
            for (pooling, want) in [(Pooling::First, &want[0]), (Pooling::Last, &want[31]), (Pooling::Mean, &mean)] {
                let all = model.vectors(&[other.clone(), pair.clone(), other.clone()], pooling).unwrap();
                close(&all[1].to_vec(), want, &format!("{name}, {pooling:?}"));
                assert_eq!(all[0].shape(), [1, model.vector_size()]);
                close(&all[0].to_vec(), &all[2].to_vec(), &format!("{name}, {pooling:?} of the others"));
            }
            assert!(model.vectors(&[Passage::default()], Pooling::Mean).is_err());
            if !case["long"].is_null() {
                let long: Vec<f32> = serde_json::from_value(case["long"].clone()).unwrap();
                let text: Vec<u32> = (0..600).map(|i| (7 * i * i + 3 * i + 5) % 256).collect();
                model.config.context = 2048;
                let got = model.vectors(&[text.into()], Pooling::Mean).unwrap();
                close(&got[0].to_vec(), &long, &format!("{name}, a long text"));
            }
            assert!(model.vectors(&[vec![5; model.config.context + 1].into()], Pooling::Mean).is_err());
        }
        std::fs::remove_file(path).unwrap();
    }
}

/// What a model writes after reading another text, in steps of several lengths and with others, from the directory and from
/// its copy in GGUF.
#[test]
fn answers_are_those_of_transformers() {
    for name in ["small-t5", "small-flan-t5"] {
        let text = std::fs::read_to_string(dir(name).join("states.json")).unwrap();
        let case: serde_json::Value = serde_json::from_str(&text).unwrap();
        let [ids, answer]: [Vec<u32>; 2] = ["ids", "answer"].map(|key| serde_json::from_value(case[key].clone()).unwrap());
        let want: Vec<Vec<f32>> = serde_json::from_value(case["logits"].clone()).unwrap();
        let path = std::env::temp_dir().join(format!("inferllm-answers-{name}-{}.gguf", std::process::id()));
        Source::open(dir(name), &Setup::default()).unwrap().save(&path).unwrap();
        for from in [dir(name), path.clone()] {
            let model = Source::open(&from, &setup()).unwrap().load().unwrap();
            let mut all = model.prompt(ids.clone()).unwrap();
            assert_eq!(all[32..], [302]);
            assert!(model.prompt(all.clone()).is_err() && model.prompt(vec![5; 513]).is_err());
            all.extend(&answer);
            for cache in [None, Some(forja::DType::F16)] {
                let (mut session, mut at) = (model.session(cache), 0usize);
                for len in [10, 22, 1, 1, 7, 12] {
                    let logits = if at + len > 33 { len.min(2) } else { (at + len).saturating_sub(32) };
                    let part = Part { tokens: &all[at..at + len], session: &mut session, logits };
                    let got = model.forward_batch(None, &mut [part]);
                    at += len;
                    assert_eq!((session.len(), got.is_some()), (at, logits > 0));
                    if let Some(got) = got {
                        // Keys in F16 are not exact.
                        let (got, want) = (got.to_vec(), want[at - 32 - logits..at - 32].concat());
                        match cache {
                            None => close(&got, &want, &format!("{name}, up to {at}")),
                            Some(_) => assert!(got.iter().zip(&want).all(|(a, b)| (a - b).abs() < 0.02), "{name} in F16, up to {at}"),
                        }
                    }
                }
                // A copy goes on alone, and only to the start.
                let mut fork = session.clone();
                assert_eq!((fork.reachable(40), fork.truncate(53), fork.truncate(40), fork.len(), session.len()), (0, 53, 0, 0, 53));
            }
            // One that starts and another that goes on, in one pass.
            let mut sessions = [model.session(None), model.session(None)];
            model.forward(&all[..40], &mut sessions[0]);
            let [a, b] = &mut sessions;
            let parts = &mut [Part { tokens: &all[40..43], session: a, logits: 1 }, Part { tokens: &all[..35], session: b, logits: 2 }];
            let got = model.forward_batch(None, parts).unwrap().to_vec();
            close(&got, &[&want[10][..], &want[1], &want[2]].concat(), &format!("{name}, two texts"));
            let other = [&ids[5..20], &[302, 9, 8]].concat();
            let alone = model.forward(&other, &mut model.session(None)).to_vec();
            b.truncate(0);
            close(&model.forward(&other, b).to_vec(), &alone, &format!("{name}, another text after"));
        }
        std::fs::remove_file(path).unwrap();
    }
}

/// A text longer than what goes through the layers at once: in parts, or with the scores of attention in parts.
#[test]
fn long_texts_in_parts() {
    let tokens: Vec<u32> = (0..1100).map(|i| (7 * i * i + 3 * i + 5) % 256).collect();
    for name in ["small-gemma-embedding", "small-eurobert", "small-qwen3-score"] {
        let mut model = Source::open(dir(name), &setup()).unwrap().load().unwrap();
        (model.config.context, model.config.pooling) = (2048, Some(Pooling::Mean));
        let states = |tokens: &[u32]| model.vectors(&[tokens.to_vec().into()], Pooling::None).unwrap()[0].to_vec();
        let (all, size) = (states(&tokens), model.config.embd);
        assert_eq!(all.len(), 1100 * size);
        let mean = model.vectors(&[tokens.clone().into()], Pooling::Mean).unwrap()[0].to_vec();
        let want: Vec<f32> = (0..size).map(|i| all.iter().skip(i).step_by(size).sum::<f32>() / 1100.0).collect();
        close(&mean, &want, &format!("{name}, mean"));
        // What each one sees does not reach the other end, or does not see what comes after.
        if name == "small-qwen3-score" {
            close(&all[..500 * size], &states(&tokens[..500]), name);
        }
    }
}

/// Two texts that read together, and then each one writes in a pool with the other.
#[test]
fn several_texts_together() {
    for name in MODELS {
        let model = Source::open(dir(name), &setup()).unwrap().load().unwrap();
        let (ids, want) = case(name);
        let (mut at, mut sessions) = ([21, 4], [model.session(None), model.session(None)]);
        let [a, b] = &mut sessions;
        let mut parts = [(a, at[0]), (b, at[1])].map(|(session, n)| Part { tokens: &ids[..n], session, logits: 2 });
        let got = model.forward_batch(None, &mut parts).unwrap().to_vec();
        close(&got, &[&want[19..21], &want[2..4]].concat().concat(), &format!("{name}, two texts"));
        if !sessions[0].can_rewind() {
            continue;
        }
        let mut pool = KvPool::new();
        let all = sessions.each_ref().map(|s| pool.insert(s.caches()));
        for _ in 0..8 {
            let next = Next { pool: &mut pool, ids: &all, tokens: &at.map(|i| ids[i]) };
            let got = model.forward_batch(Some(next), &mut []).unwrap().to_vec();
            close(&got, &at.map(|i| want[i].clone()).concat(), &format!("{name}, a pool at {at:?}"));
            at = at.map(|i| i + 1);
        }
    }
}

/// The files for llama.cpp do not say whether the weights of the experts add up to 1: each architecture has its own.
#[test]
fn experts_of_llama_cpp() {
    for (name, arch) in [("small-qwen2moe", "qwen2moe"), ("small-qwen3moe", "qwen3moe"), ("small-mixtral", "llama"),
        ("small-hunyuan-moe", "hunyuan-moe"), ("small-minimax-m2", "minimax-m2"), ("small-mellum", "mellum")] {
        let mut source = Source::open(dir(name), &setup()).unwrap();
        assert!(source.metadata.remove(&format!("{arch}.expert_weights_norm")).is_some());
        let (ids, want) = case(name);
        close(&source.load().unwrap().logits(&ids, 0, ids.len()).to_vec(), &want.concat(), name);
        source.metadata.insert(format!("{arch}.expert_gating_func"), gguf::Value::U32(4));
        assert!(source.load().is_err());
    }
}

/// The published files of Mistral 4 do not say that its queries grow. Those made from its first format say it, and have the name of
/// DeepSeek 2.
#[test]
fn queries_grow_in_the_files_of_mistral_4() {
    let (ids, want) = case("small-mistral4");
    let mut source = Source::open(dir("small-mistral4"), &setup()).unwrap();
    let own = source.metadata.clone();
    for key in ["scale", "length"] {
        source.metadata.remove(&format!("mistral4.attention.temperature_{key}")).unwrap();
    }
    close(&source.load().unwrap().logits(&ids, 0, ids.len()).to_vec(), &want.concat(), "mistral4, without its growth");
    source.metadata = own.into_iter().map(|(key, v)| (key.replace("mistral4.", "deepseek2."), v)).collect();
    source.metadata.insert("general.architecture".into(), gguf::Value::String("deepseek2".into()));
    close(&source.load().unwrap().logits(&ids, 0, ids.len()).to_vec(), &want.concat(), "mistral4, as deepseek2");
    source.metadata.insert("deepseek2.attention.temperature_length".into(), gguf::Value::U32(0));
    assert!(source.load().is_err());
}

/// The present converter of llama.cpp writes in one the matrices of Qwen3.5 that have the same input.
#[test]
fn matrices_in_one() {
    let source = Source::open(dir("small-qwen35-heads"), &setup()).unwrap();
    let mut tensors: std::collections::BTreeMap<_, _> =
        source.weights.names().map(|n| (n.to_string(), source.weights.tensor(n).unwrap())).collect();
    for i in 0..3 {
        for (whole, parts) in [("attn_qkv_gate", ["attn_qkv", "attn_gate"]), ("ssm_beta_alpha", ["ssm_beta", "ssm_alpha"])] {
            let parts = parts.map(|p| tensors.remove(&format!("blk.{i}.{p}.weight")).unwrap());
            tensors.insert(format!("blk.{i}.{whole}.weight"), Tensor::cat(&parts.each_ref(), 0));
        }
    }
    let path = std::env::temp_dir().join(format!("inferllm-in-one-{}.gguf", std::process::id()));
    gguf::save(&path, &source.metadata, &tensors).unwrap();
    let model = Source::open(&path, &setup()).unwrap().load();
    std::fs::remove_file(&path).unwrap();
    let (ids, want) = case("small-qwen35-heads");
    close(&model.unwrap().logits(&ids, 0, ids.len()).to_vec(), &want.concat(), "qwen35, in one");
}

/// Files of llama.cpp with LayerNorm may also have the epsilon of RMSNorm, with the value that transformers gives by default.
#[test]
fn the_epsilon_is_that_of_its_norm() {
    let mut source = Source::open(dir("small-command-r"), &setup()).unwrap();
    source.metadata.insert("command-r.attention.layer_norm_rms_epsilon".into(), gguf::Value::F32(0.5));
    let (ids, want) = case("small-command-r");
    close(&source.load().unwrap().logits(&ids, 0, ids.len()).to_vec(), &want.concat(), "command-r");
}

/// The experts of the first layer on the CPU and the rest wherever the tests run.
#[test]
fn experts_on_the_cpu() {
    for name in EXPERTS {
        for layers in [1, usize::MAX] {
            let mut source = Source::open(dir(name), &setup()).unwrap();
            source.experts_on_cpu(layers);
            let model = source.place(&setup(), 64, None).unwrap().load().unwrap();
            let (ids, want) = case(name);
            close(&model.logits(&ids, 0, ids.len()).to_vec(), &want.concat(), &format!("{name}, {layers} layers"));
        }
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
    for name in MODELS {
        let path =
            std::env::temp_dir().join(format!("inferllm-{name}-{}.gguf", std::process::id()));
        Source::open(dir(name), &Setup::default())
            .unwrap()
            .save(&path)
            .unwrap();
        let source = Source::open(&path, &setup()).unwrap();
        let alone = |n: &str| n.contains(".ffn_") && n.trim_end_matches(".weight").ends_with(|c: char| c.is_ascii_digit());
        assert!(!source.weights.names().any(alone), "{name}: llama.cpp has the experts in one matrix");
        // What llama.cpp would not find by another name or with another shape.
        let asks: &[(&str, &[usize])] = match name {
            "small-mamba2" => &[("ssm_a", &[6, 1]), ("ssm_d", &[6, 1]), ("ssm_norm.weight", &[2, 48])],
            "small-granitehybrid" => &[("ssm_a", &[6, 1]), ("ffn_gate.weight", &[64, 48]), ("ffn_up.weight", &[64, 48])],
            "small-granitemoe_swa" => &[("ffn_up_shexp.weight", &[80, 48]), ("attn_sinks.weight", &[4])],
            "small-falcon-h1" => &[("ssm_d", &[6, 1]), ("ffn_norm", &[48])],
            _ => &[],
        };
        for (tensor, shape) in asks {
            let info = source.weights.info(&format!("blk.0.{tensor}"));
            assert_eq!(info.expect(tensor).shape, *shape, "{name} {tensor}");
        }
        if name == "small-hy_v3" {
            assert!(source.weights.contains("blk.1.exp_probs_b"), "llama.cpp has no .bias in this one");
        }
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

fn lora(name: &str, strength: f32) -> Vec<Lora> {
    vec![Lora { path: dir(name), strength }]
}

/// An adapter beside the weights and one added to them, against PEFT.
#[test]
fn adapters_are_those_of_peft() {
    for name in ["hunyuan", "qwen35", "qwen35-heads", "qwen3next"] {
        let (model, adapter) = (format!("small-{name}"), format!("lora-{name}"));
        let (ids, want) = case(&adapter);
        for merge in [false, true] {
            let run = |loras: &[Lora]| {
                let source = Source::open_with(dir(&model), &setup(), loras, merge).unwrap();
                source.load().unwrap().logits(&ids, 0, ids.len()).to_vec()
            };
            let what = format!("{name}, merged: {merge}");
            close(&run(&lora(&adapter, 1.0)), &want.concat(), &what);
            // Loaded with others and changed. Once they are added to the weights, they cannot change.
            let loaded = Source::open_with(dir(&model), &setup(), &lora(&adapter, 0.0), merge).unwrap().load().unwrap();
            match loaded.with_strengths(&[1.0]) {
                Ok(changed) => close(&changed.logits(&ids, 0, ids.len()).to_vec(), &want.concat(), &what),
                // There the heads have another order than in the adapter, so it is added to their matrices.
                Err(e) => assert!(merge || name == "qwen35-heads", "{e}"),
            }
            assert!(!merge || loaded.with_strengths(&[1.0]).is_err());
            // Two halves are one, and none is the model.
            close(&run(&[lora(&adapter, 0.5), lora(&adapter, 0.5)].concat()), &want.concat(), &what);
            close(&run(&lora(&adapter, 0.0)), &case(&model).1.concat(), &what);
        }
    }
}

/// The same in GGUF: the model written with the adapter inside, and an adapter of llama.cpp beside it.
#[test]
fn adapters_in_gguf() {
    let temp = |what: &str| std::env::temp_dir().join(format!("inferllm-{what}-{}.gguf", std::process::id()));
    let (whole, plain, half) = (temp("lora-whole"), temp("lora-plain"), temp("lora-half"));
    let (ids, want) = case("lora-hunyuan");
    let cpu = Setup::default();
    Source::open_with(dir("small-hunyuan"), &cpu, &lora("lora-hunyuan", 1.0), true).unwrap().save(&whole).unwrap();
    Source::open(dir("small-hunyuan"), &cpu).unwrap().save(&plain).unwrap();
    let names = gguf_names(forja::io::Remap::new(), false).unwrap();
    let write = |pairs: Vec<(String, Tensor, Tensor)>| {
        let of = |s: &str| gguf::Value::String(s.into());
        let about = [("general.type", of("adapter")), ("adapter.type", of("lora")), ("adapter.lora.alpha", gguf::Value::F32(6.0))];
        let tensors = pairs.into_iter().flat_map(|(n, a, b)| [(format!("{n}.lora_a"), a), (format!("{n}.lora_b"), b)]);
        gguf::save(&half, &about.map(|(k, v)| (k.to_string(), v)).into(), &tensors.collect()).unwrap();
    };
    let peft = Adapter::open(dir("lora-hunyuan")).unwrap().rename(&names).unwrap();
    write(peft.pairs.iter().map(|(n, p)| (n.clone(), p.a().clone(), p.b().clone())).collect());

    let run = |path: &PathBuf, loras: &[Lora]| {
        let source = Source::open_with(path, &setup(), loras, false).unwrap();
        source.load().unwrap().logits(&ids, 0, ids.len()).to_vec()
    };
    let beside = vec![Lora { path: half.clone(), strength: 1.0 }];
    close(&run(&whole, &[]), &want.concat(), "hunyuan, inside");
    close(&run(&plain, &beside), &want.concat(), "hunyuan, beside");

    // Over quantized weights, which stay as they are. The other matrices are not multiples of a block.
    let blocks = Setup { recipe: Recipe::parse("ffn_down=q8_0").unwrap(), ..setup() };
    let source = Source::open_with(&plain, &blocks, &beside, false).unwrap();
    let got = source.load().unwrap().logits(&ids, 0, ids.len()).to_vec();
    let worst = got.iter().zip(want.concat()).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    // The adapter moves the logits by up to 31.
    assert!(worst > 1e-3 && worst < 3.0, "{worst}");

    // What would give another text is an error.
    let fails = |model: &PathBuf, loras: &[Lora]| Source::open_with(model, &setup(), loras, false).err().unwrap().to_string();
    let other = fails(&plain, &lora("lora-hunyuan", 1.0));
    assert!(other.contains("needs an adapter in GGUF"), "{other}");
    let other = fails(&dir("small-hunyuan"), &beside);
    assert!(other.contains("one of PEFT"), "{other}");
    let table = |rows, rank| Tensor::zeros(&[rows, rank], &Device::cpu());
    write(vec![("token_embd.weight".into(), table(320, 2), table(48, 2))]);
    let tied = fails(&plain, &beside);
    assert!(tied.contains("also the output matrix"), "{tied}");
    for path in [whole, plain, half] {
        std::fs::remove_file(path).unwrap();
    }
}
