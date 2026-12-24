//! Models of Hugging Face, importance matrices and calibration, on a small random model written
//! here. What they do on a real one is in docs/RESULTADOS.md.

use forja::calibrate::{Gptq, Groups, Order};
use forja::io::{self, Imatrix};
use forja::{DType, Device, Rng, Setup, Tensor};
use inferllm_rs::model::observe;
use inferllm_rs::quantize::{Method, quantize};
use inferllm_rs::source::hugging_face_name;
use inferllm_rs::{Model, Source, text};
use serde_json::json;
use std::collections::BTreeMap;
use std::path::PathBuf;

struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Dir {
        let dir = std::env::temp_dir().join(format!("inferllm-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Dir(dir)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn setup() -> Setup {
    let id = std::env::var("FORJA_TEST_DEVICE").unwrap_or_else(|_| "cpu".into());
    Setup {
        device: Device::open(&id).unwrap(),
        ..Setup::default()
    }
}

/// GPT-2's characters for the bytes, whose places are their ids here.
fn vocabulary() -> Vec<String> {
    let plain = |b: &u32| (0x21..=0x7e).contains(b) || (0xa1..=0xac).contains(b) || *b >= 0xae;
    let mut next = 256;
    let one = |b: u32| {
        let c = if plain(&b) {
            b
        } else {
            next += 1;
            next - 1
        };
        char::from_u32(c).unwrap().to_string()
    };
    (0..256).map(one).collect()
}

/// Two layers of Qwen2, whose heads share keys and values or not.
fn write(dir: &Dir, kv_heads: usize) {
    let (mut rng, cpu) = (Rng::new(1), Device::cpu());
    let mut t = BTreeMap::new();
    let mut put = |name: String, shape: &[usize], scale: f32| {
        t.insert(name, &Tensor::randn(shape, &mut rng, &cpu) * scale);
    };
    put("model.embed_tokens.weight".into(), &[259, 64], 1.0);
    for l in 0..2 {
        let kv = 16 * kv_heads;
        for (n, out, inputs) in [
            ("self_attn.q_proj", 64, 64),
            ("self_attn.k_proj", kv, 64),
            ("self_attn.v_proj", kv, 64),
            ("self_attn.o_proj", 64, 64),
            ("mlp.gate_proj", 128, 64),
            ("mlp.up_proj", 128, 64),
            ("mlp.down_proj", 64, 128),
        ] {
            put(format!("model.layers.{l}.{n}.weight"), &[out, inputs], 0.12);
            if n.starts_with("self") && !n.contains("o_proj") {
                put(format!("model.layers.{l}.{n}.bias"), &[out], 0.1);
            }
        }
    }
    // Inputs of very different sizes, as in real models.
    for n in [
        "layers.0.input_layernorm",
        "layers.0.post_attention_layernorm",
        "layers.1.input_layernorm",
        "layers.1.post_attention_layernorm",
        "norm",
    ] {
        let w = Tensor::randn(&[64], &mut rng, &cpu).exp();
        t.insert(format!("model.{n}.weight"), w);
    }
    io::save(dir.0.join("model.safetensors"), &t).unwrap();
    let config = json!({"model_type": "qwen2", "hidden_size": 64, "num_hidden_layers": 2,
        "num_attention_heads": 4, "num_key_value_heads": kv_heads, "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0, "intermediate_size": 128, "max_position_embeddings": 512, "eos_token_id": 258,
        "tie_word_embeddings": true});
    std::fs::write(dir.0.join("config.json"), config.to_string()).unwrap();
    let mut vocab: serde_json::Map<_, _> = vocabulary()
        .into_iter()
        .enumerate()
        .map(|(i, c)| (c, json!(i)))
        .collect();
    vocab.insert("he".into(), json!(256));
    vocab.insert("hel".into(), json!(257));
    let tokenizer = json!({
        "added_tokens": [{"id": 258, "content": "<|im_end|>", "special": true}],
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"}},
            {"type": "ByteLevel"}]},
        // The two ways that files have of writing them.
        "model": {"type": "BPE", "vocab": vocab, "merges": ["h e", ["he", "l"]]},
    });
    std::fs::write(dir.0.join("tokenizer.json"), tokenizer.to_string()).unwrap();
}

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
    let p = text::perplexity(&model, &chunks, |_, _| {});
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
                hugging_face_name(name).unwrap(),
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
