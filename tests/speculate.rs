//! Speculative decoding tests: at `temperature == 0`, output must be bit-for-bit identical to
//! standard generation regardless of lookahead or draft model disagreement.

mod small;

use forja::io;
use forja::{Device, Rng, Setup, Tensor};
use inferllm_rs::{Sampler, Source, generate, generate_speculative};
use serde_json::json;
use small::{Dir, setup, write};
use std::collections::BTreeMap;

/// Writes a smaller 1-layer random draft model with the exact same vocabulary as `small::write`.
fn write_draft(dir: &Dir, seed: u64) {
    let (mut rng, cpu) = (Rng::new(seed), Device::cpu());
    let mut t = BTreeMap::new();
    let mut put = |name: String, shape: &[usize], scale: f32| {
        t.insert(name, &Tensor::randn(shape, &mut rng, &cpu) * scale);
    };
    put("model.embed_tokens.weight".into(), &[259, 32], 1.0);
    for (n, out, inputs) in [
        ("self_attn.q_proj", 32, 32),
        ("self_attn.k_proj", 16, 32),
        ("self_attn.v_proj", 16, 32),
        ("self_attn.o_proj", 32, 32),
        ("mlp.gate_proj", 64, 32),
        ("mlp.up_proj", 64, 32),
        ("mlp.down_proj", 32, 64),
    ] {
        put(format!("model.layers.0.{n}.weight"), &[out, inputs], 0.15);
        if n.starts_with("self") && !n.contains("o_proj") {
            put(format!("model.layers.0.{n}.bias"), &[out], 0.1);
        }
    }
    for n in [
        "layers.0.input_layernorm",
        "layers.0.post_attention_layernorm",
        "norm",
    ] {
        t.insert(format!("model.{n}.weight"), Tensor::randn(&[32], &mut rng, &cpu).exp());
    }
    io::save(dir.0.join("model.safetensors"), &t).unwrap();
    let config = json!({
        "model_type": "qwen2",
        "hidden_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "intermediate_size": 64,
        "max_position_embeddings": 512,
        "eos_token_id": 258,
        "tie_word_embeddings": true
    });
    std::fs::write(dir.0.join("config.json"), config.to_string()).unwrap();
    let mut vocab: serde_json::Map<_, _> = small::vocabulary()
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
        "model": {"type": "BPE", "vocab": vocab, "merges": ["h e", ["he", "l"]]},
    });
    std::fs::write(dir.0.join("tokenizer.json"), tokenizer.to_string()).unwrap();
}

#[test]
fn greedy_speculative_matches_standard_generation_exactly() {
    let target_dir = Dir::new("spec-target");
    write(&target_dir, 2);
    let draft_dir = Dir::new("spec-draft");
    write_draft(&draft_dir, 42);

    let cfg = setup();
    let target_src = Source::open(&target_dir.0, &cfg).unwrap();
    let target = target_src.load().unwrap();
    let tokenizer = target_src.tokenizer().unwrap();
    let draft = Source::open(&draft_dir.0, &cfg).unwrap().load().unwrap();

    let prompts = ["hello", "the end, hello there", "42", "a b c d e f"];
    for prompt_text in prompts {
        let prompt = tokenizer.encode(prompt_text, true);
        for max in [1, 7, 32] {
            let mut base_sampler = Sampler::greedy();
            let mut base_session = target.session(None);
            let want = generate(
                &target,
                &mut base_session,
                &tokenizer,
                &mut base_sampler,
                &prompt,
                max,
                |_| {},
            );

            // 1. Self-draft (draft == target): 100% acceptance and far fewer target steps.
            for lookahead in [1, 4, 8] {
                let mut t_sess = target.session(None);
                let mut d_sess = target.session(None);
                let mut s = Sampler::greedy();
                let mut streamed = Vec::new();
                let (got, stats) = generate_speculative(
                    &target,
                    &mut t_sess,
                    &target,
                    &mut d_sess,
                    &tokenizer,
                    &mut s,
                    &prompt,
                    max,
                    lookahead,
                    |id| streamed.push(id),
                )
                .unwrap();
                assert_eq!(got, want, "self-draft mismatch ({prompt_text:?}, max={max}, k={lookahead})");
                assert_eq!(streamed, want);
                assert_eq!(stats.tokens, want.len());
                assert_eq!(stats.accepted, stats.drafted, "self-draft must accept every draft token");
                if want.len() >= 10 && lookahead == 4 {
                    assert!(
                        stats.target_steps < want.len(),
                        "expected fewer target steps than tokens ({} vs {})",
                        stats.target_steps,
                        want.len()
                    );
                }
            }

            // 2. Different smaller 1-layer draft model: frequent rejections + KV cache rewinds,
            // yet exact bit-for-bit identical output.
            for lookahead in [1, 3, 6] {
                let mut t_sess = target.session(None);
                let mut d_sess = draft.session(None);
                let mut s = Sampler::greedy();
                let mut streamed = Vec::new();
                let (got, stats) = generate_speculative(
                    &target,
                    &mut t_sess,
                    &draft,
                    &mut d_sess,
                    &tokenizer,
                    &mut s,
                    &prompt,
                    max,
                    lookahead,
                    |id| streamed.push(id),
                )
                .unwrap();
                assert_eq!(got, want, "small-draft mismatch ({prompt_text:?}, max={max}, k={lookahead})");
                assert_eq!(streamed, want);
                assert_eq!(stats.tokens, want.len());
            }
        }
    }
}

#[test]
fn stochastic_speculative_and_validation() {
    let target_dir = Dir::new("spec-stoch-t");
    write(&target_dir, 2);
    let draft_dir = Dir::new("spec-stoch-d");
    write_draft(&draft_dir, 99);

    let cfg = setup();
    let target_src = Source::open(&target_dir.0, &cfg).unwrap();
    let target = target_src.load().unwrap();
    let tokenizer = target_src.tokenizer().unwrap();
    let draft = Source::open(&draft_dir.0, &cfg).unwrap().load().unwrap();

    let prompt = tokenizer.encode("hello world", true);
    let mut s = Sampler::new(0.8, 20, 0.95, 0.05, 123);
    let (out, stats) = generate_speculative(
        &target,
        &mut target.session(None),
        &draft,
        &mut draft.session(None),
        &tokenizer,
        &mut s,
        &prompt,
        24,
        4,
        |_| {},
    )
    .unwrap();
    assert!(!out.is_empty() && out.len() <= 24);
    assert_eq!(stats.tokens, out.len());
    assert!(out.iter().all(|&id| !tokenizer.is_end(id)));

    // Models that cannot rewind (Mamba) must be refused cleanly.
    let mamba_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/small-mamba");
    let mamba_src = Source::open(mamba_dir, &Setup::new(&Device::cpu())).unwrap();
    let mamba = mamba_src.load().unwrap();
    let mamba_tok = mamba_src.tokenizer().unwrap();
    let err = generate_speculative(
        &mamba,
        &mut mamba.session(None),
        &mamba,
        &mut mamba.session(None),
        &mamba_tok,
        &mut Sampler::greedy(),
        &[1, 2, 3],
        8,
        4,
        |_| {},
    );
    assert!(err.is_err());
}
