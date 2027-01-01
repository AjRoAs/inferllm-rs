//! With a draft model, or the last time that the same was written, right or wrong, the texts are those without it.

mod small;

use forja::io;
use forja::{Device, Rng, Tensor};
use inferllm_rs::batch::{Batch, Event, Request, can_draft, goes_back};
use inferllm_rs::grammar::Grammar;
use inferllm_rs::{Sampler, Source};
use serde_json::json;
use small::{Dir, setup, write};
use std::collections::BTreeMap;

/// What guesses, how many tokens at most, and whether always as many as it can.
#[derive(Clone, Copy)]
enum Guess<'a> {
    Small(&'a inferllm_rs::Model, f32),
    /// Tokens to look for.
    Repeat(usize),
}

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
            {"type": "ByteLevel", "use_regex": false}]},
        "model": {"type": "BPE", "vocab": vocab, "merges": ["h e", ["he", "l"]]},
    });
    std::fs::write(dir.0.join("tokenizer.json"), tokenizer.to_string()).unwrap();
}

/// Texts of all lengths in fewer slots, with every kind of sampler, are the same with a draft model as without it.
#[test]
fn a_batch_with_a_draft_writes_the_same() {
    let (target_dir, draft_dir) = (Dir::new("batch-target"), Dir::new("batch-draft"));
    write(&target_dir, 2);
    write_draft(&draft_dir, 7);
    let open = |dir: &Dir| {
        let source = Source::open(&dir.0, &setup()).unwrap();
        let mut model = source.load().unwrap();
        model.config.context = 4096;
        (model, source.tokenizer().unwrap())
    };
    let ((target, tokenizer), (draft, tokens)) = (open(&target_dir), open(&draft_dir));
    can_draft((&target, &tokenizer), (&draft, &tokens)).unwrap();
    let sampler = |i: usize, plain: bool| {
        if plain {
            return Sampler::greedy();
        }
        let mut s = if i.is_multiple_of(2) { Sampler::greedy() } else { Sampler::new(0.7, 40, 0.95, 0.01, i as u64) };
        match i {
            2 | 3 => (s.repeat_penalty, s.top_logprobs) = (1.3, Some(2)),
            5 => (s.mirostat, s.mirostat_tau) = (2, 4.0),
            _ => {}
        }
        s
    };
    let run = |with: Option<(Guess, usize, bool)>, plain: bool| {
        let mut batch = Batch::new(&target, &tokenizer, 3, 1300, None);
        if let Some((guess, most, always)) = with {
            batch = match guess {
                Guess::Small(small, least) => batch.draft(small, most, least),
                Guess::Repeat(n) => batch.repeat(n, most),
            };
            if always {
                batch = batch.guess_always();
            }
        }
        let (mut texts, mut steps, mut drafted, mut accepted) = (BTreeMap::new(), 0, 0, 0);
        for (i, len) in [1, 600, 17, 2, 1100, 40, 512, 513, 9, 1290].into_iter().enumerate() {
            let prompt = (0..len).map(|t| ((t * t * 7 + t * i + 3 * i) % 256) as u32).collect();
            let grammar = (i == 8 && !plain).then(|| Grammar::gbnf("root ::= [a-c]+ \"x\"? [0-9]*").unwrap());
            let ask = Request { prompt, max: 5 + 9 * i, sampler: sampler(i, plain), ignore_end: i % 3 == 0, grammar, strengths: None, mark: None };
            batch.submit(ask).unwrap();
        }
        // One that goes on where another ended.
        let mut again = true;
        while !batch.is_idle() || again {
            if batch.is_idle() {
                again = false;
                let prompt = (0..590).map(|t| ((t * t * 7 + t + 3) % 256) as u32).chain([1, 2, 3]).collect();
                let ask = Request { prompt, max: 30, sampler: sampler(0, plain), ignore_end: true, grammar: None, strengths: None, mark: None };
                batch.submit(ask).unwrap();
            }
            for (id, event) in forja::no_grad(|| batch.step()) {
                let (tokens, last, probs) = texts.entry(id).or_insert((Vec::new(), None, 0));
                match event {
                    Event::Token(id) => tokens.push(id),
                    Event::Logprob(_) => *probs += 1,
                    Event::Start { .. } | Event::Prompt(_) => {}
                    end => *last = Some(end),
                }
            }
            steps += 1;
            drafted += batch.last().drafted;
            accepted += batch.last().accepted;
        }
        (texts, steps, drafted, accepted)
    };
    let (want, alone, ..) = run(None, false);
    let first = want.clone();
    assert!(want.values().map(|t| t.0.len()).sum::<usize>() > 250, "short texts");
    for (small, most, least) in [(&target, 4, 0.0), (&target, 1, 0.0), (&target, 9, 0.3), (&draft, 3, 0.0), (&draft, 6, 0.02)] {
        let (got, steps, drafted, accepted) = run(Some((Guess::Small(small, least), most, true)), false);
        println!("{most} {least}: {steps} steps for {alone}, {accepted} of {drafted}");
        assert!(got == want, "{most} {least}");
        assert!(drafted > 0 && accepted <= drafted);
        assert!(small as *const _ != &target || steps < alone, "{steps} steps for {alone}");
    }
    for (n, most) in [(1, 1), (1, 7), (2, 48), (3, 600)] {
        let (got, steps, drafted, accepted) = run(Some((Guess::Repeat(n), most, true)), false);
        println!("the last {n}, {most}: {steps} steps for {alone}, {accepted} of {drafted}");
        assert!(got == want, "{n} {most}");
        assert!(accepted > 0 && accepted < drafted);
    }
    // The model itself always guesses its most likely token, in as few steps as that takes.
    let (want, alone, ..) = run(None, true);
    let (got, steps, drafted, accepted) = run(Some((Guess::Small(&target, 0.0), 4, true)), true);
    println!("{steps} steps for {alone}, {accepted} of {drafted}");
    assert!(got == want && accepted == drafted && 3 * steps < 2 * alone, "{steps} steps for {alone}, {accepted} of {drafted}");
    // With as many guesses as the clock says, which are others each time.
    let (right, wrong) = (Guess::Small(&target, 0.0), Guess::Small(&draft, 0.0));
    for (guess, plain, want) in [(right, true, &want), (right, false, &first), (wrong, false, &first), (Guess::Repeat(1), true, &want)] {
        let (got, steps, drafted, accepted) = run(Some((guess, 9, false)), plain);
        println!("{steps} steps for {alone}, {accepted} of {drafted}");
        assert!(&got == want && drafted > 0);
    }
    // Other tokens, or a state that does not go back.
    let source = Source::open(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/small-mamba"), &setup()).unwrap();
    let (mamba, other) = (source.load().unwrap(), source.tokenizer().unwrap());
    assert!(can_draft((&target, &tokenizer), (&mamba, &tokenizer)).is_err());
    assert!(can_draft((&mamba, &other), (&mamba, &other)).is_err());
    assert!(goes_back(&target).is_ok() && goes_back(&mamba).is_err());
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/small-qwen3moe");
    let other = Source::open(dir, &setup()).unwrap().tokenizer().unwrap();
    assert!(can_draft((&target, &tokenizer), (&draft, &other)).is_err());
}

/// `generate --draft` and `--spec-type ngram-simple` write what `generate` writes, with everything that chooses the tokens.
#[test]
fn the_command_writes_the_same_with_a_draft() {
    let (target, small) = (Dir::new("command-target"), Dir::new("command-draft"));
    write(&target, 2);
    write_draft(&small, 7);
    let device = std::env::var("FORJA_TEST_DEVICE").unwrap_or("cpu".into());
    let prompt = "hello there, ".repeat(35);
    let run = |more: &[&str]| {
        let mut command = std::process::Command::new(env!("CARGO_BIN_EXE_inferllm-rs"));
        command.args(["generate", "--device", &device, "-p", &prompt, "--ids", "-m"]).arg(&target.0).args(more);
        let out = command.output().unwrap();
        let log = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(out.status.success(), "{more:?}: {log}");
        let ids = log.lines().find(|l| l.starts_with("generated ids")).unwrap().to_string();
        (out.stdout, ids, log)
    };
    let drafts = [&target, &small].map(|d| d.0.to_str().unwrap());
    let greedy = ["--temp", "0"];
    let all: [&[&str]; 6] = [
        &greedy,
        &["--temp", "0.8", "--seed", "3"],
        &["--temp", "0", "--grammar", "root ::= [a-c]+ \"x\"? [0-9]*"],
        &["--temp", "0.7", "--seed", "4", "--repeat-penalty", "1.3", "--repeat-last-n", "64"],
        &["--temp", "0.9", "--seed", "5", "--mirostat", "2"],
        &["--temp", "0.9", "--seed", "6", "--dry-multiplier", "0.8", "--xtc-probability", "0.5"],
    ];
    for options in all {
        let want = run(&[options, &["-n", "60"]].concat());
        let repeat = ["--spec-type", "ngram-simple", "--spec-ngram-simple-size-n", "2"];
        for with in [&["--draft", drafts[0], "--draft-p-min", "0.01"], &["--draft", drafts[1], "--draft-p-min", "0.01"], &repeat] {
            let got = run(&[options, &["-n", "60"], &with[..]].concat());
            assert!((&got.0, &got.1) == (&want.0, &want.1), "{options:?} with {with:?}: {} for {}", got.1, want.1);
            assert!(got.2.contains("speculative: "), "{}", got.2);
        }
    }
    let none = [&greedy[..], &["-n", "0"]].concat();
    assert_eq!(run(&[&none[..], &["--draft", drafts[1]]].concat()).0, run(&none).0);
}
