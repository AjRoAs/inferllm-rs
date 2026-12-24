//! `inferllm-rs generate -m MODEL -p PROMPT [-n 64] [--temp 0] [--top-k 40]
//! [--top-p 0.95] [--min-p 0.05] [--seed 1] [--cache f16|f32] [--ids] [--no-display-prompt]`
//!
//! MODEL is a GGUF file or the directory of a model of Hugging Face, with its `config.json`,
//! `tokenizer.json` and safetensors, quantized (GPTQ, AWQ, bitsandbytes...) or not.
//!
//! The prompt is read with special tokens, as llama.cpp does: `<|im_start|>` is one token.
//!
//! `inferllm-rs tokenize -m MODEL -p TEXT`
//!
//! `inferllm-rs bench -m MODEL [-p 512] [-n 128] [-r 3] [--cache f16|f32]`: tokens
//! per second reading a prompt of `-p` tokens and generating `-n`, as `llama-bench` measures them.
//!
//! `inferllm-rs convert -m MODEL -o OUT.gguf --quant q4_k`: writes the weights as they are loaded.
//!
//! `inferllm-rs perplexity -m MODEL -f TEXT.txt [--ctx 512] [--chunks N]`: as `llama-perplexity`.
//!
//! `inferllm-rs imatrix -m MODEL -f TEXT.txt -o OUT.gguf [--ctx 512] [--chunks N]
//! [--process-output]`: the importance matrix of the model, as `llama-imatrix`; `.dat` is its older
//! format. `--imatrix OUT.gguf` quantizes with it, in any command.
//!
//! `inferllm-rs gptq|awq -m DIR -f TEXT.txt -o OUT_DIR [--bits 4] [--group 128] [--asym|--sym]
//! [--samples 128] [--ctx 512] [--order groups|energy|natural] [--damp 0.05]`: calibrates a model of
//! Hugging Face and writes another that transformers loads.
//!
//! `-m` takes a GGUF file or a directory of Hugging Face. All of them take forja's options, `--device`,
//! `--dtype`, `--quant` and `--imatrix`: see [`forja::Setup`].

mod bench;

use forja::calibrate::{Gptq, Groups, Order};
use forja::io::Recipe;
use forja::{DType, Setup};
use inferllm_rs::quantize::{Method, quantize};
use inferllm_rs::{Model, Sampler, Source, Tokenizer, generate, text};
use std::io::Write;
use std::time::Instant;

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

/// Feeds a reference continuation, such as llama.cpp's greedy text, token by token and reports
/// the first token where this model's greedy choice differs, with both logits: a gap far below
/// the spread of the logits means the two implementations are at a tie, not that one is wrong.
fn margin(
    model: &Model,
    session: &mut inferllm_rs::Session,
    tokenizer: &Tokenizer,
    prompt: &[u32],
    text: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let reference = tokenizer.encode_raw(text, false);
    let piece = |id: u32| format!("{:?}", String::from_utf8_lossy(&tokenizer.bytes(id, true)));
    forja::no_grad(|| {
        let mut logits = model.forward(prompt, session).to_vec();
        for (i, &want) in reference.iter().enumerate() {
            let got = inferllm_rs::sample::argmax(&logits);
            if got != want {
                let (lo, hi) = logits
                    .iter()
                    .fold((f32::MAX, f32::MIN), |(a, b), &x| (a.min(x), b.max(x)));
                println!(
                    "token {i}: forja {} {:.4}, reference {} {:.4}, gap {:.4} of a logit range of {:.1}",
                    piece(got),
                    logits[got as usize],
                    piece(want),
                    logits[want as usize],
                    logits[got as usize] - logits[want as usize],
                    hi - lo
                );
                return;
            }
            logits = model.forward(&[want], session).to_vec();
        }
        println!(
            "same greedy choice for all {} reference tokens",
            reference.len()
        );
    });
    Ok(())
}

/// Prints, for the prompt and then after each reference token, one line with the log
/// probabilities of the `k` most likely next tokens: `id:logprob id:logprob ...`.
fn logprobs(
    model: &Model,
    session: &mut inferllm_rs::Session,
    tokenizer: &Tokenizer,
    prompt: &[u32],
    text: &str,
    k: usize,
) {
    let reference = tokenizer.encode_raw(text, false);
    forja::no_grad(|| {
        let mut logits = model.forward(prompt, session);
        for i in 0..=reference.len() {
            let lp = logits.log_softmax(-1).to_vec();
            let mut order: Vec<usize> = (0..lp.len()).collect();
            order.sort_by(|&a, &b| lp[b].total_cmp(&lp[a]));
            let line: Vec<String> = order[..k]
                .iter()
                .map(|&j| format!("{j}:{:.6}", lp[j]))
                .collect();
            println!("{}", line.join(" "));
            if let Some(&next) = reference.get(i) {
                logits = model.forward(&[next], session);
            }
        }
    });
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut setup = Setup::from_args(&mut args)?;
    let command = args.first().map(String::as_str).unwrap_or("");
    let flag = |names: &[&str]| {
        args.iter()
            .position(|a| names.contains(&a.as_str()))
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let has = |name: &str| args.iter().any(|a| a == name);
    let path = flag(&["-m", "--model"]).ok_or("missing -m MODEL, a GGUF file or a directory of Hugging Face")?;
    let num = |names: &[&str], default: f64| -> Result<f64, Box<dyn std::error::Error>> {
        Ok(flag(names)
            .map(|v| v.parse())
            .transpose()?
            .unwrap_or(default))
    };
    let cache = match flag(&["--cache"]).as_deref() {
        None | Some("f32") => None,
        Some("f16") => Some(DType::F16),
        Some(other) => return Err(format!("cache type {other}").into()),
    };
    if matches!(command, "gptq" | "awq") && setup.recipe.is_empty() {
        // Half precision weights are read again in every product, and there are many.
        setup.recipe = Recipe::new().float(DType::F32)?;
    }
    let source = Source::open(&path, &setup)?;
    if command == "convert" {
        let out = flag(&["-o"]).ok_or("missing -o OUT.gguf")?;
        let summary = source.weights.summary();
        source.save(&out)?;
        for (storage, (tensors, bytes)) in summary {
            eprintln!("{storage}: {tensors} tensors, {:.1} MiB", bytes as f64 / (1 << 20) as f64);
        }
        return Ok(());
    }
    if command == "bench" {
        let options = bench::Options {
            prompt: num(&["-p"], 512.0)? as usize,
            tokens: num(&["-n"], 128.0)? as usize,
            rounds: num(&["-r"], 3.0)?.max(1.0) as usize,
            cache,
        };
        println!("{}", setup.describe());
        let model = source.load()?;
        setup.run(|| bench::run(&model, &options));
        return Ok(());
    }
    if matches!(command, "perplexity" | "imatrix" | "gptq" | "awq") {
        let file = flag(&["-f", "--file"]).ok_or("missing -f TEXT.txt")?;
        let text = std::fs::read_to_string(&file)?;
        let size = num(&["--ctx"], 512.0)? as usize;
        let calibrates = matches!(command, "gptq" | "awq");
        let default = if calibrates { 128.0 } else { f64::INFINITY };
        let most = num(&["--chunks", "--samples"], default)? as usize;
        let chunks = text::chunks(&source.tokenizer()?, &text, size, most)?;
        let (start, count) = (Instant::now(), chunks.len());
        eprintln!("{}, {count} chunks of {size} tokens", setup.describe());
        let mut model = source.load()?;
        let progress = |i: usize, of: usize| {
            eprint!("\r{}/{of}, {:.0} s", i + 1, start.elapsed().as_secs_f64());
        };
        if command == "perplexity" {
            let p = setup.run(|| {
                text::perplexity(&model, &chunks, |i, so_far| {
                    progress(i, count);
                    eprint!(", {so_far:.4}  ");
                })
            });
            eprintln!();
            println!("perplexity: {:.4} +/- {:.4} ({} tokens)", p.value, p.error, p.tokens);
            return Ok(());
        }
        let out = flag(&["-o"]).ok_or("missing -o")?;
        if command == "imatrix" {
            let output = has("--process-output");
            let mut matrix =
                setup.run(|| text::importance(&model, &chunks, output, |i| progress(i, count)))?;
            matrix.datasets.push(file);
            matrix.save(&out)?;
            eprintln!("\n{} weights written to {out}", matrix.entries.len());
            return Ok(());
        }
        let groups = Groups {
            bits: num(&["--bits"], 4.0)? as usize,
            size: num(&["--group"], 128.0)?.max(0.0) as usize,
            symmetric: if command == "gptq" { !has("--asym") } else { has("--sym") },
        };
        let method = if command == "gptq" {
            let order = match flag(&["--order"]).as_deref() {
                None | Some("groups") => Order::Groups,
                Some("energy") => Order::Energy,
                Some("natural") => Order::Natural,
                Some(other) => return Err(format!("--order {other}").into()),
            };
            let damp = num(&["--damp"], 0.05)?;
            Method::Gptq(Gptq { groups, order, damp })
        } else {
            Method::Awq(groups)
        };
        let layers = model.config.layers;
        let changed = setup.run(|| quantize(&mut model, &chunks, method, |i| progress(i, layers)))?;
        source.save_as(std::path::Path::new(&out), changed, method.config())?;
        eprintln!("\nwritten to {out}");
        return Ok(());
    }
    let prompt = flag(&["-p", "--prompt"]).ok_or("missing -p PROMPT")?;
    let tokenizer = source.tokenizer()?;
    let ids = tokenizer.encode(&prompt, true);
    match command {
        "tokenize" => {
            for id in ids {
                println!(
                    "{id:>7} -> {:?}",
                    String::from_utf8_lossy(&tokenizer.bytes(id, true))
                );
            }
            return Ok(());
        }
        "generate" | "margin" | "logprobs" => {}
        _ => {
            return Err(
                "usage: inferllm-rs generate|tokenize|margin|logprobs|bench|convert|perplexity|imatrix|gptq|awq -m MODEL ...".into(),
            );
        }
    }
    let n = num(&["-n"], 64.0)? as usize;
    let mut sampler = Sampler::new(
        num(&["--temp"], 0.0)? as f32,
        num(&["--top-k"], 40.0)? as usize,
        num(&["--top-p"], 0.95)? as f32,
        num(&["--min-p"], 0.05)? as f32,
        num(&["--seed"], 1.0)? as u64,
    );

    let t0 = Instant::now();
    let model = source.load()?;
    let loaded = t0.elapsed();
    let mut session = model.session(cache);
    if command == "margin" {
        let text = flag(&["--ref"]).ok_or("margin needs --ref TEXT, the reference continuation")?;
        return setup.run(|| margin(&model, &mut session, &tokenizer, &ids, &text));
    }
    if command == "logprobs" {
        let text = flag(&["--ref"]).unwrap_or_default();
        let k = num(&["-k"], 10.0)? as usize;
        setup.run(|| logprobs(&model, &mut session, &tokenizer, &ids, &text, k));
        return Ok(());
    }
    session.reserve(ids.len() + n);
    if !has("--no-display-prompt") {
        print!("{prompt}");
        std::io::stdout().flush()?;
    }
    // Tokens can end in the middle of a character: print whole characters only.
    let mut pending = Vec::new();
    let mut first = None;
    let t1 = Instant::now();
    let out = setup.run(|| {
        generate(&model, &mut session, &tokenizer, &mut sampler, &ids, n, |id| {
            first.get_or_insert_with(|| t1.elapsed());
            pending.extend(tokenizer.bytes(id, false));
            let valid = match std::str::from_utf8(&pending) {
                Ok(_) => pending.len(),
                Err(e) if e.error_len().is_none() => e.valid_up_to(),
                Err(_) => pending.len(),
            };
            print!("{}", String::from_utf8_lossy(&pending[..valid]));
            let _ = std::io::stdout().flush();
            pending.drain(..valid);
        })
    });
    println!("{}", String::from_utf8_lossy(&pending));
    let total = t1.elapsed();
    let first = first.unwrap_or(total);
    let rest = out.len().saturating_sub(1).max(1);
    eprintln!(
        "{}: load {:.2} s, prompt {} tokens in {:.0} ms, {} tokens at {:.1} tokens/s",
        setup.describe(),
        loaded.as_secs_f64(),
        ids.len(),
        first.as_secs_f64() * 1e3,
        out.len(),
        rest as f64 / (total - first).as_secs_f64().max(1e-9),
    );
    if has("--ids") {
        eprintln!("prompt ids: {ids:?}");
        eprintln!("generated ids: {out:?}");
    }
    Ok(())
}
