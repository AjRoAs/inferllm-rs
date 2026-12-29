//! `inferllm-rs generate -m MODEL -p PROMPT [-n 64] [--temp 0] [--top-k 40]
//! [--top-p 0.95] [--min-p 0.05] [--seed 1] [--cache f16|f32] [--ids] [--no-display-prompt]`
//!
//! MODEL is a GGUF file or the directory of a model of Hugging Face, with its `config.json`,
//! `tokenizer.json` and safetensors, quantized (GPTQ, AWQ, bitsandbytes...) or not.
//!
//! The prompt is read with special tokens, as llama.cpp does: `<|im_start|>` is one token.
//! `-f FILE` reads it from a file.
//!
//! `inferllm-rs chat -m MODEL [--system TEXT] [-p MESSAGE] [--vars JSON] [-n 1024]`: a conversation
//! with the template of the model, one message per line of the input, or only the one of `-p`.
//! `--vars` gives the template variables, such as `{"enable_thinking": false}`.
//!
//! `inferllm-rs serve -m MODEL [--host 127.0.0.1] [--port 8080] [--parallel 4] [-c 8192]
//! [--api-key KEY] [--cache f16|f32]`: OpenAI's `/v1/chat/completions` and `/v1/completions`, only
//! for this machine unless `--host` says otherwise. `-c` is for each text. The key can come in
//! `INFERLLM_API_KEY`, which other users of the machine do not see.
//!
//! `inferllm-rs template -m MODEL|--template FILE --messages FILE.json [--vars JSON]
//! [--no-generation-prompt]`: the text that the template makes of a list of messages.
//!
//! Longer contexts: `--rope-scaling none|linear|yarn|ntk --rope-scale FACTOR [--rope-orig-ctx N]`
//! in place of what the file says. `ntk` stretches as much as `-c N` positions need, by default the
//! prompt and `-n`.
//!
//! `inferllm-rs tokenize -m MODEL -p TEXT`
//!
//! `inferllm-rs margin|logprobs -m MODEL -p PROMPT --ref TEXT|--ref-ids "ID ID..."`: where the greedy
//! choice leaves a text that another program wrote and by how much, or the most likely tokens at each
//! position of it.
//!
//! `inferllm-rs bench -m MODEL [-p 512] [-n 128] [-r 3] [--parallel 16] [--cache f16|f32]`: tokens
//! per second reading a prompt of `-p` tokens and generating `-n`, as `llama-bench` measures them.
//! `--parallel` also generates that many texts at once.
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
//!
//! `--device cuda:0+cpu` puts on the CPU the layers that the GPU has no memory for.

mod bench;

use forja::calibrate::{Gptq, Groups, Order};
use forja::io::Recipe;
use forja::{DType, Setup};
use inferllm_rs::quantize::{Method, quantize};
use inferllm_rs::{
    Chat, Model, RopeScaling, Sampler, Source, Template, TextStream, Tokenizer, generate,
    generate_speculative, server, text,
};
use std::io::{BufRead, IsTerminal, Write};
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
    reference: &[u32],
) -> Result<(), Box<dyn std::error::Error>> {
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
    prompt: &[u32],
    reference: &[u32],
    k: usize,
) {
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

/// Prints tokens as they come.
#[derive(Default)]
struct Printer(TextStream);

impl Printer {
    fn push(&mut self, bytes: &[u8]) {
        print!("{}", self.0.push(bytes));
        let _ = std::io::stdout().flush();
    }

    fn end(&mut self) {
        println!("{}", self.0.finish());
    }
}

/// Answers each line of the input, or only `first`.
fn chat(
    chat: &mut Chat,
    tokenizer: &Tokenizer,
    sampler: &mut Sampler,
    max: usize,
    first: Option<String>,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut turn = |text: &str| {
        let (start, mut first) = (Instant::now(), None);
        let mut printer = Printer::default();
        let turn = chat.send(text, sampler, max, |id| {
            first.get_or_insert_with(|| start.elapsed());
            printer.push(&tokenizer.bytes(id, false));
        })?;
        printer.end();
        let total = start.elapsed();
        let first = first.unwrap_or(total);
        eprintln!(
            "[{} prompt tokens, {} read in {:.0} ms, {} tokens at {:.1} tokens/s]",
            turn.prompt,
            turn.read,
            first.as_secs_f64() * 1e3,
            turn.tokens,
            turn.tokens.saturating_sub(1) as f64 / (total - first).as_secs_f64().max(1e-9)
        );
        forja::Result::Ok(())
    };
    if let Some(text) = first {
        return Ok(turn(&text)?);
    }
    let person = std::io::stdin().is_terminal();
    let ask = || {
        if person {
            eprint!("> ");
        }
    };
    ask();
    for line in std::io::stdin().lock().lines() {
        let line = line?;
        if !line.trim().is_empty() {
            match turn(&line) {
                Err(e) if person => eprintln!("error: {e}"),
                other => other?,
            }
        }
        ask();
    }
    Ok(())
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
    let vars = match flag(&["--vars"]) {
        Some(text) => serde_json::from_str(&text).map_err(|e| format!("--vars: {e}"))?,
        None => serde_json::Map::new(),
    };
    if command == "template" {
        let template = match flag(&["--template"]) {
            Some(file) => Template::new(&std::fs::read_to_string(file)?, Vec::new())?,
            None => {
                let path = flag(&["-m", "--model"]).ok_or("missing -m or --template")?;
                Source::open(&path, &setup)?.template()?
            }
        };
        let file = flag(&["--messages"]).ok_or("missing --messages FILE.json")?;
        let messages = serde_json::from_str(&std::fs::read_to_string(file)?)?;
        let answer = !has("--no-generation-prompt");
        print!("{}", template.render(&messages, &vars, answer)?);
        return Ok(());
    }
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
            parallel: num(&["--parallel"], 0.0)? as usize,
            cache,
        };
        println!("{}", setup.describe());
        let model = source.place(&setup, options.prompt.max(options.tokens), cache)?.load()?;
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
        if calibrates {
            source.calibrates()?;
        }
        let source = source.place(&setup, size, None)?;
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
    if command == "serve" {
        let (tokenizer, template) = (source.tokenizer()?, source.template());
        if let Err(e) = &template {
            eprintln!("only /v1/completions: {e}");
        }
        let parallel = num(&["--parallel"], 4.0)?.max(1.0) as usize;
        let context = num(&["-c"], 8192.0)? as usize;
        let name = std::path::Path::new(&path).file_name().map(|n| n.to_string_lossy().into_owned());
        let options = server::Options {
            name: name.map_or("model".into(), |n| n.trim_end_matches(".gguf").to_string()),
            parallel,
            context,
            cache,
            key: flag(&["--api-key"]).or_else(|| std::env::var("INFERLLM_API_KEY").ok()),
        };
        let host = flag(&["--host"]).unwrap_or("127.0.0.1".into());
        let listener = std::net::TcpListener::bind((host.as_str(), num(&["--port"], 8080.0)? as u16))?;
        let address = listener.local_addr()?;
        let model = source.place(&setup, parallel * context, cache)?.load()?;
        if !address.ip().is_loopback() && options.key.is_none() {
            eprintln!("warning: anyone who reaches {address} can use the model: see --api-key");
        }
        eprintln!("{}, {parallel} texts at once: http://{address}/v1", setup.describe());
        setup.run(|| server::serve(&listener, &model, &tokenizer, template.as_ref().ok(), &options))?;
        return Ok(());
    }
    let given = match flag(&["-f", "--file"]) {
        Some(file) => Some(std::fs::read_to_string(file)?),
        None => flag(&["-p", "--prompt"]),
    };
    let prompt = match &given {
        None if command == "chat" => "",
        None => return Err("missing -p PROMPT or -f FILE".into()),
        Some(text) => text,
    };
    let tokenizer = source.tokenizer()?;
    let ids = tokenizer.encode(prompt, true);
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
        "generate" | "chat" | "margin" | "logprobs" => {}
        _ => {
            return Err(
                "usage: inferllm-rs generate|chat|serve|template|tokenize|margin|logprobs|bench|convert|perplexity|imatrix|gptq|awq -m MODEL ...".into(),
            );
        }
    }
    let n = num(&["-n"], if command == "chat" { 1024.0 } else { 64.0 })? as usize;
    let mut sampler = Sampler::new(
        num(&["--temp"], 0.0)? as f32,
        num(&["--top-k"], 40.0)? as usize,
        num(&["--top-p"], 0.95)? as f32,
        num(&["--min-p"], 0.05)? as f32,
        num(&["--seed"], 1.0)? as u64,
    );

    let reference: Option<Vec<u32>> = match flag(&["--ref-ids"]) {
        Some(ids) => Some(ids.split_whitespace().map(str::parse).collect::<Result<_, _>>()?),
        None => flag(&["--ref"]).map(|text| tokenizer.encode_raw(&text, false)),
    };
    let after = reference.as_ref().map_or(n, Vec::len);
    let context = num(&["-c"], 0.0)? as usize;
    let t0 = Instant::now();
    let source = source.place(&setup, context.max(ids.len() + after), cache)?;
    let mut model = source.load()?;
    let loaded = t0.elapsed();
    let factor = num(&["--rope-scale"], 1.0)? as f32;
    let trained = flag(&["--rope-orig-ctx"]).map(|v| v.parse()).transpose()?;
    if !(factor.is_finite() && factor >= 1.0) || trained == Some(0) {
        return Err("--rope-scale must be 1 or more, and --rope-orig-ctx positive".into());
    }
    let length = num(&["-c"], (ids.len() + n) as f64)? as usize;
    if let Some(kind) = flag(&["--rope-scaling"]) {
        model.config.scale_rope(match kind.as_str() {
            "none" => RopeScaling::None,
            "linear" => RopeScaling::Linear(factor),
            "yarn" => RopeScaling::Yarn { factor, trained },
            "ntk" => RopeScaling::Ntk {
                factor,
                trained,
                length,
            },
            other => return Err(format!("rope scaling {other}").into()),
        });
        let trained = trained.unwrap_or(model.config.context);
        model.config.context = model.config.context.max((trained as f32 * factor) as usize);
    }
    let model = model;
    let mut session = model.session(cache);
    if command == "margin" {
        let ids_after = reference.ok_or("margin needs --ref TEXT or --ref-ids \"ID ID\", the reference continuation")?;
        return setup.run(|| margin(&model, &mut session, &tokenizer, &ids, &ids_after));
    }
    if command == "logprobs" {
        let k = num(&["-k"], 10.0)? as usize;
        setup.run(|| logprobs(&model, &mut session, &ids, &reference.unwrap_or_default(), k));
        return Ok(());
    }
    if command == "chat" {
        let template = source.template()?;
        let mut talk = Chat::new(&model, &tokenizer, &template, session);
        talk.vars = vars;
        if let Some(system) = flag(&["--system"]) {
            talk.push("system", &system);
        }
        return setup.run(|| chat(&mut talk, &tokenizer, &mut sampler, n, given));
    }
    session.reserve(ids.len() + n);
    if !has("--no-display-prompt") {
        print!("{prompt}");
        std::io::stdout().flush()?;
    }
    let mut printer = Printer::default();
    let mut first = None;
    let t1 = Instant::now();
    let (out, spec_stats) = if let Some(draft_path) = flag(&["--draft"]) {
        let lookahead = num(&["--draft-tokens"], 4.0)?.max(1.0) as usize;
        let draft_source = Source::open(&draft_path, &setup)?
            .place(&setup, context.max(ids.len() + n + lookahead), cache)?;
        let draft = draft_source.load()?;
        let mut draft_session = draft.session(cache);
        draft_session.reserve(ids.len() + n + lookahead);
        let (out, stats) = setup.run(|| {
            generate_speculative(
                &model,
                &mut session,
                &draft,
                &mut draft_session,
                &tokenizer,
                &mut sampler,
                &ids,
                n,
                lookahead,
                |id| {
                    first.get_or_insert_with(|| t1.elapsed());
                    printer.push(&tokenizer.bytes(id, false));
                },
            )
        })?;
        (out, Some(stats))
    } else {
        let out = setup.run(|| {
            generate(&model, &mut session, &tokenizer, &mut sampler, &ids, n, |id| {
                first.get_or_insert_with(|| t1.elapsed());
                printer.push(&tokenizer.bytes(id, false));
            })
        });
        (out, None)
    };
    printer.end();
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
    if let Some(stats) = spec_stats {
        eprintln!(
            "speculative: {}/{} accepted ({:.1}%), {} target steps",
            stats.accepted,
            stats.drafted,
            stats.acceptance_rate() * 100.0,
            stats.target_steps,
        );
    }
    if has("--ids") {
        eprintln!("prompt ids: {ids:?}");
        eprintln!("generated ids: {out:?}");
    }
    Ok(())
}
