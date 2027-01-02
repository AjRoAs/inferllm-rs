//! `inferllm-rs generate -m MODEL -p PROMPT [-n 64] [--temp 0] [--top-k 40]
//! [--top-p 0.95] [--min-p 0.05] [--seed 1] [--cache f32|f16|q8_0] [--ids] [--no-display-prompt]`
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
//! `inferllm-rs serve -m MODEL|--models-dir DIR [--host 127.0.0.1] [--port 8080] [--parallel 4]
//! [-c 8192] [--api-key KEY] [--cache f32|f16|q8_0] [--no-webui]`: a page to talk with the model and to
//! choose, download and delete those of the directory, OpenAI's `/v1/chat/completions` and `/v1/completions`, and the
//! API of llama.cpp's server (`/completion`, `/infill`, `/tokenize`, `/props`...), only for this
//! machine unless `--host` says otherwise. `-c` is for each text. The key can come in
//! `INFERLLM_API_KEY`, which other users of the machine do not see. `docs/API.md` describes it all.
//!
//! `completion`, `cli` and `server` are `generate`, `chat` and `serve` with the defaults of
//! `llama-completion`, `llama-cli` and `llama-server`, whose options every command takes: see [`args`]
//! and `docs/CLI.md`.
//!
//! `inferllm-rs template -m MODEL|--template FILE --messages FILE.json [--vars JSON]
//! [--no-generation-prompt]`: the text that the template makes of a list of messages.
//!
//! Longer contexts: `--rope-scaling none|linear|yarn|ntk --rope-scale FACTOR [--rope-orig-ctx N]`
//! in place of what the file says. `ntk` stretches as much as `-c N` positions need, by default the
//! prompt and `-n`.
//!
//! `--loops N`: how many times the layers that repeat run, for a model that has them (`dory2`). More
//! is slower, and in general better.
//!
//! `inferllm-rs tokenize -m MODEL -p TEXT`
//!
//! `inferllm-rs margin|logprobs -m MODEL -p PROMPT --ref TEXT|--ref-ids "ID ID..."`: where the greedy
//! choice leaves a text that another program wrote and by how much, or the most likely tokens at each
//! position of it.
//!
//! `inferllm-rs bench -m MODEL [-p 512] [-n 128] [-r 3] [--parallel 16] [--cache f32|f16|q8_0]`: tokens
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
//! `inferllm-rs embed -m MODEL -p TEXT|-f LINES.txt [--pooling mean|cls|last|none] [--embd-normalize 2]`: the vector of the
//! text, or of each line of the file, as a list of JSON in a line. With `none`, one list for each token.
//!
//! `inferllm-rs rerank -m MODEL -p QUESTION -f LINES.txt`: the lines that answer the question best, with their scores.
//!
//! `inferllm-rs classify -m MODEL -p TEXT` or `-f LINES.txt`: how likely the text, or each line, is of each class of a model
//! that tells them apart, as a list of JSON in a line, the first the most likely. With both, each line is read after the text.
//!
//! `inferllm-rs decide -m MODEL -f REQUEST.json [--chat-template TEXT]`: the answers to the questions of a request of Jev
//! about a state, with their probabilities and without writing text. Any model that writes in order does: see
//! [`inferllm_decide`].
//!
//! `inferllm-rs translate --from es --to en TEXT`: translates without a connection. It has its own options,
//! which `inferllm-rs translate --help` lists.
//!
//! `-m` takes a GGUF file or a directory of Hugging Face. All the others take forja's options, `--device`,
//! `--dtype`, `--quant` and `--imatrix`: see [`forja::Setup`].
//!
//! `-hf OWNER/NAME[:QUANTIZATION]` in place of `-m` downloads a GGUF file from Hugging Face the first time, and `-hfd`
//! in place of `--draft`. `--spec-type ngram-simple` guesses tokens without one, from what the text already says.
//!
//! `--lora FILE,...` and `--lora-scaled FILE:STRENGTH,...` add LoRA adapters: GGUF files for a GGUF model, and
//! directories of PEFT for one of Hugging Face. With `--lora-dir DIR`, `serve` also loads those of a directory while it
//! runs. `convert` writes the model with them inside.
//!
//! `--device cuda:0+cpu` puts on the CPU the layers that the GPU has no memory for.

mod args;
mod bench;

use args::{Args, unescape};
use forja::calibrate::{Gptq, Groups, Order};
use forja::io::Recipe;
use forja::{DType, Setup};
use inferllm_rs::batch::{Batch, Event, Request, can_draft, goes_back};
use inferllm_rs::diffusion::{self, diffuse};
use inferllm_rs::quantize::{Method, quantize};
use inferllm_rs::server::{REASONING_FORMATS, Wish};
use inferllm_rs::{
    Chat, Grammar, Model, Passage, RopeScaling, Sampler, Source, Template, TextStream, Thinking, Tokenizer, generate_until,
    normalize, sample, server, text,
};
use serde_json::{Map, Value as Json};
use std::io::{BufRead, IsTerminal, Write};
use std::time::Instant;

const COMMANDS: [&str; 17] = [
    "generate", "chat", "serve", "template", "tokenize", "margin", "logprobs", "bench", "convert", "perplexity",
    "imatrix", "gptq", "awq", "embed", "rerank", "classify", "decide",
];
const USAGE: &str = "usage: inferllm-rs \
    generate|chat|serve|template|tokenize|margin|logprobs|bench|convert|perplexity|imatrix|gptq|awq|embed|rerank|classify|decide -m MODEL ...\n\
    or completion|cli|server, the same as the first three with the defaults of llama.cpp\n\
    or translate --from es --to en TEXT, with its own options: see translate --help";

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

/// `embed`, `rerank` and `classify`.
fn read(args: &Args, setup: &Setup, source: Source) -> Result<(), Box<dyn std::error::Error>> {
    let file = args.get("-f").map(std::fs::read_to_string).transpose()?;
    let lines = || file.iter().flat_map(|text| text.lines()).filter(|line| !line.trim().is_empty());
    let tokenizer = source.tokenizer()?;
    let (ranks, classifies) = (args.command == "rerank", args.command == "classify");
    let pairs = source.pairs().map(str::to_string);
    let texts: Vec<Passage> = match (args.get("-p"), &file) {
        (Some(question), Some(_)) if ranks || classifies => lines().map(|line| tokenizer.pair(question, line, pairs.as_deref())).collect(),
        _ if ranks => return Err("rerank needs -p QUESTION and -f LINES.txt".into()),
        (Some(text), None) => vec![tokenizer.passage(text)],
        (None, Some(_)) => lines().map(|line| tokenizer.passage(line)).collect(),
        _ => return Err(format!("{} needs -p TEXT or -f LINES.txt", args.command).into()),
    };
    let norm = args.number("--embd-normalize")?.unwrap_or(2);
    let given = args.get("--pooling").map(str::parse).transpose()?;
    let room = texts.iter().map(|t| t.tokens.len()).max().unwrap_or(0);
    let model = source.place(setup, room, None)?.load()?;
    if ranks {
        let scores = setup.run(|| model.scores(&texts))?;
        let mut all: Vec<(f32, &str)> = scores.into_iter().zip(lines()).collect();
        all.sort_by(|a, b| b.0.total_cmp(&a.0));
        all.iter().for_each(|(score, line)| println!("{score:.6}\t{line}"));
        return Ok(());
    }
    if classifies {
        for each in setup.run(|| model.classes_of(&texts))? {
            let mut all: Vec<(&String, f32)> = model.classes().iter().zip(each).collect();
            all.sort_by(|a, b| b.1.total_cmp(&a.1));
            println!("{}", serde_json::to_string(&all)?);
        }
        return Ok(());
    }
    let pooling = given.or(model.config.pooling).ok_or("the model does not say what the vector of a text is made of: see --pooling")?;
    for vector in setup.run(|| model.vectors(&texts, pooling))? {
        let size = vector.shape()[1];
        for row in vector.to_vec().chunks_mut(size) {
            normalize(row, norm);
            println!("{}", serde_json::to_string(row)?);
        }
    }
    Ok(())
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
        let mut printer = Printer(TextStream::new(chat.stops.clone()));
        let turn = chat.send(text, sampler, max, |id| {
            first.get_or_insert_with(|| start.elapsed());
            printer.push(&tokenizer.bytes(id, tokenizer.has_channels()));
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

/// Where DRY stops looking for repetitions, if the options say it. `none` is nowhere.
fn breakers(args: &Args) -> Option<Vec<String>> {
    let given: Vec<_> = args.each("--dry-sequence-breaker").collect();
    (!given.is_empty()).then(|| given.into_iter().filter(|b| *b != "none").map(unescape).collect())
}

/// How a model that writes by diffusion does it, and nothing if no option says anything of it.
fn diffusion(args: &Args) -> Result<Option<diffusion::Options>, Box<dyn std::error::Error>> {
    use diffusion::Order;
    let options = diffusion::Options {
        steps: args.number("--diffusion-steps")?,
        // llama.cpp writes "without it" as 0.
        block: args.number("--diffusion-block-length")?.filter(|&n| n > 0),
        eps: args.number("--diffusion-eps")?.filter(|&eps| eps != 0.0),
        order_temperature: args.number("--diffusion-alg-temp")?.unwrap_or(0.0),
        guidance: args.number("--diffusion-cfg-scale")?.unwrap_or(0.0),
        // The numbers are llama.cpp's.
        order: match args.get("--diffusion-algorithm") {
            None | Some("confidence" | "4") => Order::Confidence,
            Some("entropy" | "1") => Order::Entropy,
            Some("margin" | "2") => Order::Margin,
            Some("random" | "3") => Order::Random,
            Some("independent" | "0") => Order::Independent,
            Some(other) => return Err(format!("--diffusion-algorithm {other}: confidence, entropy, margin, random or independent").into()),
        },
    };
    options.check()?;
    Ok(Some(options).filter(|o| *o != diffusion::Options::default()))
}

/// The sampler that the options ask for. Greedy without them, and as llama.cpp's for its commands.
fn sampler(args: &Args, tokenizer: &Tokenizer) -> Result<Sampler, Box<dyn std::error::Error>> {
    let seed = match args.number::<i64>("--seed")? {
        None if !args.llama => 1,
        // The two ways that llama.cpp has to ask for any.
        None | Some(-1 | 0xffff_ffff) => sample::random_seed(),
        Some(seed) => seed as u64,
    };
    let mut sampler = Sampler::new(
        args.number("--temp")?.unwrap_or(if args.llama { 0.8 } else { 0.0 }),
        args.number::<i64>("--top-k")?.unwrap_or(40).max(0) as usize,
        args.number("--top-p")?.unwrap_or(0.95),
        args.number("--min-p")?.unwrap_or(0.05),
        seed,
    );
    sampler.presence_penalty = args.number("--presence-penalty")?.unwrap_or(0.0);
    sampler.frequency_penalty = args.number("--frequency-penalty")?.unwrap_or(0.0);
    sampler.repeat_penalty = args.number("--repeat-penalty")?.unwrap_or(1.0);
    if sampler.repeat_penalty.is_nan() || sampler.repeat_penalty <= 0.0 {
        return Err("--repeat-penalty must be over 0".into());
    }
    let last = args.number::<i64>("--repeat-last-n")?;
    let penalizes = ["--presence-penalty", "--frequency-penalty"].iter().any(|name| args.has(name));
    if last.is_some() || args.has("--repeat-penalty") || (args.llama && penalizes) {
        // -1 is the whole text.
        sampler.last = Some(usize::try_from(last.unwrap_or(64)).unwrap_or(usize::MAX));
    }
    for bias in args.each("--logit-bias") {
        // `15043+1` or `15043-1`.
        let parts = bias.find(['+', '-']).map(|at| bias.split_at(at));
        let parts = parts.and_then(|(id, bias)| Some((id.parse::<u32>().ok()?, bias.parse::<f32>().ok()?)));
        let Some((id, bias)) = parts.filter(|&(id, _)| (id as usize) < tokenizer.vocab_size()) else {
            return Err(format!("--logit-bias {bias}: write TOKEN+BIAS or TOKEN-BIAS").into());
        };
        *sampler.logit_bias.entry(id).or_insert(0.0) += bias;
    }
    if args.has("--ignore-eos") {
        sampler.logit_bias.extend(tokenizer.ends().map(|id| (id, f32::NEG_INFINITY)));
    }
    for (name, option) in sample::NUMBERS {
        if let Some(value) = args.number(option)? {
            sampler.set(name, value).map_err(|e| format!("{option}: {e}"))?;
        }
    }
    let breakers = breakers(args).unwrap_or_else(|| sample::BREAKERS.map(String::from).to_vec());
    sampler.set_breakers(tokenizer, &breakers)?;
    if let Some(names) = args.get("--samplers") {
        sampler.order(&names.split(';').collect::<Vec<_>>())?;
    }
    match args.number::<i64>("--reasoning-budget")? {
        None | Some(-1) => {}
        Some(n) => {
            let budget = usize::try_from(n).map_err(|_| "--reasoning-budget must be from -1 on")?;
            sampler.thinking = Some(Thinking::new(tokenizer, budget, args.get("--reasoning-budget-message").unwrap_or("")));
        }
    }
    Ok(sampler)
}

/// What the text has to follow.
fn grammar(args: &Args, tokenizer: &Tokenizer) -> Result<Option<Grammar>, Box<dyn std::error::Error>> {
    let gbnf = args.text("--grammar", "--grammar-file")?;
    let schema = args.text("--json-schema", "--json-schema-file")?;
    Ok(match (gbnf, schema) {
        (None, None) => None,
        (Some(text), None) => Some(Grammar::gbnf_of(&text, tokenizer)?),
        (None, Some(text)) => {
            let schema: Json = serde_json::from_str(&text).map_err(|e| format!("--json-schema: {e}"))?;
            // For llama.cpp, any object.
            let empty = schema.as_object().is_some_and(Map::is_empty);
            Some(if empty { Grammar::json_object() } else { Grammar::json_schema(&schema)? })
        }
        (Some(_), Some(_)) => return Err("--grammar and --json-schema cannot go together".into()),
    })
}

/// The texts that end an answer.
fn stops(args: &Args, escape: bool) -> Vec<String> {
    let all = args.each("--reverse-prompt").filter(|s| !s.is_empty());
    all.map(|s| if escape { unescape(s) } else { s.into() }).collect()
}

/// What the server does with the requests that do not say it, by the names of their options.
fn defaults(args: &Args, vars: Map<String, Json>) -> Result<Map<String, Json>, Box<dyn std::error::Error>> {
    let mut out = Map::new();
    for (option, name) in [
        ("--temp", "temperature"),
        ("--top-p", "top_p"),
        ("--min-p", "min_p"),
        ("--repeat-penalty", "repeat_penalty"),
        ("--presence-penalty", "presence_penalty"),
        ("--frequency-penalty", "frequency_penalty"),
    ] {
        out.extend(args.number::<f64>(option)?.map(|v| (name.to_string(), v.into())));
    }
    for (option, name) in
        [
        ("--seed", "seed"),
        ("-n", "n_predict"),
        ("--repeat-last-n", "repeat_last_n"),
        ("--top-k", "top_k"),
        ("--reasoning-budget", "reasoning_budget_tokens"),
        ("--cache-reuse", "n_cache_reuse"),
    ]
    {
        let value = args.number::<i64>(option)?.map(|v| match name {
            "top_k" | "n_cache_reuse" => v.max(0),
            // Every negative one is "no limit", and the two ways of asking for any seed are one.
            "n_predict" => v.max(-1),
            "seed" if v == 0xffff_ffff => -1,
            _ => v,
        });
        out.extend(value.map(|v| (name.to_string(), v.into())));
    }
    for (name, option) in sample::NUMBERS {
        out.extend(args.number::<f64>(option)?.map(|v| (name.to_string(), v.into())));
    }
    out.extend(breakers(args).map(|all| ("dry_sequence_breakers".to_string(), all.into())));
    if let Some(names) = args.get("--samplers") {
        out.insert("samplers".into(), names.split(';').collect());
    }
    if let Some(text) = args.get("--reasoning-budget-message") {
        out.insert("reasoning_budget_message".into(), text.into());
    }
    if let Some(name) = args.get("--reasoning-format") {
        if !REASONING_FORMATS.contains(&name) {
            return Err(format!("--reasoning-format must be one of {}", REASONING_FORMATS.join(", ")).into());
        }
        out.insert("reasoning_format".into(), name.into());
    }
    let stops = stops(args, args.llama);
    if !stops.is_empty() {
        out.insert("stop".into(), stops.into());
    }
    if !vars.is_empty() {
        out.insert("chat_template_kwargs".into(), vars.into());
    }
    Ok(out)
}

/// The token of a user of Hugging Face, if there is one.
fn hub_token(args: &Args) -> Option<String> {
    let token = args.get("-hft").map(str::to_string).or_else(|| std::env::var("HF_TOKEN").ok())?;
    Some(token.trim().to_string()).filter(|token| !token.is_empty())
}

fn serve(
    args: &Args,
    cache: Option<DType>,
    vars: Map<String, Json>,
    template: Option<String>,
    loops: Option<usize>,
) -> Result<(), Box<dyn std::error::Error>> {
    let models = args.get("--models-dir").map(std::path::PathBuf::from);
    if let Some(dir) = models.as_ref().filter(|dir| !dir.is_dir()) {
        return Err(format!("--models-dir {}: there is no such directory", dir.display()).into());
    }
    let loras = args.get("--lora-dir").map(std::path::PathBuf::from);
    if let Some(dir) = loras.as_ref().filter(|dir| !dir.is_dir()) {
        return Err(format!("--lora-dir {}: there is no such directory", dir.display()).into());
    }
    if models.is_none() && args.has("--models-autoload") {
        return Err("--models-autoload needs --models-dir DIR".into());
    }
    let own = ["--alias", "--pooling", "--loops", "--template", "--chat-template", "--lora", "--lora-scaled", "--draft"].into_iter().find(|name| args.has(name));
    let first = match (args.get("-m"), own) {
        (Some(path), _) => {
            let (name, loras) = (args.get("--alias").map(str::to_string), args.loras()?);
            let draft = args.get("--draft").map(Into::into);
            let pooling = args.get("--pooling").map(str::parse).transpose()?;
            Some(Wish { pooling, path: path.into(), name, loops, template, loras, draft, ..Wish::default() })
        }
        (None, _) if models.is_none() => return Err("missing -m MODEL or -hf OWNER/NAME, or --models-dir DIR to choose one later".into()),
        (None, Some(name)) => return Err(format!("{name} is for the model of -m").into()),
        (None, None) => None,
    };
    let options = server::Options {
        setup: args.setup(|| forja::Device::best().id())?,
        models,
        loras,
        hub_token: hub_token(args),
        autoload: args.has("--models-autoload"),
        models_max: match args.number::<usize>("--models-max")? {
            Some(0) => return Err("--models-max must be from 1 on".into()),
            max => max.unwrap_or(1),
        },
        page: !args.has("--no-webui"),
        // llama.cpp writes "choose for me" as -1.
        parallel: args.number::<i64>("--parallel")?.filter(|&n| n != -1).unwrap_or(4).max(1) as usize,
        draft_tokens: args.number("--draft-tokens")?.unwrap_or(4),
        diffusion: diffusion(args)?.unwrap_or_default(),
        draft_least: args.number("--draft-p-min")?.unwrap_or(0.0),
        ngram: args.ngram()?,
        // In MiB, and -1 is without limit.
        park: match args.number::<i64>("--cache-ram")? {
            Some(mib) => usize::try_from(mib).map_or(usize::MAX, |mib| mib.saturating_mul(1 << 20)),
            None => {
                let ram = forja::Device::cpu().free_memory().map_or(u64::MAX, |m| m.total);
                (ram / 4).min(8 << 30) as usize
            }
        },
        disk: args.get("--cache-disk").map(Into::into),
        disk_most: match args.number::<i64>("--cache-disk-max")? {
            Some(mib) => u64::try_from(mib).map_or(u64::MAX, |mib| mib.saturating_mul(1 << 20)),
            None => 10 << 30,
        },
        context: match args.number::<usize>("-c")? {
            None if !args.llama => Some(8192),
            given => given.filter(|&n| n > 0),
        },
        cache,
        experts: args.experts()?,
        keep_layers: args.has("--no-op-offload"),
        copy_experts: args.has("--moe-copies"),
        key: args
            .text("--api-key", "--api-key-file")?
            .map(|key| key.trim().to_string())
            .or_else(|| ["INFERLLM_API_KEY", "LLAMA_API_KEY"].iter().find_map(|name| std::env::var(name).ok())),
        defaults: defaults(args, vars)?,
    };
    if options.key.as_ref().is_some_and(|key| key.is_empty() || key.contains(char::is_whitespace)) {
        return Err("the API key must be one, without spaces".into());
    }
    let host = args.get("--host").unwrap_or("127.0.0.1");
    let listener = std::net::TcpListener::bind((host, args.number::<u16>("--port")?.unwrap_or(8080)))?;
    let address = listener.local_addr()?;
    let first = first.map(|wish| options.load(&wish)).transpose()?;
    if !address.ip().is_loopback() && options.key.is_none() {
        eprintln!("warning: anyone who reaches {address} can use the model: see --api-key");
    }
    let about = first.as_ref().map_or("no model yet", |l| l.describe());
    let page = if options.page { "" } else { "/v1" };
    eprintln!("{about}, {} texts at once: http://{address}{page}", options.parallel);
    Ok(server::serve(&listener, &options, first)?)
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let all: Vec<String> = std::env::args().skip(1).collect();
    if all.first().is_some_and(|a| a == "--version") {
        println!("inferllm-rs {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }
    // Its options are not those of the others: `-t` is `--to`, `-f` is `--from`.
    if all.first().is_some_and(|a| a == "translate") {
        return inferllm_translate::cli::run(all[1..].to_vec());
    }
    // Alone or after the command.
    if all.is_empty() || all.iter().take(2).any(|a| matches!(a.as_str(), "-h" | "--help" | "help")) {
        println!("{USAGE}\n\n{}\ndocs/CLI.md has every option, and the names that llama.cpp gives them.", Setup::HELP);
        return Ok(());
    }
    let mut args = Args::parse(all)?;
    if !COMMANDS.contains(&args.command.as_str()) {
        return Err(USAGE.into());
    }
    if args.llama {
        args.variables(std::env::vars_os())?;
    }
    let from_hub = args.get("-hf").map(str::to_string);
    if from_hub.is_some() && args.has("-m") {
        return Err("-m and -hf cannot go together".into());
    }
    let small = args.get("-hfd").map(str::to_string);
    let hub = from_hub.is_some() || small.is_some();
    if from_hub.is_none() && args.has("-hff") || !hub && args.has("--offline") {
        return Err("-hff and --offline are for the model of -hf".into());
    }
    if !hub && args.has("-hft") && !(args.command == "serve" && args.has("--models-dir")) {
        return Err("-hft is for the model of -hf, or for --models-dir".into());
    }
    if small.is_some() && from_hub.is_none() && !args.has("-m") {
        return Err("-hfd is for the model of -m or -hf".into());
    }
    if let Some(threads) = args.number::<i64>("-t")?.filter(|&n| n > 0) {
        // SAFETY: nothing has started another thread yet. The pool of forja reads it when it starts.
        unsafe { std::env::set_var("RAYON_NUM_THREADS", threads.to_string()) };
    }
    let mut setup = Setup::from_args(&mut args.setup(|| forja::Device::best().id())?)?;
    // As in llama.cpp, with -hfd the draft model is a file of its repository.
    for (name, file, option) in [(from_hub, "-hff", "-m"), (small, "--draft", "--draft")] {
        let Some(name) = name else { continue };
        let token = hub_token(&args);
        let path = server::from_hub(&name, args.get(file), token.as_deref(), args.has("--offline"))?;
        args.set_model(option, path.into_os_string().into_string().map_err(|path| format!("{path:?} is not UTF-8"))?);
    }
    if let Some(file) = args.get("--arch") {
        let name = inferllm_rs::load_architecture(file)?;
        eprintln!("warning: nobody has compared the architecture {name} of {file} with a reference: a file that loads can still write bad text");
    }
    let command = args.command.as_str();
    let flag = |name: &str| args.get(name).map(str::to_string);
    let has = |name: &str| args.has(name);
    let vars = match flag("--vars") {
        Some(text) => serde_json::from_str(&text).map_err(|e| format!("--vars: {e}"))?,
        None => serde_json::Map::new(),
    };
    if command == "template" {
        let template = match args.text("--chat-template", "--template")? {
            Some(text) => Template::of(&text, Vec::new())?,
            None => {
                let path = flag("-m").ok_or("missing -m or --template")?;
                Source::open(&path, &setup)?.template()?
            }
        };
        let file = flag("--messages").ok_or("missing --messages FILE.json")?;
        let messages = serde_json::from_str(&std::fs::read_to_string(file)?)?;
        let answer = !has("--no-generation-prompt");
        print!("{}", template.render(&messages, &vars, answer)?);
        return Ok(());
    }
    // The user's template, or the one of the model.
    let own = args.text("--chat-template", "--template")?;
    if let Some(text) = &own {
        // Before a model is read for nothing.
        Template::of(text, Vec::new())?;
    }
    let cache = match args.cache()? {
        "f32" => None,
        "f16" => Some(DType::F16),
        "q8_0" => Some(DType::Q8_0),
        other => return Err(format!("cache type {other}").into()),
    };
    let loops = args.number::<usize>("--loops")?;
    if command == "serve" {
        return serve(&args, cache, vars, own, loops);
    }
    let path = flag("-m").ok_or("missing -m MODEL, a GGUF file or a directory of Hugging Face, or -hf OWNER/NAME")?;
    let num = |name: &str, default: f64| -> Result<f64, Box<dyn std::error::Error>> {
        Ok(args.number(name)?.unwrap_or(default))
    };
    if matches!(command, "gptq" | "awq") && setup.recipe.is_empty() {
        // Half precision weights are read again in every product, and there are many.
        setup.recipe = Recipe::new().float(DType::F32)?;
    }
    let mut source = Source::open_with(&path, &setup, &args.loras()?, command == "convert")?;
    if let Some(loops) = loops {
        source.set_loops(loops)?;
    }
    if let Some(layers) = args.experts()? {
        source.experts_on_cpu(layers);
    }
    if args.has("--no-op-offload") {
        source.keep_layers();
    }
    if args.has("--moe-copies") {
        source.copy_experts();
    }
    let template = |source: &Source| match &own {
        Some(text) => source.template_of(text),
        None => source.template(),
    };
    if command == "convert" {
        let out = flag("-o").ok_or("missing -o OUT.gguf")?;
        let summary = source.weights.summary();
        source.save(&out)?;
        for (storage, (tensors, bytes)) in summary {
            eprintln!("{storage}: {tensors} tensors, {:.1} MiB", bytes as f64 / (1 << 20) as f64);
        }
        return Ok(());
    }
    if matches!(command, "embed" | "rerank" | "classify") {
        return read(&args, &setup, source);
    }
    if command == "decide" {
        let file = flag("-f").ok_or("missing -f REQUEST.json")?;
        let request = inferllm_decide::Request::new(&serde_json::from_str(&std::fs::read_to_string(file)?)?)?;
        let prompts = request.prompts(&source.tokenizer()?, &template(&source)?)?;
        let model = source.place(&setup, prompts.room(), None)?.load()?;
        println!("{:#}", setup.run(|| prompts.answers(&model, None))?);
        return Ok(());
    }
    if command == "bench" {
        let options = bench::Options {
            prompt: num("-p", 512.0)? as usize,
            tokens: num("-n", 128.0)? as usize,
            rounds: num("-r", 3.0)?.max(1.0) as usize,
            parallel: num("--parallel", 0.0)? as usize,
            cache,
        };
        println!("{}", setup.describe());
        let model = source.place(&setup, options.prompt.max(options.tokens), cache)?.load()?;
        model.continues()?;
        setup.run(|| bench::run(&model, &options));
        return Ok(());
    }
    if matches!(command, "perplexity" | "imatrix" | "gptq" | "awq") {
        let file = flag("-f").ok_or("missing -f TEXT.txt")?;
        let text = std::fs::read_to_string(&file)?;
        let size = num("-c", 512.0)? as usize;
        if size < 2 {
            return Err("-c must be 2 or more: it is the size of the chunks".into());
        }
        let calibrates = matches!(command, "gptq" | "awq");
        let default = if calibrates { 128.0 } else { f64::INFINITY };
        // llama.cpp writes "all of them" as -1.
        let most = Some(num("--chunks", default)?).filter(|&n| n >= 0.0).unwrap_or(f64::INFINITY) as usize;
        let chunks = text::chunks(&source.tokenizer()?, &text, size, most)?;
        let (start, count) = (Instant::now(), chunks.len());
        eprintln!("{}, {count} chunks of {size} tokens", setup.describe());
        if calibrates {
            source.calibrates()?;
        }
        let source = source.place(&setup, size, cache.filter(|_| command == "perplexity"))?;
        let mut model = source.load()?;
        model.continues()?;
        let progress = |i: usize, of: usize| {
            eprint!("\r{}/{of}, {:.0} s", i + 1, start.elapsed().as_secs_f64());
        };
        if command == "perplexity" {
            let p = setup.run(|| {
                text::perplexity(&model, &chunks, cache, |i, so_far| {
                    progress(i, count);
                    eprint!(", {so_far:.4}  ");
                })
            });
            eprintln!();
            println!("perplexity: {:.4} +/- {:.4} ({} tokens)", p.value, p.error, p.tokens);
            return Ok(());
        }
        let out = flag("-o").ok_or("missing -o")?;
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
            bits: num("--bits", 4.0)? as usize,
            size: num("--group", 128.0)?.max(0.0) as usize,
            symmetric: if command == "gptq" { !has("--asym") } else { has("--sym") },
        };
        let method = if command == "gptq" {
            let order = match flag("--order").as_deref() {
                None | Some("groups") => Order::Groups,
                Some("energy") => Order::Energy,
                Some("natural") => Order::Natural,
                Some(other) => return Err(format!("--order {other}").into()),
            };
            let damp = num("--damp", 0.05)?;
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
    let mut given = match flag("-f") {
        Some(file) => Some(std::fs::read_to_string(file)?),
        None => flag("-p"),
    };
    if args.llama && has("-f") {
        // An editor's last end of line is not of the text.
        given = given.map(|text| text.strip_suffix('\n').map_or(text.clone(), str::to_string));
    }
    let escape = has("-e") || (args.llama && !has("--no-escape"));
    if escape {
        given = given.map(|text| unescape(&text));
    }
    let prompt = match &given {
        None if command == "chat" => "",
        None => return Err("missing -p PROMPT or -f FILE".into()),
        Some(text) => text,
    };
    let tokenizer = source.tokenizer()?;
    let ids = tokenizer.encode(prompt, true);
    if command == "tokenize" {
        for id in ids {
            println!(
                "{id:>7} -> {:?}",
                String::from_utf8_lossy(&tokenizer.bytes(id, true))
            );
        }
        return Ok(());
    }
    let context = num("-c", 0.0)? as usize;
    let limit = if context > 0 { context } else { source.config()?.context };
    let wanted = match args.number::<i64>("-n")? {
        Some(n) => n,
        None if args.llama => -1,
        None if command == "chat" => 1024,
        None => 64,
    };
    let paints = source.config()?.diffusion.is_some();
    let painted = diffusion(&args)?;
    if painted.is_some() && !paints {
        return Err("the options of --diffusion are for a model that writes by diffusion".into());
    }
    // All of its answer is there from the start.
    let wanted = if paints && (wanted < 0 || !args.has("-n")) { diffusion::LENGTH as i64 } else { wanted };
    let room = limit.saturating_sub(ids.len());
    // Without a number, until the context is full. For llama.cpp, never more than that.
    let n = usize::try_from(wanted).map_or(room, |n| if args.llama { n.min(room) } else { n });
    if room == 0 && (wanted < 0 || args.llama) {
        return Err(format!("the prompt has {} tokens and the context is {limit}", ids.len()).into());
    }
    let mut sampler = sampler(&args, &tokenizer)?;
    let stops = stops(&args, escape);
    let grammar = grammar(&args, &tokenizer)?;
    let reference: Option<Vec<u32>> = match flag("--ref-ids") {
        Some(ids) => Some(ids.split_whitespace().map(str::parse).collect::<Result<_, _>>()?),
        None => flag("--ref").map(|text| tokenizer.encode_raw(&text, false)),
    };
    let after = reference.as_ref().map_or(n, Vec::len);
    let ngram = args.ngram()?;
    let t0 = Instant::now();
    // First, for the large one to see what memory is left.
    let draft = match flag("--draft") {
        Some(path) => {
            let small = Source::open(&path, &setup)?;
            let tokens = small.tokenizer()?;
            Some((small.place(&setup, context.max(ids.len() + n), cache)?.load()?, tokens))
        }
        None => None,
    };
    let source = source.place(&setup, context.max(ids.len() + after), cache)?;
    let mut model = source.load()?;
    let loaded = t0.elapsed();
    let factor = num("--rope-scale", 1.0)? as f32;
    let trained = flag("--rope-orig-ctx").map(|v| v.parse()).transpose()?;
    if !(factor.is_finite() && factor >= 1.0) || trained == Some(0) {
        return Err("--rope-scale must be 1 or more, and --rope-orig-ctx positive".into());
    }
    let length = num("-c", (ids.len() + n) as f64)? as usize;
    if let Some(kind) = flag("--rope-scaling") {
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
    model.writes()?;
    let model = model;
    if let Some((small, tokens)) = &draft {
        can_draft((&model, &tokenizer), (small, tokens))?;
    }
    if ngram.is_some() {
        goes_back(&model)?;
    }
    let mut session = model.session(cache);
    if command == "margin" {
        let ids_after = reference.ok_or("margin needs --ref TEXT or --ref-ids \"ID ID\", the reference continuation")?;
        return setup.run(|| margin(&model, &mut session, &tokenizer, &ids, &ids_after));
    }
    if command == "logprobs" {
        let k = num("-k", 10.0)? as usize;
        setup.run(|| logprobs(&model, &mut session, &ids, &reference.unwrap_or_default(), k));
        return Ok(());
    }
    if command == "chat" {
        let template = template(&source)?;
        let mut talk = Chat::new(&model, &tokenizer, &template, session);
        talk.vars = vars;
        talk.grammar = grammar;
        talk.diffusion = painted.unwrap_or_default();
        talk.stops = stops;
        if let Some(system) = args.text("--system", "--system-file")? {
            talk.push("system", &if escape { unescape(&system) } else { system });
        }
        return setup.run(|| chat(&mut talk, &tokenizer, &mut sampler, n, given));
    }
    // Without a limit, it grows as it is needed.
    let reserved = ids.len() + if wanted < 0 { n.min(4096) } else { n };
    if !has("--no-display-prompt") && model.answers().is_none() {
        print!("{prompt}");
        std::io::stdout().flush()?;
    }
    // One that is a special token has no text.
    let ends: Vec<u32> = stops.iter().filter_map(|s| <[u32; 1]>::try_from(tokenizer.encode_raw(s, true)).ok()).flatten().collect();
    let mut printer = Printer(TextStream::new(stops).alone(model.answers().is_some()));
    let mut first = None;
    let t1 = Instant::now();
    // Steps of the large model, and what it did with the guesses.
    let mut stats = None;
    let out = if draft.is_some() || ngram.is_some() {
        let mut batch = Batch::new(&model, &tokenizer, 1, ids.len() + n, cache);
        batch = match (&draft, ngram) {
            (Some((draft, _)), _) => {
                let most = args.number("--draft-tokens")?.unwrap_or(4).max(1);
                batch.draft(draft, most, args.number("--draft-p-min")?.unwrap_or(0.0))
            }
            (None, Some((n, most))) => batch.repeat(n, most),
            (None, None) => batch,
        };
        if n > 0 {
            let sampler = sampler.clone();
            batch.submit(Request { prompt: ids.clone(), max: n, sampler, ignore_end: false, grammar, strengths: None, mark: None })?;
        }
        let (mut out, mut steps, mut drafted, mut accepted) = (Vec::new(), 0, 0, 0);
        let mut ended = false;
        while !ended && !batch.is_idle() {
            for (_, event) in setup.run(|| forja::no_grad(|| batch.step())) {
                match event {
                    // Guesses that were right after the end.
                    Event::Token(_) if ended => {}
                    Event::Token(id) => {
                        first.get_or_insert_with(|| t1.elapsed());
                        printer.push(&tokenizer.bytes(id, false));
                        out.push(id);
                        ended = printer.0.stopped() || ends.contains(&id);
                    }
                    Event::Failed(e) => return Err(e.into()),
                    _ => {}
                }
            }
            steps += 1;
            drafted += batch.last().drafted;
            accepted += batch.last().accepted;
        }
        stats = Some((steps, drafted, accepted));
        out
    } else {
        let each = |id| {
            first.get_or_insert_with(|| t1.elapsed());
            printer.push(&tokenizer.bytes(id, false));
            !printer.0.stopped() && !ends.contains(&id)
        };
        if let Some(how) = model.config.diffusion {
            diffusion::check(how, &sampler, grammar.is_some(), &ids)?;
            setup.run(|| diffuse(&model, &tokenizer, &sampler, &ids, n, &painted.unwrap_or_default(), each))?
        } else {
            session.reserve(reserved);
            setup.run(|| generate_until(&model, &mut session, &tokenizer, &mut sampler, grammar.as_ref(), &ids, 0, n, each))?
        }
    };
    // As llama.cpp, which writes it.
    print!("{}", printer.0.word().unwrap_or_default());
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
    if let Some((steps, drafted, accepted)) = stats {
        let rate = accepted as f64 / f64::max(drafted as f64, 1.0) * 100.0;
        eprintln!("speculative: {accepted}/{drafted} accepted ({rate:.1}%), {steps} target steps");
    }
    if has("--ids") {
        eprintln!("prompt ids: {ids:?}");
        eprintln!("generated ids: {out:?}");
    }
    Ok(())
}
