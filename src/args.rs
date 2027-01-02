//! The options of the command line. Those of llama.cpp are other names of the ones here, so the rest
//! of the program knows only one name of each. An option that a command does not use is an error:
//! ignoring it would give another text without saying so.

use std::collections::BTreeSet;
use std::ffi::OsString;

use inferllm_rs::Lora;

type Error = Box<dyn std::error::Error>;

/// Commands that write text, those that measure one, and those that load a model.
const WRITE: &[&str] = &["generate", "chat"];
const TALK: &[&str] = &["generate", "chat", "serve"];
const READ: &[&str] = &["perplexity", "imatrix", "gptq", "awq"];
const TEXT: &[&str] = &["generate", "chat", "margin", "logprobs"];
const RUN: &[&str] =
    &["generate", "chat", "serve", "margin", "logprobs", "bench", "perplexity", "imatrix", "gptq", "awq"];
/// Not `gptq` and `awq`, which copy the tensors that they do not quantize from the files.
const ADAPT: &[&str] =
    &["generate", "chat", "serve", "embed", "rerank", "classify", "decide", "margin", "logprobs", "bench", "perplexity", "imatrix", "convert"];
/// Those that take a GGUF file, which is what `-hf` downloads.
const HUB: &[&str] = &[
    "generate", "chat", "serve", "margin", "logprobs", "bench", "perplexity", "imatrix", "convert", "tokenize", "template",
    "embed", "rerank", "classify", "decide",
];
const ALL: &[&str] = &[];

struct Opt {
    /// The name in this program, and the others.
    names: &'static [&'static str],
    /// Whether a value follows.
    value: bool,
    /// Where it is used, [`ALL`] for everywhere.
    commands: &'static [&'static str],
}

const fn with(names: &'static [&'static str], commands: &'static [&'static str]) -> Opt {
    Opt { names, value: true, commands }
}

const fn flag(names: &'static [&'static str], commands: &'static [&'static str]) -> Opt {
    Opt { names, value: false, commands }
}

const OPTIONS: &[Opt] = &[
    with(&["-m", "--model"], ALL),
    with(&["--arch"], ALL),
    with(&["-hf", "--hf-repo", "-hfr"], HUB),
    with(&["-hff", "--hf-file"], HUB),
    with(&["-hft", "--hf-token"], HUB),
    flag(&["--offline"], HUB),
    with(&["--device", "-dev"], ALL),
    with(&["-ngl", "--gpu-layers", "--n-gpu-layers"], ALL),
    flag(&["--cpu-moe", "-cmoe"], RUN),
    with(&["--n-cpu-moe", "-ncmoe"], RUN),
    flag(&["--no-op-offload"], RUN),
    flag(&["--moe-copies"], RUN),
    with(&["--dtype"], ALL),
    with(&["--quant"], ALL),
    with(&["--imatrix"], ALL),
    with(&["--lora"], ADAPT),
    with(&["--lora-scaled"], ADAPT),
    with(&["-t", "--threads"], ALL),
    with(&["-p", "--prompt"], &["generate", "chat", "margin", "logprobs", "tokenize", "bench", "embed", "rerank", "classify"]),
    with(
        &["-f", "--file"],
        &["generate", "chat", "margin", "logprobs", "tokenize", "perplexity", "imatrix", "gptq", "awq", "embed", "rerank", "classify", "decide"],
    ),
    flag(&["-e", "--escape"], &["generate", "chat", "tokenize"]),
    flag(&["--no-escape"], &["generate", "chat", "tokenize"]),
    with(&["-n", "--predict", "--n-predict"], &["generate", "chat", "margin", "logprobs", "bench", "serve"]),
    with(&["-c", "--ctx", "--ctx-size"], RUN),
    // Of the vector of a text.
    with(&["--pooling"], &["embed", "serve"]),
    with(&["--embd-normalize"], &["embed"]),
    // Of models with layers that repeat.
    with(&["--loops"], RUN),
    with(&["--cache"], &["generate", "chat", "margin", "logprobs", "bench", "perplexity", "serve"]),
    with(&["-ctk", "--cache-type-k"], &["generate", "chat", "margin", "logprobs", "bench", "perplexity", "serve"]),
    with(&["-ctv", "--cache-type-v"], &["generate", "chat", "margin", "logprobs", "bench", "perplexity", "serve"]),
    // Sampling.
    with(&["--temp", "--temperature"], TALK),
    with(&["--top-k"], TALK),
    with(&["--top-p"], TALK),
    with(&["--min-p"], TALK),
    with(&["--seed", "-s"], TALK),
    with(&["--repeat-penalty"], TALK),
    with(&["--repeat-last-n"], TALK),
    with(&["--presence-penalty"], TALK),
    with(&["--frequency-penalty"], TALK),
    with(&["--samplers"], TALK),
    with(&["--reasoning-budget"], TALK),
    with(&["--reasoning-budget-message"], TALK),
    with(&["--reasoning-format"], &["serve"]),
    with(&["--min-keep"], TALK),
    with(&["--top-nsigma", "--top-n-sigma"], TALK),
    with(&["--typical", "--typical-p"], TALK),
    with(&["--xtc-probability"], TALK),
    with(&["--xtc-threshold"], TALK),
    with(&["--dynatemp-range"], TALK),
    with(&["--dynatemp-exp"], TALK),
    with(&["--dry-multiplier"], TALK),
    with(&["--dry-base"], TALK),
    with(&["--dry-allowed-length"], TALK),
    with(&["--dry-penalty-last-n"], TALK),
    with(&["--dry-sequence-breaker"], TALK),
    with(&["--mirostat"], TALK),
    with(&["--mirostat-ent"], TALK),
    with(&["--mirostat-lr"], TALK),
    with(&["--reverse-prompt", "-r"], TALK),
    with(&["--logit-bias", "-l"], WRITE),
    flag(&["--ignore-eos"], WRITE),
    with(&["--grammar"], WRITE),
    with(&["--grammar-file"], WRITE),
    with(&["--json-schema", "-j"], WRITE),
    with(&["--json-schema-file", "-jf"], WRITE),
    // Conversations.
    with(&["--system", "-sys", "--system-prompt"], &["chat"]),
    with(&["--system-file", "-sysf", "--system-prompt-file"], &["chat"]),
    with(&["--vars", "--chat-template-kwargs"], &["chat", "serve", "template"]),
    with(&["--chat-template"], &["chat", "serve", "template", "decide"]),
    with(&["--template", "--chat-template-file"], &["chat", "serve", "template", "decide"]),
    with(&["--messages"], &["template"]),
    flag(&["--no-generation-prompt"], &["template"]),
    // Of a model that writes by diffusion.
    with(&["--diffusion-steps"], TALK),
    with(&["--diffusion-block-length"], TALK),
    with(&["--diffusion-algorithm"], TALK),
    with(&["--diffusion-eps"], TALK),
    with(&["--diffusion-alg-temp"], TALK),
    with(&["--diffusion-cfg-scale"], TALK),
    // The server.
    with(&["--host"], &["serve"]),
    with(&["--port"], &["serve"]),
    with(&["--api-key"], &["serve"]),
    with(&["--api-key-file"], &["serve"]),
    with(&["--alias", "-a"], &["serve"]),
    with(&["--models-dir"], &["serve"]),
    with(&["--lora-dir"], &["serve"]),
    with(&["--models-max"], &["serve"]),
    flag(&["--models-autoload"], &["serve"]),
    flag(&["--no-webui"], &["serve"]),
    with(&["--parallel", "-np"], &["serve", "bench"]),
    with(&["--cache-ram", "-cram"], &["serve"]),
    with(&["--cache-disk"], &["serve"]),
    with(&["--cache-disk-max"], &["serve"]),
    // Only the server has other texts to go on from.
    with(&["--cache-reuse"], ALL),
    // One text.
    flag(&["--no-display-prompt"], &["generate"]),
    flag(&["--ids"], &["generate"]),
    with(&["--draft", "-md", "--model-draft", "--spec-draft-model"], &["generate", "serve"]),
    with(&["-hfd", "-hfrd", "--hf-repo-draft", "--spec-draft-hf"], &["generate", "serve"]),
    with(&["--draft-tokens", "--draft-max", "--draft-n", "--spec-draft-n-max"], &["generate", "serve"]),
    with(&["--draft-p-min", "--spec-draft-p-min"], &["generate", "serve"]),
    with(&["--spec-type"], &["generate", "serve"]),
    with(&["--spec-ngram-simple-size-n"], &["generate", "serve"]),
    with(&["--spec-ngram-simple-size-m"], &["generate", "serve"]),
    with(&["--rope-scaling"], TEXT),
    with(&["--rope-scale"], TEXT),
    with(&["--rope-orig-ctx", "--yarn-orig-ctx"], TEXT),
    with(&["--ref"], &["margin", "logprobs"]),
    with(&["--ref-ids"], &["margin", "logprobs"]),
    with(&["-k"], &["logprobs"]),
    // Measuring and quantizing.
    with(&["-r", "--repetitions"], &["bench"]),
    with(&["-o", "--output", "--output-file"], &["convert", "imatrix", "gptq", "awq"]),
    with(&["--chunks", "--samples"], READ),
    flag(&["--process-output"], &["imatrix"]),
    with(&["--bits"], &["gptq", "awq"]),
    with(&["--group"], &["gptq", "awq"]),
    flag(&["--asym"], &["gptq", "awq"]),
    flag(&["--sym"], &["gptq", "awq"]),
    with(&["--order"], &["gptq"]),
    with(&["--damp"], &["gptq"]),
];

/// Options of llama.cpp that change how it computes and not what it writes, or ask for what is always
/// done here. They are taken so that its command lines work, and do nothing.
const IDLE: &[Opt] = &[
    with(&["-b", "--batch-size"], ALL),
    with(&["-ub", "--ubatch-size"], ALL),
    with(&["-tb", "--threads-batch"], ALL),
    with(&["--numa"], ALL),
    with(&["--prio"], ALL),
    with(&["--poll"], ALL),
    with(&["-lv", "--verbosity", "--log-verbosity"], ALL),
    flag(&["--jinja"], ALL),
    flag(&["--mmap"], ALL),
    flag(&["--no-mmap"], ALL),
    flag(&["--op-offload"], RUN),
    flag(&["--mlock"], ALL),
    flag(&["--warmup"], ALL),
    flag(&["--no-warmup"], ALL),
    flag(&["--log-disable"], ALL),
    flag(&["-cb", "--cont-batching"], ALL),
    flag(&["-cnv", "--conversation"], &["chat"]),
    flag(&["-no-cnv", "--no-conversation"], &["generate"]),
    flag(&["--no-context-shift"], ALL),
    flag(&["--slots"], ALL),
    flag(&["--metrics"], ALL),
    // Which of them a model does depends on its file.
    flag(&["--embedding", "--embeddings"], &["serve"]),
    flag(&["--rerank", "--reranking"], &["serve"]),
    flag(&["--simple-io"], ALL),
    flag(&["--perf"], ALL),
    flag(&["--no-perf"], ALL),
    flag(&["-v", "--verbose"], ALL),
];

/// The names that llama.cpp gives to commands. With them, what is not said is what llama.cpp does:
/// see [`Args::llama`].
const COMMANDS: [(&str, &str); 6] = [
    ("completion", "generate"),
    ("cli", "chat"),
    ("server", "serve"),
    ("llama-completion", "generate"),
    ("llama-cli", "chat"),
    ("llama-server", "serve"),
];

/// The variables that llama.cpp reads, after `LLAMA_ARG_`, and their options.
const VARIABLES: &[(&str, &str)] = &[
    ("MODEL", "-m"),
    ("HF_REPO", "-hf"),
    ("HF_FILE", "-hff"),
    ("DEVICE", "--device"),
    ("N_GPU_LAYERS", "-ngl"),
    ("N_CPU_MOE", "--n-cpu-moe"),
    ("THREADS", "-t"),
    ("CTX_SIZE", "-c"),
    ("N_PREDICT", "-n"),
    ("N_PARALLEL", "-np"),
    ("CACHE_TYPE_K", "-ctk"),
    ("CACHE_TYPE_V", "-ctv"),
    ("CACHE_RAM", "--cache-ram"),
    ("TEMPERATURE", "--temp"),
    ("TOP_K", "--top-k"),
    ("TOP_P", "--top-p"),
    ("MIN_P", "--min-p"),
    ("REPEAT_PENALTY", "--repeat-penalty"),
    ("PRESENCE_PENALTY", "--presence-penalty"),
    ("FREQUENCY_PENALTY", "--frequency-penalty"),
    ("THINK", "--reasoning-format"),
    ("THINK_BUDGET", "--reasoning-budget"),
    ("THINK_BUDGET_MESSAGE", "--reasoning-budget-message"),
    ("ROPE_SCALING_TYPE", "--rope-scaling"),
    ("ROPE_SCALE", "--rope-scale"),
    ("YARN_ORIG_CTX", "--yarn-orig-ctx"),
    ("CHAT_TEMPLATE", "--chat-template"),
    ("CHAT_TEMPLATE_FILE", "--chat-template-file"),
    ("CHAT_TEMPLATE_KWARGS", "--chat-template-kwargs"),
    ("HOST", "--host"),
    ("PORT", "--port"),
    ("ALIAS", "--alias"),
    ("POOLING", "--pooling"),
    ("API_KEY_FILE", "--api-key-file"),
    ("MODELS_DIR", "--models-dir"),
    ("MODELS_MAX", "--models-max"),
    ("SPEC_DRAFT_MODEL", "--model-draft"),
    ("SPEC_DRAFT_HF_REPO", "-hfd"),
    ("SPEC_DRAFT_N_MAX", "--draft-max"),
    ("DRAFT_MAX", "--draft-max"),
    ("SPEC_DRAFT_P_MIN", "--draft-p-min"),
    ("SPEC_TYPE", "--spec-type"),
    ("BATCH", "-b"),
    ("UBATCH", "-ub"),
    ("CACHE_REUSE", "--cache-reuse"),
    ("NUMA", "--numa"),
    ("LOG_VERBOSITY", "-lv"),
];

/// Those that say yes or no, and the option of each answer: "" where it asks for what is done anyway or
/// does not change the text, None where it cannot be had. `LLAMA_ARG_NO_...` is also a no.
const SWITCHES: &[(&str, Option<&str>, Option<&str>)] = &[
    ("OFFLINE", Some("--offline"), Some("")),
    ("MODELS_AUTOLOAD", Some("--models-autoload"), Some("")),
    ("UI", Some(""), Some("--no-webui")),
    ("JINJA", Some(""), None),
    ("CONT_BATCHING", Some(""), None),
    ("CACHE_PROMPT", Some(""), None),
    ("CONTEXT_SHIFT", None, Some("")),
    ("ENDPOINT_SLOTS", Some(""), None),
    ("ENDPOINT_METRICS", Some(""), Some("")),
    ("MMAP", Some(""), Some("")),
    ("MLOCK", Some(""), Some("")),
    ("PERF", Some(""), Some("")),
];

/// Options that take the place of each other: one in the command line leaves the variables of the others out.
const RIVALS: &[&[&str]] = &[
    &["-m", "-hf", "-hff"],
    &["--draft", "-hfd"],
    &["--template", "--chat-template"],
    &["--cache", "-ctk", "-ctv"],
    &["--api-key", "--api-key-file"],
];

/// The options given, by their names in this program.
#[derive(Debug)]
pub struct Args {
    pub command: String,
    /// Whether the command has a name of llama.cpp, and so its defaults.
    pub llama: bool,
    given: Vec<(&'static str, String)>,
}

impl Args {
    /// Reads what follows the name of the program: a command, and options as `--name value` or
    /// `--name=value`.
    pub fn parse(all: impl IntoIterator<Item = String>) -> Result<Args, Error> {
        let mut all = all.into_iter().peekable();
        let command = all.next().unwrap_or_default();
        let known = COMMANDS.iter().find(|(name, _)| *name == command);
        let (command, llama) = known.map_or((command, false), |(_, ours)| (ours.to_string(), true));
        let mut given = Vec::new();
        while let Some(arg) = all.next() {
            let (name, mut value) = match arg.split_once('=') {
                Some((name, value)) if name.starts_with("--") => (name, Some(value.to_string())),
                _ => (arg.as_str(), None),
            };
            if matches!(name, "-fa" | "--flash-attn") {
                // Older versions give no value.
                all.next_if(|v| matches!(v.as_str(), "on" | "off" | "auto"));
                continue;
            }
            // `-r` is one thing in `bench` and another in the others.
            let of = |o: &&Opt| o.commands.is_empty() || o.commands.contains(&command.as_str());
            let find = |options: &'static [Opt]| {
                let named = || options.iter().filter(|o| o.names.contains(&name));
                named().find(of).or_else(|| named().next())
            };
            let (option, idle) = match (find(OPTIONS), find(IDLE)) {
                (Some(option), _) => (option, false),
                (None, Some(option)) => (option, true),
                (None, None) => return Err(format!("unknown option {arg}").into()),
            };
            if option.value && value.is_none() {
                value = Some(all.next().ok_or_else(|| format!("{name} needs a value"))?);
            } else if !option.value && value.is_some() {
                return Err(format!("{name} takes no value").into());
            }
            if !of(&option) {
                return Err(format!("{command} does not use {name}").into());
            }
            if idle {
                continue;
            }
            given.push((option.names[0], value.unwrap_or_default()));
        }
        Ok(Args { command, llama, given })
    }

    /// Takes the variables `LLAMA_ARG_...` among `all`. The command line goes before them. One without an option here
    /// is an error, as the option would be. An empty one says nothing.
    pub fn variables(&mut self, all: impl Iterator<Item = (OsString, OsString)>) -> Result<(), Error> {
        let mut found = Vec::new();
        for (name, value) in all {
            let Some(short) = name.to_str().and_then(|n| n.strip_prefix("LLAMA_ARG_")) else { continue };
            let value = value.to_str().ok_or_else(|| format!("LLAMA_ARG_{short} is not UTF-8"))?;
            if value.is_empty() || short == "FLASH_ATTN" {
                continue;
            }
            let switch = |short: &str| SWITCHES.iter().find(|(name, ..)| *name == short);
            let (option, value) = if let Some((_, option)) = VARIABLES.iter().find(|(name, _)| *name == short) {
                (*option, value)
            } else if let Some((_, yes, no)) = switch(short).or_else(|| switch(short.strip_prefix("NO_")?)) {
                let answer = match value {
                    _ if short.starts_with("NO_") => no,
                    "1" | "true" | "on" | "enabled" => yes,
                    "0" | "false" | "off" | "disabled" => no,
                    _ => return Err(format!("LLAMA_ARG_{short}={value}: it takes 1 or 0").into()),
                };
                (answer.ok_or_else(|| format!("LLAMA_ARG_{short}={value} is not supported"))?, "")
            } else {
                return Err(format!("LLAMA_ARG_{short} is not supported").into());
            };
            // The others do nothing.
            let Some(option) = OPTIONS.iter().find(|o| o.names.contains(&option)) else { continue };
            if !option.commands.is_empty() && !option.commands.contains(&self.command.as_str()) {
                if self.command == "serve" {
                    return Err(format!("the server does not use LLAMA_ARG_{short}").into());
                }
                // It is there for the server.
                continue;
            }
            let ours = option.names[0];
            let rivals = RIVALS.iter().find(|group| group.contains(&ours));
            if !rivals.is_some_and(|group| group.iter().any(|name| self.has(name))) {
                found.push((ours, value.to_string()));
            }
        }
        // The last one counts.
        self.given.splice(0..0, found);
        Ok(())
    }

    /// Gives the path of a model as if it came in `-m` or in `--draft`.
    pub fn set_model(&mut self, option: &'static str, path: String) {
        self.given.push((option, path));
    }

    /// The value of an option by its name here. Given twice, the last one counts.
    pub fn get(&self, name: &str) -> Option<&str> {
        debug_assert!(OPTIONS.iter().any(|o| o.names[0] == name), "{name}");
        self.given.iter().rev().find(|(n, _)| *n == name).map(|(_, v)| v.as_str())
    }

    pub fn has(&self, name: &str) -> bool {
        self.get(name).is_some()
    }

    /// Every value of an option that can be repeated.
    pub fn each<'a>(&'a self, name: &'a str) -> impl Iterator<Item = &'a str> {
        self.given.iter().filter(move |(n, _)| *n == name).map(|(_, v)| v.as_str())
    }

    pub fn number<T: std::str::FromStr>(&self, name: &str) -> Result<Option<T>, Error> {
        let read = |v: &str| {
            // Rust also reads `nan` and `inf`.
            let digits = v.bytes().all(|b| b.is_ascii_digit() || b"+-.eE".contains(&b));
            let number = v.parse().ok().filter(|_| digits);
            number.ok_or_else(|| format!("{name} {v}: not a number that it takes").into())
        };
        self.get(name).map(read).transpose()
    }

    /// A text given in the command line, or in the file of another option.
    pub fn text(&self, name: &str, file: &str) -> Result<Option<String>, Error> {
        match (self.get(name), self.get(file)) {
            (Some(_), Some(_)) => Err(format!("{name} and {file} cannot go together").into()),
            (Some(text), None) => Ok(Some(text.into())),
            (None, Some(path)) => Ok(Some(std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?)),
            (None, None) => Ok(None),
        }
    }

    /// The adapters of `--lora FILE,...` and `--lora-scaled FILE:STRENGTH,...`.
    pub fn loras(&self) -> Result<Vec<Lora>, Error> {
        let files = |name| self.each(name).flat_map(|v| v.split(','));
        let plain = files("--lora").map(|path| Ok(Lora { path: path.into(), strength: 1.0 }));
        let scaled = files("--lora-scaled").map(|one| {
            // The last colon: a path of Windows has another.
            let read = one.rsplit_once(':').and_then(|(path, n)| Some((path, n.parse::<f32>().ok()?)));
            match read.filter(|(_, n)| n.is_finite()) {
                Some((path, strength)) => Ok(Lora { path: path.into(), strength }),
                None => Err(format!("--lora-scaled {one}: it must be FILE:STRENGTH")),
            }
        });
        let all = plain.chain(scaled).collect::<Result<Vec<_>, _>>()?;
        match all.iter().any(|l| l.path.as_os_str().is_empty()) {
            true => Err("--lora and --lora-scaled need the path of an adapter".into()),
            false => Ok(all),
        }
    }

    /// The options that [`forja::Setup::from_args`] reads. `best` gives the id of the best device, for
    /// `-ngl` without `--device`.
    pub fn setup(&self, best: impl FnOnce() -> String) -> Result<Vec<String>, Error> {
        let mut out = Vec::new();
        for name in ["--dtype", "--quant", "--imatrix"] {
            out.extend(self.get(name).map(|v| format!("{name}={v}")));
        }
        let mut device = self.get("--device").map(devices);
        if let Some(layers) = self.get("-ngl") {
            let count = match layers {
                "all" | "auto" | "-1" => usize::MAX,
                n => n.parse().map_err(|_| format!("-ngl {n}: a number of layers, all or auto"))?,
            };
            if device.as_ref().is_some_and(|d| d.contains(['@', '+', ',', '=']) || d == "auto") {
                return Err("-ngl and a --device that says how to share the model cannot go together".into());
            }
            let whole = device.unwrap_or_else(best);
            device = Some(match count {
                // The first one that llama.cpp puts there is the output.
                _ if whole == "cpu" => whole,
                0 | 1 => "cpu".into(),
                // What people write for all of them: 99, 999...
                99.. => whole,
                n => format!("{}@{whole}+cpu", n - 1),
            });
        }
        out.extend(device.map(|d| format!("--device={d}")));
        Ok(out)
    }

    /// The sizes of `--spec-type ngram-simple`, if it is that one: how many tokens to look for, and how many of those that
    /// come after to guess at most.
    pub fn ngram(&self) -> Result<Option<(usize, usize)>, Error> {
        let names = ["--spec-ngram-simple-size-n", "--spec-ngram-simple-size-m"];
        let draft = self.has("--draft");
        match self.get("--spec-type") {
            Some("ngram-simple") if draft => return Err("--spec-type ngram-simple and --draft cannot go together".into()),
            Some("ngram-simple") => {}
            // What there is with a draft model, and without one.
            Some("draft-simple") if !draft => return Err("--spec-type draft-simple needs --draft MODEL".into()),
            Some("none") if draft => return Err("--spec-type none and --draft cannot go together".into()),
            None | Some("none" | "draft-simple") => match names.iter().find(|name| self.has(name)) {
                Some(name) => return Err(format!("{name} needs --spec-type ngram-simple").into()),
                None => return Ok(None),
            },
            Some(other) => return Err(format!("--spec-type {other}: there are none, draft-simple and ngram-simple").into()),
        }
        let size = |name: &str, default: usize| match self.number(name)?.unwrap_or(default) {
            n @ 1..=1024 => Ok(n),
            n => Err(Error::from(format!("{name} {n}: from 1 to 1024"))),
        };
        Ok(Some((size(names[0], 12)?, size(names[1], 48)?)))
    }

    /// In how many layers, the first ones, the experts stay on the CPU.
    pub fn experts(&self) -> Result<Option<usize>, Error> {
        match self.has("--cpu-moe") {
            true => Ok(Some(usize::MAX)),
            false => self.number("--n-cpu-moe"),
        }
    }

    /// `f32`, `f16` or `q8_0`, for keys and values alike.
    pub fn cache(&self) -> Result<&str, Error> {
        let names = ["--cache", "-ctk", "-ctv"];
        let given: BTreeSet<&str> = names.iter().filter_map(|n| self.get(n)).collect();
        // One of the two alone would leave the other in llama.cpp's default, f16.
        let half = self.has("-ctk") != self.has("-ctv") && !given.contains("f16");
        match (given.len(), given.first()) {
            (0, _) => Ok("f32"),
            (1, Some(one)) if !half => Ok(one),
            _ => Err("keys and values are stored in the same type: give -ctk and -ctv alike, or --cache".into()),
        }
    }
}

/// llama.cpp's names of devices as forja's ids: `CUDA0,CUDA1` is `cuda:0+cuda:1`. Its numbers of
/// Vulkan are not the ones of forja, so `Vulkan0` is left as it is, for forja to refuse.
fn devices(names: &str) -> String {
    let one = |name: &str| {
        let id = [("CUDA", "cuda"), ("ROCm", "hip")].into_iter().find_map(|(theirs, ours)| {
            let n = name.strip_prefix(theirs)?;
            (!n.is_empty() && n.bytes().all(|b| b.is_ascii_digit())).then(|| format!("{ours}:{n}"))
        });
        id.unwrap_or_else(|| if name == "none" { "cpu".into() } else { name.into() })
    };
    if names.contains('=') {
        // Forja's own way to give parts of a program.
        return names.into();
    }
    names.split(',').map(one).collect::<Vec<_>>().join("+")
}

/// What llama.cpp does with `-e`: `\n`, `\r`, `\t`, `\'`, `\"`, `\\` and `\xHH`. Others stay.
pub fn unescape(text: &str) -> String {
    let (mut out, mut rest) = (Vec::with_capacity(text.len()), text.as_bytes());
    while let Some((&b, after)) = rest.split_first() {
        let hex = |d: &[u8]| std::str::from_utf8(d).ok().and_then(|d| u8::from_str_radix(d, 16).ok());
        let (byte, used) = match after {
            _ if b != b'\\' => (b, 0),
            [b'n', ..] => (b'\n', 1),
            [b'r', ..] => (b'\r', 1),
            [b't', ..] => (b'\t', 1),
            [c @ (b'\'' | b'"' | b'\\'), ..] => (*c, 1),
            [b'x', x, y, ..] if x.is_ascii_hexdigit() && y.is_ascii_hexdigit() => {
                (hex(&[*x, *y]).unwrap_or_default(), 3)
            }
            _ => (b, 0),
        };
        out.push(byte);
        rest = &after[used..];
    }
    String::from_utf8_lossy(&out).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(line: &str) -> Result<Args, Error> {
        Args::parse(line.split_whitespace().map(str::to_string))
    }

    fn device(line: &str) -> Option<String> {
        let all = args(line).unwrap().setup(|| "gpu:0".into()).ok()?;
        Some(all.into_iter().find_map(|a| a.strip_prefix("--device=").map(str::to_string)).unwrap_or_default())
    }

    #[test]
    fn names_of_llama() {
        let a = args("server -np 2 --ctx-size=100 -b 512 -fa -fa on --jinja --temp 0.1 --temperature 0.2").unwrap();
        assert_eq!((a.command.as_str(), a.llama), ("serve", true));
        assert_eq!((a.get("--parallel"), a.get("-c"), a.get("--temp")), (Some("2"), Some("100"), Some("0.2")));
        let a = args("generate -n -1 --logit-bias 5+1 -l 6-1").unwrap();
        assert!(!a.llama);
        assert_eq!(a.number::<i64>("-n").unwrap(), Some(-1));
        assert_eq!(a.each("--logit-bias").collect::<Vec<_>>(), ["5+1", "6-1"]);
        for wrong in ["generate --tempp 1", "generate --port 1", "generate -n", "generate --ids=1", "generate word"] {
            assert!(args(wrong).is_err(), "{wrong}");
        }
    }

    #[test]
    fn variables_of_llama() {
        let with = |line: &str, vars: &[(&str, &str)]| {
            let mut a = args(line).unwrap();
            let vars = vars.iter().map(|(name, value)| (format!("LLAMA_ARG_{name}").into(), value.into()));
            a.variables(vars.chain([("HOME".into(), "x".into())])).map(|()| a).map_err(|e| e.to_string())
        };
        let a = with("server -c 5", &[("CTX_SIZE", "9"), ("PORT", "81"), ("TOP_K", ""), ("NO_UI", "1"), ("BATCH", "8")]).unwrap();
        assert_eq!((a.get("-c"), a.get("--port"), a.get("--top-k"), a.has("--no-webui")), (Some("5"), Some("81"), None, true));
        let a = with("server", &[("UI", "off"), ("OFFLINE", "0"), ("MODELS_AUTOLOAD", "true"), ("JINJA", "on")]).unwrap();
        assert_eq!((a.has("--no-webui"), a.has("--offline"), a.has("--models-autoload")), (true, false, true));
        // Another model in the command line, and what is for the server.
        let a = with("cli -m a", &[("HF_REPO", "b/c"), ("HF_FILE", "d"), ("PORT", "81"), ("THREADS", "2")]).unwrap();
        assert_eq!((a.get("-m"), a.get("-hf"), a.get("-hff"), a.get("-t")), (Some("a"), None, None, Some("2")));
        let a = with("server", &[("HF_REPO", "b/c"), ("HF_FILE", "d")]).unwrap();
        assert_eq!((a.get("-hf"), a.get("-hff")), (Some("b/c"), Some("d")));
        let draft = [("SPEC_DRAFT_HF_REPO", "b/c")];
        assert_eq!(with("server", &draft).unwrap().get("-hfd"), Some("b/c"));
        assert_eq!(with("server -md a", &draft).unwrap().get("-hfd"), None);
        for wrong in [("MMPROJ", "x"), ("JINJA", "0"), ("NO_JINJA", "1"), ("UI", "maybe"), ("ROPE_SCALE", "2"), ("CONTEXT_SHIFT", "1")] {
            assert!(with("server", &[wrong]).is_err_and(|e| e.contains(wrong.0)), "{wrong:?}");
        }
        for (_, option) in VARIABLES {
            assert!(OPTIONS.iter().chain(IDLE).any(|o| o.value && o.names.contains(option)), "{option}");
        }
        for option in SWITCHES.iter().flat_map(|(_, yes, no)| [yes, no]).flatten().filter(|o| !o.is_empty()) {
            assert!(OPTIONS.iter().any(|o| !o.value && o.names.contains(option)), "{option}");
        }
    }

    #[test]
    fn numbers() {
        assert_eq!(args("generate --temp 1e-1").unwrap().number("--temp").unwrap(), Some(0.1));
        assert_eq!(args("generate").unwrap().number::<f64>("--temp").unwrap(), None);
        for wrong in ["nan", "inf", "", "1x"] {
            assert!(args(&format!("generate --temp={wrong}")).unwrap().number::<f64>("--temp").is_err(), "{wrong}");
        }
        assert!(args("serve --port 99999").unwrap().number::<u16>("--port").is_err());
    }

    #[test]
    fn adapters() {
        let of = |line: &str| {
            let all = args(line).unwrap().loras().ok()?;
            Some(all.iter().map(|l| (l.path.to_str().unwrap().to_string(), l.strength)).collect::<Vec<_>>())
        };
        let want = [("a", 1.0), ("b", 1.0), ("c", 1.0), (r"C:\d", 0.5), ("e", -2.0)];
        let line = r"generate --lora a,b --lora-scaled C:\d:0.5,e:-2 --lora c";
        assert_eq!(of(line), Some(want.map(|(path, n)| (path.to_string(), n)).to_vec()));
        assert_eq!(of("chat"), Some(Vec::new()));
        for wrong in ["--lora=", "--lora a,", "--lora-scaled a", "--lora-scaled a:x", "--lora-scaled a:nan", "--lora-scaled :1"] {
            assert_eq!(of(&format!("generate {wrong}")), None, "{wrong}");
        }
        assert!(args("gptq --lora a").is_err());
    }

    #[test]
    fn guesses_without_a_model() {
        let of = |line: &str| args(line).unwrap().ngram().map_err(|e| e.to_string());
        assert_eq!(of("serve"), Ok(None));
        assert_eq!(of("serve --spec-type draft-simple -md a"), Ok(None));
        assert_eq!(of("serve --spec-type ngram-simple"), Ok(Some((12, 48))));
        assert_eq!(of("generate --spec-type ngram-simple --spec-ngram-simple-size-n 3 --spec-ngram-simple-size-m 9"), Ok(Some((3, 9))));
        for wrong in ["ngram-simple -md a", "none -md a", "draft-simple", "ngram-mod", "ngram-simple,ngram-mod", "none --spec-ngram-simple-size-n 3",
            "ngram-simple --spec-ngram-simple-size-m 0", "ngram-simple --spec-ngram-simple-size-n 2000"] {
            assert!(of(&format!("serve --spec-type {wrong}")).is_err(), "{wrong}");
        }
    }

    /// A name for two options would hide the second.
    #[test]
    fn names_are_unique() {
        let all: Vec<&Opt> = OPTIONS.iter().chain(IDLE).collect();
        for (i, a) in all.iter().enumerate() {
            for b in &all[..i] {
                let apart = !a.commands.is_empty() && !b.commands.is_empty() && !a.commands.iter().any(|c| b.commands.contains(c));
                assert!(a.names[0] != b.names[0] && (apart || !a.names.iter().any(|n| b.names.contains(n))), "{:?}", a.names);
            }
        }
        assert_eq!(args("bench -r 2").unwrap().get("-r"), Some("2"));
        assert_eq!(args("cli -r a -r b").unwrap().each("--reverse-prompt").collect::<Vec<_>>(), ["a", "b"]);
    }

    #[test]
    fn devices_and_caches() {
        for (line, want) in [
            ("generate", ""),
            ("generate -dev CUDA0,CUDA1", "cuda:0+cuda:1"),
            ("generate --device 20@cuda:0+cpu", "20@cuda:0+cpu"),
            ("generate -dev none -ngl 99", "cpu"),
            ("generate -ngl 0", "cpu"),
            ("generate -ngl 99", "gpu:0"),
            ("generate -ngl 21 -dev CUDA1", "20@cuda:1+cpu"),
        ] {
            assert_eq!(device(line).as_deref(), Some(want), "{line}");
        }
        assert_eq!(device("generate -ngl 5 --device auto"), None);
        for (line, want) in [("generate", None), ("serve -cmoe", Some(usize::MAX)), ("cli --n-cpu-moe 7", Some(7))] {
            assert_eq!(args(line).unwrap().experts().unwrap(), want, "{line}");
        }
        assert!(args("serve --no-op-offload").unwrap().has("--no-op-offload") && args("serve --op-offload").is_ok());
        let cache = |line: &str| args(line).unwrap().cache().map(str::to_string).ok();
        assert_eq!(cache("generate").as_deref(), Some("f32"));
        assert_eq!(cache("generate -ctk f16 -ctv f16").as_deref(), Some("f16"));
        assert_eq!(cache("serve -ctk q8_0 -ctv q8_0").as_deref(), Some("q8_0"));
        assert_eq!(cache("generate -ctk q8_0"), None);
        assert_eq!(cache("generate -ctk f32"), None);
        assert_eq!(cache("generate -ctk f32 -ctv f16"), None);
    }

    #[test]
    fn escapes() {
        assert_eq!(unescape(r#"a\nb\t\\n\"\x41\xc3\xb1\q\"#), "a\nb\t\\n\"Añ\\q\\");
        assert_eq!(unescape("ñ"), "ñ");
    }
}
