//! The API that only llama.cpp's server has: `/completion`, `/infill`, `/tokenize`, `/detokenize`,
//! `/apply-template`, `/props` and `/slots`, with its names, its defaults and the form of its answers.
//!
//! It follows the code of llama.cpp where its README says something else. As in the rest of the
//! server, an option that would change the text and is not done here is an error, unless it has the
//! value that turns it off, which many clients send. Those that only change how fast it goes
//! (`id_slot`, `n_keep`...) are ignored.

use super::*;
use inferllm_core::Thinking;
use inferllm_core::sample::{BREAKERS, CHAIN, NUMBERS};

/// Alternatives to each token that a request can ask for.
const MAX_PROBS: usize = 1000;
/// llama.cpp's default batch: `/infill` reads as much code around the cursor as fits in one.
const FIM_BATCH: usize = 2048;
/// The seed that means a random one.
const ANY_SEED: u32 = u32::MAX;
/// An option that is not done here, and the values with which it does nothing.
type Off = (&'static str, fn(f64) -> bool);
const OFF: [Off; 1] = [("adaptive_target", |v| v < 0.0)];

/// The method of a path of this module, `None` if it is not one. The `given` one, if it takes several.
pub(super) fn method(path: &str, given: &str) -> Option<&'static str> {
    match path {
        "/lora-adapters" if given == "POST" => Some("POST"),
        "/props" | "/slots" | "/metrics" | "/lora-adapters" => Some("GET"),
        "/completion" | "/infill" | "/tokenize" | "/detokenize" | "/apply-template" => Some("POST"),
        "/chat/completions/input_tokens" | "/v1/chat/completions/input_tokens" => Some("POST"),
        path if embed::is(path) => Some("POST"),
        _ => path.starts_with("/slots/").then_some("POST"),
    }
}

pub(super) enum Reply {
    Whole(Json),
    /// To generate and answer with [`Server::complete`].
    Text(Box<Native>),
}

/// What a request to `/completion` or `/infill` asks for.
pub(super) struct Native {
    ask: Ask,
    /// Whether the prompt is read and nothing is written: `n_predict` is 0.
    silent: bool,
    /// Whether the answer has the tokens.
    tokens: bool,
    /// Whether every part of a stream says how long it took.
    timings: bool,
    /// The fields that the answer has, all if there are none here.
    fields: Vec<String>,
    /// `generation_settings`.
    settings: Json,
}

impl Server<'_> {
    /// The adapters of the model, as llama.cpp gives them.
    fn loras(&self) -> impl Iterator<Item = Json> {
        self.face.wish.loras.iter().zip(self.face.strengths()).enumerate().map(|(id, (l, scale))| {
            json!({"id": id, "path": l.path.to_string_lossy(), "scale": scale, "task_name": "", "prompt_prefix": ""})
        })
    }

    pub(super) fn llama(&self, path: &str, r: &Request) -> Result<Reply, Refusal> {
        let whole = match path {
            "/props" => self.props()?,
            "/slots" => self.slots(&r.query)?,
            "/lora-adapters" if r.method == "POST" => {
                let wanted = serde_json::from_slice(&r.body).unwrap_or_default();
                let new = strengths(self.face, &wanted)?;
                *self.face.strengths.lock().unwrap_or_else(PoisonError::into_inner) = new;
                json!({"success": true})
            }
            "/lora-adapters" => self.loras().collect(),
            "/tokenize" => self.tokenize(&object(&r.body)?)?,
            "/detokenize" => self.detokenize(&object(&r.body)?)?,
            "/apply-template" => {
                let body = self.body(&r.body)?;
                let (tools, _, choice) = parse_tools(&body)?;
                json!({"prompt": self.written(&body, &tools, &choice)?})
            }
            "/chat/completions/input_tokens" | "/v1/chat/completions/input_tokens" => {
                let body = self.body(&r.body)?;
                let (tools, _, choice) = parse_tools(&body)?;
                let tokens = self.conversation(&body, &tools, &choice)?.len();
                json!({"object": "response.input_tokens", "input_tokens": tokens})
            }
            "/completion" => {
                let body = self.body(&r.body)?;
                let prompts = self.texts(body.get("prompt"))?;
                return Ok(Reply::Text(Box::new(self.native(&body, prompts)?)));
            }
            "/infill" => {
                let body = self.body(&r.body)?;
                let mut native = self.native(&body, Vec::new())?;
                let prompt = self.infill(&body, native.ask.max)?;
                self.reads(&prompt)?;
                native.ask.prompts = vec![prompt];
                return Ok(Reply::Text(Box::new(native)));
            }
            other => return Err(Refusal(501, format!("{other} is not supported"), None)),
        };
        Ok(Reply::Whole(whole))
    }

    fn props(&self) -> Result<Json, Refusal> {
        let mut settings = self.native(&self.options.defaults, Vec::new())?.settings;
        if !self.options.defaults.contains_key("seed") {
            settings["seed"] = ANY_SEED.into();
        }
        let token = |id: Option<u32>| id.map_or("", |id| self.tokenizer.token(id));
        Ok(json!({
            "default_generation_settings": {"params": settings, "n_ctx": self.context},
            "total_slots": self.options.parallel,
            "model_alias": self.name,
            "model_path": self.face.wish.path.to_string_lossy(),
            "modalities": {"vision": false, "video": false, "audio": false},
            "endpoint_slots": true,
            "endpoint_props": false,
            "endpoint_metrics": true,
            "chat_template": self.template.map_or("", Template::source),
            "chat_template_caps": {},
            "bos_token": token(self.tokenizer.bos),
            "eos_token": token(self.tokenizer.eos),
            "build_info": concat!("inferllm-rs-", env!("CARGO_PKG_VERSION")),
            "is_sleeping": false,
        }))
    }

    fn slots(&self, query: &str) -> Result<Json, Refusal> {
        let slots = self.face.slots.lock().unwrap_or_else(PoisonError::into_inner).clone();
        let asked = query.split('&').any(|q| q.strip_prefix("fail_on_no_slot=").is_some_and(|v| !v.is_empty()));
        if asked && slots.iter().all(Option::is_some) {
            return Err(Refusal(503, "no slot available".into(), None));
        }
        let one = |(id, slot): (usize, Option<Working>)| {
            let mut out = json!({"id": id, "n_ctx": self.context, "speculative": self.face.drafts,
                "is_processing": slot.is_some()});
            if let Some(w) = slot {
                out["id_task"] = w.id.into();
                out["n_prompt_tokens"] = w.prompt.into();
                out["next_token"] = json!([{"has_next_token": true, "n_remain": w.left, "n_decoded": w.generated}]);
            }
            out
        };
        Ok(slots.into_iter().enumerate().map(one).collect())
    }

    fn tokenize(&self, body: &Map<String, Json>) -> Result<Json, Refusal> {
        let Some(content) = body.get("content") else {
            return bad("content is required");
        };
        let special = body.get("parse_special").is_none_or(Json::is_null) || flag(body.get("parse_special"), "parse_special")?;
        let ids = self.mixed(content, flag(body.get("add_special"), "add_special")?, special)?;
        if !flag(body.get("with_pieces"), "with_pieces")? {
            return Ok(json!({"tokens": ids}));
        }
        let piece = |id: u32| {
            // The bytes of a token that is not a text by itself.
            let text = String::from_utf8(self.tokenizer.bytes(id, true));
            json!({"id": id, "piece": text.map_or_else(|e| Json::from(e.into_bytes()), Json::from)})
        };
        Ok(json!({"tokens": ids.into_iter().map(piece).collect::<Vec<_>>()}))
    }

    fn detokenize(&self, body: &Map<String, Json>) -> Result<Json, Refusal> {
        let Some(tokens) = body.get("tokens").and_then(Json::as_array) else {
            return bad("tokens must be a list of tokens");
        };
        let ids = tokens.iter().map(|v| self.token(v)).collect::<Result<Vec<_>, _>>()?;
        Ok(json!({"content": self.tokenizer.decode(&ids, true)}))
    }

    fn token(&self, v: &Json) -> Result<u32, Refusal> {
        match v.as_u64().filter(|&id| id < self.vocabulary as u64) {
            Some(id) => Ok(id as u32),
            None => bad(format!("{v} is not a token")),
        }
    }

    /// The tokens of a text, or of a list of texts and tokens that go together. With `start`, the BOS
    /// token goes before a text that comes first, if the model uses it.
    fn mixed(&self, v: &Json, start: bool, special: bool) -> Result<Vec<u32>, Refusal> {
        let part = |v: &Json, first: bool| match v {
            Json::String(s) if first && start => Ok(self.tokenizer.encode(s, special)),
            Json::String(s) => Ok(self.tokenizer.encode_raw(s, special)),
            v => Ok(vec![self.token(v)?]),
        };
        match v {
            Json::Array(parts) => {
                let mut ids = Vec::new();
                for (i, p) in parts.iter().enumerate() {
                    ids.extend(part(p, i == 0)?);
                }
                Ok(ids)
            }
            v => part(v, true),
        }
    }

    /// The prompts of `/completion`: one, or a list. A list with a token in it, and nothing but tokens
    /// and texts, is a single prompt.
    fn texts(&self, prompt: Option<&Json>) -> Result<Vec<Vec<u32>>, Refusal> {
        let one = |p: &Json| {
            let p = match p {
                Json::Object(p) if p.get("multimodal_data").is_some_and(|d| d.as_array().is_none_or(|d| !d.is_empty())) => {
                    return bad("images and sound are not supported");
                }
                Json::Object(p) => p.get("prompt_string").unwrap_or(&Json::Null),
                p => p,
            };
            let length = |v: &Json| v.as_str().map_or(0, str::len);
            let bytes = p.as_array().map_or_else(|| length(p), |all| all.iter().map(length).sum());
            // Before spending time on its tokens.
            self.fits(bytes / self.longest)?;
            let ids = self.mixed(p, true, true)?;
            if ids.is_empty() {
                return bad("the prompt is empty");
            }
            self.reads(&ids)?;
            Ok(ids)
        };
        match prompt {
            None | Some(Json::Null) => bad("prompt is required"),
            Some(Json::Array(all)) if all.is_empty() => bad("the prompt is empty"),
            Some(Json::Array(all))
                if !all.iter().any(Json::is_number) || !all.iter().all(|p| p.is_number() || p.is_string()) =>
            {
                if all.len() > MAX_CHOICES {
                    return bad(format!("more than {MAX_CHOICES} texts in a request"));
                }
                all.iter().map(one).collect()
            }
            Some(p) => Ok(vec![one(p)?]),
        }
    }

    /// `before` and `after` as a model that fills in the middle reads them.
    pub(super) fn around(&self, before: &[u32], after: &[u32]) -> Result<Vec<u32>, Refusal> {
        let fim = self.tokenizer.fim;
        let (Some(prefix), Some(suffix), Some(middle)) = (fim.prefix, fim.suffix, fim.middle) else {
            let why = "the model has no tokens to fill in the middle of a text";
            return Err(Refusal(501, why.into(), None));
        };
        let bos = self.tokenizer.bos.filter(|_| self.tokenizer.add_bos);
        Ok([bos.as_slice(), &[prefix], before, &[suffix], after, &[middle]].concat())
    }

    /// The prompt of `/infill`: what goes before the cursor, what goes after it and other files, cut to
    /// what fits as llama.cpp cuts it.
    fn infill(&self, body: &Map<String, Json>, max: usize) -> Result<Vec<u32>, Refusal> {
        let fim = self.tokenizer.fim;
        // Before the rest, for one that cannot.
        self.around(&[], &[])?;
        let raw = |s: &str| self.tokenizer.encode_raw(s, false);
        let code = |name: &str| match body.get(name) {
            Some(v) if !v.is_null() => self.mixed(v, false, false),
            _ => bad(format!("{name} is required")),
        };
        let (before, after) = (code("input_prefix")?, code("input_suffix")?);
        let prompt = match body.get("prompt") {
            None | Some(Json::Null) => Vec::new(),
            Some(Json::String(s)) => self.tokenizer.encode_raw(s, true),
            Some(_) => return bad("prompt must be a text"),
        };

        let mut extra = Vec::new();
        if let Some(id) = fim.repository {
            extra.push(id);
            extra.extend(raw("myproject\n"));
        }
        let files = match body.get("input_extra") {
            None | Some(Json::Null) => &[],
            Some(Json::Array(files)) => &files[..],
            Some(_) => return bad("input_extra must be a list of {\"filename\": text, \"text\": text}"),
        };
        for file in files {
            let Some(text) = file.get("text").and_then(Json::as_str) else {
                return bad("every one of input_extra must have a text");
            };
            let name = match file.get("filename") {
                None => "tmp",
                Some(Json::String(name)) => name,
                Some(_) => return bad("the filename of input_extra must be a text"),
            };
            match fim.file {
                Some(id) => {
                    extra.push(id);
                    extra.extend(raw(&format!("{name}\n")));
                }
                None => extra.extend(raw("\n\n--- snippet ---\n\n")),
            }
            extra.extend(raw(text));
        }
        if let Some(id) = fim.file {
            extra.push(id);
            extra.extend(raw("filename\n"));
        }

        // Three quarters of a batch before the cursor and one after it. In a small context llama.cpp
        // would leave no room to write.
        let batch = FIM_BATCH.min(self.context / 2);
        let before = &before[before.len().saturating_sub(3 * (batch / 4))..];
        let after = &after[..after.len().min((batch / 4).saturating_sub(2 + prompt.len()))];
        let room = (self.context - batch).saturating_sub(2 * max.min(self.context / 8));
        let extra = &extra[extra.len().saturating_sub(room)..];
        Ok([extra, &self.around(&[before, &prompt].concat(), after)?].concat())
    }

    /// Reads the options of `/completion`.
    pub(super) fn native(&self, body: &Map<String, Json>, prompts: Vec<Vec<u32>>) -> Result<Native, Refusal> {
        let given = |name: &str| body.get(name).filter(|v| !v.is_null());
        let whole = |names: &[&str], default: i64, least: i64| whole(body, names, default, least);
        let number = |names: &[&str], default: f32| number(body, names, default);

        let probs = whole(&["n_probs", "logprobs"], 0, 0)? as usize;
        if probs > MAX_PROBS {
            return bad(format!("n_probs must be up to {MAX_PROBS}"));
        }
        let drawn = flag(given("post_sampling_probs"), "post_sampling_probs")?;
        let grammar = parse_grammar(body, self.tokenizer)?;
        let shown = preserved(body, self.tokenizer)?;
        let fields = match given("response_fields") {
            None => Some(Vec::new()),
            Some(v) => v.as_array().and_then(|all| all.iter().map(|f| f.as_str().map(str::to_string)).collect()),
        };
        let Some(fields) = fields else {
            return bad("response_fields must be a list of texts");
        };

        // Out of range, llama.cpp takes the nearest value.
        let temperature = number(&["temperature"], 0.8)?.max(0.0);
        let top_k = whole(&["top_k"], 40, i64::MIN)?.clamp(0, u32::MAX.into()) as usize;
        let top_p = number(&["top_p"], 0.95)?.clamp(0.0, 1.0);
        let min_p = number(&["min_p"], 0.05)?.clamp(0.0, 1.0);
        let presence = number(&["presence_penalty"], 0.0)?;
        let frequency = number(&["frequency_penalty"], 0.0)?;
        let seed = match given("seed") {
            None => random_seed() as u32,
            Some(v) => match v.as_i64() {
                Some(n) if n == -1 || n == i64::from(ANY_SEED) => random_seed() as u32,
                Some(n) => n as u32,
                None => return bad("seed must be a whole number"),
            },
        };
        let mut sampler = Sampler::new(temperature, top_k, top_p, min_p, seed.into());
        sampler.presence_penalty = presence;
        sampler.frequency_penalty = frequency;
        let Tuned { chain, breakers, repeat, last, strengths, limits, budget, reuse } = tune(body, &mut sampler, self.context, self.face)?;
        sampler.last = Some(last);
        sampler.raw_logprobs = true;
        sampler.chain_logprobs = drawn;
        sampler.top_logprobs = (probs > 0).then_some(probs);
        sampler.logit_bias = self.biases(given("logit_bias"))?;
        let ignore_end = flag(given("ignore_eos"), "ignore_eos")?;
        if ignore_end {
            // llama.cpp never writes those tokens, instead of going on after them.
            sampler.logit_bias.extend(self.tokenizer.ends().map(|id| (id, f32::NEG_INFINITY)));
        }

        let max = whole(&["n_predict", "max_completion_tokens", "max_tokens"], -1, -1)?;
        let n = whole(&["n_cmpl", "n"], 1, 1)? as usize;
        if n.saturating_mul(prompts.len().max(1)) > MAX_CHOICES {
            return bad(format!("more than {MAX_CHOICES} texts in a request"));
        }
        let mut stops = stops(given("stop"))?;
        stops.retain(|s| !s.is_empty());
        let stream = flag(given("stream"), "stream")?;
        let timings = flag(given("timings_per_token"), "timings_per_token")?;
        let mut settings = json!({
            "seed": seed, "temperature": temperature,
            "dynatemp_range": sampler.dynatemp_range, "dynatemp_exponent": sampler.dynatemp_exponent,
            "top_k": top_k, "top_p": top_p, "min_p": min_p, "top_n_sigma": sampler.top_n_sigma,
            "xtc_probability": sampler.xtc_probability, "xtc_threshold": sampler.xtc_threshold,
            "typical_p": sampler.typical_p,
            "repeat_last_n": last, "repeat_penalty": repeat,
            "presence_penalty": presence, "frequency_penalty": frequency,
            "dry_multiplier": sampler.dry.multiplier, "dry_base": sampler.dry.base,
            "dry_allowed_length": sampler.dry.allowed, "dry_penalty_last_n": sampler.dry.last.min(self.context),
            "dry_sequence_breakers": breakers, "mirostat": sampler.mirostat,
            "mirostat_tau": sampler.mirostat_tau, "mirostat_eta": sampler.mirostat_eta,
            "stop": stops, "max_tokens": max, "n_predict": max, "n_keep": 0, "n_discard": 0,
            "ignore_eos": ignore_end, "stream": stream, "n_probs": probs, "min_keep": sampler.min_keep,
            "grammar": given("grammar").cloned().unwrap_or_else(|| "".into()),
            "samplers": chain, "timings_per_token": timings, "post_sampling_probs": drawn,
            "lora": strengths.iter().enumerate().map(|(id, scale)| json!({"id": id, "scale": scale})).collect::<Json>(),
        });
        settings["reasoning_budget_tokens"] = budget.into();
        settings["reasoning_budget_message"] = given("reasoning_budget_message").cloned().unwrap_or_else(|| "".into());
        settings["grammar_lazy"] = flag(given("grammar_lazy"), "grammar_lazy")?.into();
        settings["grammar_triggers"] = given("grammar_triggers").cloned().unwrap_or_else(|| json!([]));
        settings["preserved_tokens"] = json!(shown);
        self.suits(&prompts, &sampler, grammar.is_some())?;
        Ok(Native {
            ask: Ask {
                mark: None,
                chat: false,
                apart: false,
                prompts,
                n,
                // The model has to run once to read the prompt, and that writes a token.
                max: usize::try_from(max).map_or(usize::MAX, |max| max.max(1)),
                sampler,
                logprobs: (probs > 0).then_some(probs),
                grammar,
                tools: Vec::new(),
                tool_choice: ToolChoice::None,
                seed: seed.into(),
                stops,
                ignore_end,
                stream,
                usage: false,
                strengths: self.adapted(strengths),
                limits,
                extra: Extra { reuse, start: None },
                echoes: Vec::new(),
                shown,
            },
            silent: max == 0,
            tokens: stream || flag(given("return_tokens"), "return_tokens")?,
            timings,
            fields,
            settings,
        })
    }

    /// `[[token or text, bias], ...]` or `{"token or text": bias}`. A bias of `false` forbids the token,
    /// and a text stands for each of its tokens.
    fn biases(&self, raw: Option<&Json>) -> Result<HashMap<u32, f32>, Refusal> {
        let pairs: Option<Vec<(Json, &Json)>> = match raw {
            None => return Ok(HashMap::new()),
            Some(Json::Array(all)) => {
                let pair = |p: &'_ Json| p.as_array().is_some_and(|p| p.len() == 2);
                all.iter().all(pair).then(|| all.iter().map(|p| (p[0].clone(), &p[1])).collect())
            }
            Some(Json::Object(all)) => {
                let key = |k: &str| k.parse::<u32>().map_or_else(|_| Json::from(k), Json::from);
                Some(all.iter().map(|(k, v)| (key(k), v)).collect())
            }
            Some(_) => None,
        };
        let Some(pairs) = pairs else {
            return bad("logit_bias must be a list of [token, bias] or an object");
        };
        let mut out = HashMap::new();
        for (key, bias) in pairs {
            let bias = match bias {
                Json::Bool(false) => f32::NEG_INFINITY,
                v => match v.as_f64().map(|b| b as f32).filter(|b| b.is_finite()) {
                    Some(b) => b,
                    None => return bad(format!("the bias of {key} must be a number or false")),
                },
            };
            for id in self.mixed(&key, false, false)? {
                *out.entry(id).or_insert(0.0) += bias;
            }
        }
        Ok(out)
    }

    /// Generates the texts of `/completion` or `/infill` and answers with them.
    pub(super) fn complete(
        &self,
        c: &mut Connection,
        r: &Request,
        headers: &[(&str, &str)],
        native: Native,
    ) -> io::Result<()> {
        let ask = &native.ask;
        let (mut choices, mut events) = self.submit(ask);
        if !ask.stream {
            while let Some((index, event)) = events.next(&choices.0, &|| c.gone())? {
                if let Err(refusal) = choices.0[index].take(event, self.tokenizer) {
                    return refuse_with(c, refusal.0, &refusal.numbered(), headers, r.keep);
                }
            }
            let mut all: Vec<Json> =
                choices.0.iter().enumerate().map(|(i, choice)| self.last(&native, i, choice)).collect();
            let body = if all.len() == 1 { all.remove(0) } else { Json::Array(all) };
            let headers = [headers, &[("Content-Type", "application/json")]].concat();
            return c.answer(200, &headers, body.to_string().as_bytes(), r.keep);
        }

        let headers = [headers, &[("Content-Type", "text/event-stream")]].concat();
        let mut out = c.start(r, &headers)?;
        // Tokens of each text that the client has.
        let mut sent = vec![0; choices.0.len()];
        while let Some((index, event)) = events.next(&choices.0, &|| out.gone())? {
            let choice = &mut choices.0[index];
            if choice.finish.is_some() {
                // Came after the text was cut.
                continue;
            }
            let text = match choice.take(event, self.tokenizer) {
                Ok(text) => text,
                Err(refusal) => {
                    out.send(&format!("data: {}\n\n", refusal.numbered()))?;
                    return out.end();
                }
            };
            let (ended, new) = (choice.finish.is_some(), &choice.ids[sent[index]..]);
            let mut lines = String::new();
            if !native.silent && (!text.is_empty() || choice.last_lp.is_some() || (ended && !new.is_empty())) {
                let mut part = json!({"index": index, "content": text, "tokens": new, "stop": false, "id_slot": -1,
                    "tokens_predicted": choice.ids.len(), "tokens_evaluated": ask.prompts[index / ask.n].len()});
                if native.timings {
                    part["timings"] = timings(choice, ask.prompts[index / ask.n].len(), choice.ids.len());
                }
                if let Some((lp, _)) = &choice.last_lp {
                    part["completion_probabilities"] = self.probabilities(std::slice::from_ref(lp), ask.sampler.chain_logprobs);
                }
                lines += &format!("data: {part}\n\n");
                sent[index] = choice.ids.len();
            }
            if ended {
                lines += &format!("data: {}\n\n", self.last(&native, index, choice));
            }
            out.send(&lines)?;
        }
        out.end()
    }

    /// The answer about a text that has ended. In a stream, what it says came before.
    fn last(&self, native: &Native, index: usize, choice: &Choice) -> Json {
        let ask = &native.ask;
        let prompt = &ask.prompts[index / ask.n];
        let written = if native.silent { 0 } else { choice.ids.len() };
        let (text, ids) = match ask.stream || native.silent {
            true => ("", &[][..]),
            false => (choice.text.as_str(), if native.tokens { &choice.ids[..] } else { &[] }),
        };
        // A text can be cut before the word that came with the last token.
        let word = choice.stream.word().filter(|_| !native.silent && choice.finish != Some("length"));
        let stop = match choice.finish {
            _ if native.silent => "limit",
            _ if word.is_some() => "word",
            Some("length") => "limit",
            _ => "eos",
        };
        let mut out = json!({
            "index": index,
            "content": text,
            "tokens": ids,
            "id_slot": -1,
            "stop": true,
            "model": self.name,
            "tokens_predicted": written,
            "tokens_evaluated": prompt.len(),
            "generation_settings": native.settings,
            "prompt": self.tokenizer.decode(prompt, true),
            "has_new_line": !native.silent && choice.text.contains('\n'),
            "truncated": stop == "limit" && prompt.len() + written >= self.context,
            "stop_type": stop,
            "stopping_word": word.unwrap_or_default(),
            "tokens_cached": prompt.len() + written,
            "timings": timings(choice, prompt.len(), written),
        });
        if !ask.stream && !native.silent && ask.logprobs.is_some() {
            out["completion_probabilities"] = self.probabilities(&choice.logprobs, ask.sampler.chain_logprobs);
        }
        if native.fields.is_empty() {
            return out;
        }
        let field = |path: &String| {
            let value = path.split('/').try_fold(&out, |v, key| v.as_object()?.get(key))?;
            Some((path.clone(), value.clone()))
        };
        Json::Object(native.fields.iter().filter_map(field).collect())
    }

    /// With `drawn`, as probabilities and not their logarithms.
    fn probabilities(&self, all: &[TokenLogprob], drawn: bool) -> Json {
        let (name, top) = if drawn { ("prob", "top_probs") } else { ("logprob", "top_logprobs") };
        let one = |id: u32, logprob: f32| {
            let bytes = self.tokenizer.bytes(id, false);
            let value = if drawn { logprob.exp() } else { logprob };
            json!({"id": id, "token": String::from_utf8_lossy(&bytes), "bytes": bytes, name: value})
        };
        let token = |lp: &TokenLogprob| {
            let mut out = one(lp.id, lp.logprob);
            out[top] = lp.top.iter().map(|&(id, logprob)| one(id, logprob)).collect();
            out
        };
        all.iter().map(token).collect()
    }
}

/// The first of `names` that is given.
fn whole(body: &Map<String, Json>, names: &[&str], default: i64, least: i64) -> Result<i64, Refusal> {
    match names.iter().find_map(|&n| body.get(n).filter(|v| !v.is_null())) {
        None => Ok(default),
        Some(v) => match v.as_i64() {
            Some(n) if n >= least => Ok(n),
            _ => bad(format!("{} must be a whole number from {least} on", names[0])),
        },
    }
}

fn number(body: &Map<String, Json>, names: &[&str], default: f32) -> Result<f32, Refusal> {
    match names.iter().find_map(|&n| body.get(n).filter(|v| !v.is_null())) {
        None => Ok(default),
        Some(v) => match v.as_f64().map(|n| n as f32).filter(|n| n.is_finite()) {
            Some(n) => Ok(n),
            None => bad(format!("{} must be a number", names[0])),
        },
    }
}

/// What [`tune`] has read.
pub(super) struct Tuned {
    chain: Vec<&'static str>,
    breakers: Vec<String>,
    repeat: f32,
    last: usize,
    /// Of each adapter of the model.
    pub strengths: Vec<f32>,
    pub limits: Limits,
    /// Tokens to think, -1 without limit.
    budget: i64,
    /// See [`Extra::reuse`].
    pub reuse: usize,
}

impl manage::Face {
    pub(super) fn strengths(&self) -> Vec<f32> {
        self.strengths.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }
}

/// The strength of each adapter in a list of `id` and `scale`. One that is not in it is off, as in llama.cpp.
fn strengths(face: &manage::Face, wanted: &Json) -> Result<Vec<f32>, Refusal> {
    let form = "the adapters must be a list of id and scale";
    let Some(wanted) = wanted.as_array() else {
        return bad(form);
    };
    let mut out = vec![0.0; face.free.len()];
    for one in wanted {
        let scale = one["scale"].as_f64().map(|s| s as f32).filter(|s| s.is_finite());
        let (Some(id), Some(scale)) = (one["id"].as_u64(), scale) else {
            return bad(form);
        };
        match usize::try_from(id).ok().and_then(|id| out.get_mut(id)) {
            Some(place) => *place = scale,
            None if scale == 0.0 => {}
            None => return bad(format!("there is no adapter {id}, see GET /lora-adapters")),
        }
    }
    let fixed = |&i: &usize| !face.free[i] && out[i] != face.wish.loras[i].strength;
    match (0..out.len()).find(fixed) {
        Some(i) => bad(format!("adapter {i} is a part of the weights, and its scale is always {}", face.wish.loras[i].strength)),
        None => Ok(out),
    }
}

/// The options of sampling that OpenAI does not have and llama.cpp takes in every path that generates:
/// changes `sampler` by those that are done here, and refuses the others.
pub(super) fn tune(body: &Map<String, Json>, sampler: &mut Sampler, context: usize, face: &manage::Face) -> Result<Tuned, Refusal> {
    let given = |name: &str| body.get(name).filter(|v| !v.is_null());
    let on = |(name, off): &Off| given(name).is_some_and(|v| !v.as_f64().is_some_and(off));
    if let Some((name, _)) = OFF.iter().find(|&option| on(option)) {
        return bad(format!("{name} is not supported"));
    }
    let strengths = match given("lora") {
        // An empty list is none given, as in llama.cpp.
        Some(wanted) if wanted.as_array().is_none_or(|all| !all.is_empty()) => strengths(face, wanted)?,
        _ => face.strengths(),
    };
    let time = whole(body, &["t_max_predict_ms"], -1, i64::MIN)?;
    let limits = Limits {
        time: u64::try_from(time).ok().filter(|&ms| ms > 0).map(Duration::from_millis),
        indent: whole(body, &["n_indent"], 0, 0)? as usize,
    };
    for (name, start) in [("start_tag", true), ("end_tag", false), ("end_tags", false)] {
        let name = format!("reasoning_budget_{name}");
        if let Some(v) = given(&name) {
            let (open, ends) = Thinking::marks(&face.tokenizer);
            let tag = if start { &open } else { ends[0] };
            if *v != tag && *v != json!([tag]) && (start || *v != json!(ends)) {
                return bad(format!("{name} can only be {tag}"));
            }
        }
    }
    let message = match given("reasoning_budget_message") {
        None => "",
        Some(v) => v.as_str().ok_or_else(|| Refusal(400, "reasoning_budget_message must be a text".into(), None))?,
    };
    // Without `cache_prompt` nothing changes what the model reads.
    let cached = body.get("cache_prompt") != Some(&false.into());
    let reuse = if cached { whole(body, &["n_cache_reuse"], 0, 0)? as usize } else { 0 };
    let budget = whole(body, &["reasoning_budget_tokens", "thinking_budget_tokens"], -1, -1)?;
    sampler.thinking = usize::try_from(budget).ok().map(|budget| Thinking::new(&face.tokenizer, budget, message));
    // -1 is the whole text.
    let last = usize::try_from(whole(body, &["repeat_last_n"], 64, -1)?).unwrap_or(context);
    let repeat = number(body, &["repeat_penalty", "repetition_penalty"], 1.0)?;
    if repeat <= 0.0 {
        return bad("repeat_penalty must be over 0");
    }
    if repeat != 1.0 || given("repeat_last_n").is_some() {
        // The other penalties see the same tokens, as in llama.cpp. OpenAI's alone see the answer.
        sampler.repeat_penalty = repeat;
        sampler.last = Some(last);
    }
    let fits = |done: forja::Result<()>| done.map_err(|e| Refusal(400, e.to_string(), None));
    for (name, _) in NUMBERS {
        if let Some(v) = given(name) {
            fits(sampler.set(name, v.as_f64().unwrap_or(f64::NAN)))?;
        }
    }
    let breakers = match given("dry_sequence_breakers") {
        None => BREAKERS.map(String::from).to_vec(),
        Some(all) => match serde_json::from_value(all.clone()) {
            Ok(all) => all,
            Err(_) => return bad("dry_sequence_breakers must be a list of texts"),
        },
    };
    fits(sampler.set_breakers(&face.tokenizer, &breakers))?;
    let chain = match given("samplers") {
        None => CHAIN.to_vec(),
        Some(names) => {
            let names = names.as_array().and_then(|all| all.iter().map(Json::as_str).collect::<Option<Vec<_>>>());
            let Some(names) = names else {
                return bad("samplers must be a list of names");
            };
            sampler.order(&names).map_err(|e| Refusal(400, e.to_string(), None))?
        }
    };
    Ok(Tuned { chain, breakers, repeat, last, strengths, limits, budget, reuse })
}

/// How long a text took. Reading ends with the first token, and writing is what comes after it.
fn timings(choice: &Choice, prompt: usize, written: usize) -> Json {
    let ms = |from: Instant, to: Instant| to.saturating_duration_since(from).as_secs_f64() * 1e3;
    let (reading, writing) = match (choice.started, choice.written) {
        (Some(start), Some((first, last))) => (ms(start, first), ms(first, last)),
        _ => (0.0, 0.0),
    };
    let each = |ms: f64, n: usize| if n > 0 { ms / n as f64 } else { 0.0 };
    let speed = |ms: f64, n: usize| if ms > 0.0 { n as f64 * 1e3 / ms } else { 0.0 };
    let read = prompt - choice.cached;
    json!({
        "cache_n": choice.cached,
        "prompt_n": read,
        "prompt_ms": reading,
        "prompt_per_token_ms": each(reading, read),
        "prompt_per_second": speed(reading, read),
        "predicted_n": written,
        "predicted_ms": writing,
        "predicted_per_token_ms": each(writing, written),
        "predicted_per_second": speed(writing, written),
    })
}
