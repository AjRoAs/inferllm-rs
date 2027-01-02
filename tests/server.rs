//! The server over real connections, with a small random model.

mod small;

use inferllm_rs::server::{Options, Wish, serve};
use inferllm_rs::{Pooling, Sampler, Source, Tokenizer, generate};
use serde_json::{Value as Json, json};
use small::{Dir, adapter, setup, write};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::mpsc::channel;
use std::time::{Duration, Instant};

const TEMPLATE: &str = "{% for m in messages %}<{{ m.role }}>{{ m.content }}\
    {% for c in m.tool_calls %}{{ c.function.arguments | tojson }}{% endfor %}{% endfor %}\
    {% if short %}s{% endif %}{% if add_generation_prompt %}<a>{% endif %}";

/// What the model writes after some text, alone.
type Want = Box<dyn Fn(&str, usize) -> String + Send>;

fn device() -> Vec<String> {
    vec![format!("--device={}", std::env::var("FORJA_TEST_DEVICE").unwrap_or("cpu".into()))]
}

/// Starts a server that lasts as long as the program.
fn start(name: &'static str, parallel: usize, key: Option<&str>) -> (SocketAddr, Want) {
    start_with(name, parallel, key, json!({}))
}

fn start_with(name: &'static str, parallel: usize, key: Option<&str>, defaults: Json) -> (SocketAddr, Want) {
    start_all(name, parallel, key, defaults, None)
}

/// With an adapter of that strength, if any.
fn start_all(name: &'static str, parallel: usize, key: Option<&str>, defaults: Json, lora: Option<f32>) -> (SocketAddr, Want) {
    let defaults = defaults.as_object().unwrap().clone();
    let key = key.map(str::to_string);
    let (address, where_) = channel();
    std::thread::spawn(move || {
        let dir = Dir::new(name);
        write(&dir, 2);
        let wish = Wish {
            path: dir.0.clone(),
            name: Some("small".into()),
            template: Some(TEMPLATE.into()),
            loras: lora.map_or(Vec::new(), |strength| vec![adapter(&dir, "mlp.down_proj", [64, 128], strength)]),
            ..Wish::default()
        };
        let options = Options { setup: device(), parallel, context: Some(512), key, defaults, ..Options::default() };
        let first = options.load(&wish).unwrap();
        drop(dir);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        address.send(listener.local_addr().unwrap()).unwrap();
        serve(&listener, &options, Some(first)).unwrap();
    });
    let address = where_.recv().unwrap();
    let dir = Dir::new(&format!("{name}-alone"));
    write(&dir, 2);
    let loras = lora.map_or(Vec::new(), |strength| vec![adapter(&dir, "mlp.down_proj", [64, 128], strength)]);
    let source = Source::open_with(&dir.0, &setup(), &loras, false).unwrap();
    let (model, tokenizer): (_, Tokenizer) = (source.load().unwrap(), source.tokenizer().unwrap());
    let want = move |prompt: &str, max: usize| {
        let ids = tokenizer.encode(prompt, true);
        let mut sampler = Sampler::greedy();
        let out = generate(&model, &mut model.session(None), &tokenizer, &mut sampler, &ids, max, |_| {});
        tokenizer.decode(&out, false)
    };
    (address, Box::new(want))
}

struct Answer {
    status: u16,
    headers: String,
    body: String,
}

impl Answer {
    fn json(&self) -> Json {
        serde_json::from_str(&self.body).unwrap_or_else(|e| panic!("{e}: {}", self.body))
    }
    /// The objects of a stream, which must end as OpenAI's do.
    fn events(&self) -> Vec<Json> {
        assert!(self.headers.contains("content-type: text/event-stream"), "{}", self.headers);
        let lines: Vec<&str> = self.body.split_terminator("\n\n").collect();
        let (last, lines) = lines.split_last().unwrap();
        assert_eq!(*last, "data: [DONE]");
        let one = |l: &&str| serde_json::from_str(l.strip_prefix("data: ").unwrap()).unwrap();
        lines.iter().map(one).collect()
    }
}

fn read(from: &mut impl BufRead) -> Answer {
    let mut headers = String::new();
    while !headers.ends_with("\r\n\r\n") {
        assert!(from.read_line(&mut headers).unwrap() > 0, "cut after {headers:?}");
    }
    let status = headers[9..12].parse().unwrap();
    let headers = headers.to_ascii_lowercase();
    let value = |name: &str| headers.lines().find_map(|l| l.strip_prefix(name)).map(str::trim);
    let mut body = Vec::new();
    if value("transfer-encoding:") == Some("chunked") {
        loop {
            let mut line = String::new();
            from.read_line(&mut line).unwrap();
            let size = usize::from_str_radix(line.trim(), 16).unwrap();
            let mut chunk = vec![0; size + 2];
            from.read_exact(&mut chunk).unwrap();
            assert!(chunk.ends_with(b"\r\n"));
            body.extend_from_slice(&chunk[..size]);
            if size == 0 {
                break;
            }
        }
    } else if let Some(n) = value("content-length:") {
        body.resize(n.parse().unwrap(), 0);
        from.read_exact(&mut body).unwrap();
    }
    Answer { status, headers, body: String::from_utf8(body).unwrap() }
}

fn request(method: &str, path: &str, headers: &str, body: &str) -> String {
    let host = if headers.to_ascii_lowercase().contains("host: ") { "" } else { "Host: localhost\r\n" };
    format!("{method} {path} HTTP/1.1\r\n{host}{headers}Content-Length: {}\r\n\r\n{body}", body.len())
}

fn send(address: SocketAddr, text: &str) -> Answer {
    let mut stream = TcpStream::connect(address).unwrap();
    stream.set_read_timeout(Some(Duration::from_secs(120))).unwrap();
    stream.write_all(text.as_bytes()).unwrap();
    read(&mut BufReader::new(stream))
}

fn post(address: SocketAddr, path: &str, body: Json) -> Answer {
    send(address, &request("POST", path, "", &body.to_string()))
}

#[test]
fn answers_are_those_of_the_model() {
    let (address, want) = start("answers", 3, None);
    let prompts = ["hello", "the end, hello there", "42", "help the hello 1234567", "ñandú", "a b c d"];
    // All at once, half of them in streaming.
    std::thread::scope(|threads| {
        let ask = |(i, prompt): (usize, &&'static str)| {
            let (prompt, stream) = (*prompt, i % 2 == 0);
            let body = json!({"prompt": prompt, "max_tokens": 30 + i, "temperature": 0, "stream": stream});
            (i, prompt, stream, threads.spawn(move || post(address, "/v1/completions", body)))
        };
        let all: Vec<_> = prompts.iter().enumerate().map(ask).collect();
        for (i, prompt, stream, answer) in all {
            let answer = answer.join().unwrap();
            assert_eq!(answer.status, 200, "{}", answer.body);
            let want = want(prompt, 30 + i);
            if stream {
                let events = answer.events();
                let text: String = events.iter().map(|e| e["choices"][0]["text"].as_str().unwrap()).collect();
                assert_eq!(text, want);
                assert!(events.iter().all(|e| e["object"] == "text_completion" && e.get("usage").is_none()));
                let ends: Vec<_> = events.iter().filter(|e| !e["choices"][0]["finish_reason"].is_null()).collect();
                assert_eq!(ends.len(), 1);
            } else {
                let body = answer.json();
                assert_eq!(body["choices"][0]["text"], want);
                assert_eq!(body["model"], "small");
                let usage = &body["usage"];
                let count = |k: &str| usage[k].as_u64().unwrap();
                assert_eq!(count("total_tokens"), count("prompt_tokens") + count("completion_tokens"));
            }
        }
    });
}

#[test]
fn conversations() {
    let (address, want) = start("chat", 2, None);
    let messages = json!([{"role": "developer", "content": "be"},
        {"role": "user", "content": [{"type": "text", "text": "he"}, {"type": "text", "text": "llo"}]}]);
    let text = want("<system>be<user>hello<a>", 25);
    let ask = |more: Json| {
        let mut body = json!({"messages": messages, "max_completion_tokens": 25, "temperature": 0});
        body.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        post(address, "/v1/chat/completions", body)
    };
    let whole = ask(json!({})).json();
    assert_eq!(whole["object"], "chat.completion");
    assert_eq!(whole["choices"][0]["message"], json!({"role": "assistant", "content": text}));

    let events = ask(json!({"stream": true, "stream_options": {"include_usage": true}})).events();
    assert_eq!(events[0]["choices"][0]["delta"], json!({"role": "assistant", "content": ""}));
    let (last, rest) = events.split_last().unwrap();
    assert_eq!(last["choices"], json!([]));
    let usage = &last["usage"];
    assert_eq!(usage["prompt_tokens"], whole["usage"]["prompt_tokens"]);
    // The same prompt again: all but its last token were in the cache.
    let cached = usage["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap();
    assert_eq!(cached + 1, usage["prompt_tokens"].as_u64().unwrap());
    let deltas = rest.iter().filter_map(|e| e["choices"][0]["delta"]["content"].as_str());
    assert_eq!(deltas.collect::<String>(), text);
    assert!(rest.iter().all(|e| e["object"] == "chat.completion.chunk" && e["usage"].is_null()));

    let short = ask(json!({"chat_template_kwargs": {"short": true}})).json();
    assert_eq!(short["choices"][0]["message"]["content"], want("<system>be<user>hellos<a>", 25));
}

#[test]
fn stops_and_several_texts() {
    let (address, want) = start("stops", 4, None);
    let text = want("hello", 40);
    let stop: String = text.chars().skip(10).take(2).collect();
    let cut = &text[..text.find(&stop).unwrap()];
    for stream in [false, true] {
        let body = json!({"prompt": "hello", "max_tokens": 40, "temperature": 0, "stop": ["never this", stop], "stream": stream});
        let answer = post(address, "/v1/completions", body);
        let (got, finish) = if stream {
            let events = answer.events();
            let text: String = events.iter().map(|e| e["choices"][0]["text"].as_str().unwrap()).collect();
            (text, events.last().unwrap()["choices"][0]["finish_reason"].clone())
        } else {
            let body = answer.json();
            (body["choices"][0]["text"].as_str().unwrap().into(), body["choices"][0]["finish_reason"].clone())
        };
        assert_eq!((got.as_str(), finish), (cut, json!("stop")));
    }

    // Two texts for each of two prompts: they differ, and the seed repeats them.
    // Long ones, because bytes that are not text are all written alike.
    let body = json!({"prompt": ["hello", "the end"], "n": 2, "max_tokens": 40, "temperature": 2.0, "seed": 5, "ignore_eos": true});
    let texts = |a: Answer| -> Vec<String> {
        let body = a.json();
        let choices = body["choices"].as_array().unwrap();
        assert!(choices.iter().enumerate().all(|(i, c)| c["index"] == i && c["finish_reason"] == "length"));
        assert_eq!(body["usage"]["completion_tokens"], 160);
        choices.iter().map(|c| c["text"].as_str().unwrap().into()).collect()
    };
    let first = texts(post(address, "/v1/completions", body.clone()));
    assert_eq!(first.len(), 4);
    assert_ne!(first[0], first[1]);
    assert_eq!(first, texts(post(address, "/v1/completions", body)));
    // Tokens in place of text.
    let ids = json!({"prompt": [104, 105], "max_tokens": 9, "temperature": 0});
    assert_eq!(post(address, "/v1/completions", ids).json()["choices"][0]["text"], want("hi", 9));
}

#[test]
fn wrong_requests_are_refused() {
    let (address, want) = start("wrong", 1, None);
    let chat = "/v1/chat/completions";
    let user = json!([{"role": "user", "content": "x"}]);
    for (path, body) in [
        ("/v1/completions", json!([])),
        ("/v1/completions", json!({})),
        ("/v1/completions", json!({"prompt": ""})),
        ("/v1/completions", json!({"prompt": []})),
        ("/v1/completions", json!({"prompt": [259]})),
        ("/v1/completions", json!({"prompt": ["a", 3]})),
        ("/v1/completions", json!({"prompt": "a", "max_tokens": 0})),
        ("/v1/completions", json!({"prompt": "a", "max_tokens": -1})),
        ("/v1/completions", json!({"prompt": "a", "temperature": "hot"})),
        ("/v1/completions", json!({"prompt": "a", "top_p": 1.5})),
        ("/v1/completions", json!({"prompt": "a", "stop": [1]})),
        ("/v1/completions", json!({"prompt": "a", "stream": 1})),
        ("/v1/completions", json!({"prompt": "a", "n": 1000})),
        ("/v1/completions", json!({"prompt": "a", "logprobs": 6})),
        ("/v1/completions", json!({"prompt": "a", "echo": true, "logprobs": 1, "suffix": "b"})),
        ("/v1/completions", json!({"prompt": "a", "suffix": 1})),
        ("/v1/completions", json!({"prompt": "a", "logprobs": 1, "post_sampling_probs": true})),
        ("/v1/completions", json!({"prompt": "a", "n_indent": -1})),
        (chat, json!({"messages": user, "echo": true})),
        ("/v1/completions", json!({"prompt": "a", "logit_bias": {"9999": 1}})),
        ("/v1/completions", json!({"prompt": "a", "logit_bias": {"5": 200}})),
        ("/v1/completions", json!({"prompt": "a", "presence_penalty": 3.0})),
        ("/v1/completions", json!({"prompt": "a", "frequency_penalty": -2.5})),
        ("/v1/completions", json!({"prompt": "a", "grammar": "root ::= missing"})),
        ("/v1/completions", json!({"prompt": "a", "grammar": "root ::= root \"a\""})),
        (chat, json!({"messages": []})),
        (chat, json!({"messages": ["x"]})),
        (chat, json!({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}]})),
        (chat, json!({"messages": user, "top_logprobs": 3})),
        (chat, json!({"messages": user, "tools": [{"type": "function"}]})),
        (chat, json!({"messages": user, "tool_choice": "required"})),
        (chat, json!({"messages": user, "response_format": {"type": "json_schema"}})),
        (chat, json!({"messages": user, "presence_penalty": 2.5})),
    ] {
        let answer = post(address, path, body.clone());
        assert_eq!(answer.status, 400, "{body}: {}", answer.body);
        assert_eq!(answer.json()["error"]["type"], "invalid_request_error");
    }
    let long = post(address, "/v1/completions", json!({"prompt": "1".repeat(512)}));
    assert_eq!((long.status, &long.json()["error"]["code"]), (400, &json!("context_length_exceeded")));
    // What clients send although it asks for nothing.
    let nothing = json!({"prompt": "a", "max_tokens": 5, "temperature": 0, "n": 1, "best_of": 1, "echo": false,
        "logit_bias": {}, "presence_penalty": 0, "frequency_penalty": 0.0, "logprobs": null, "stop": null, "user": "me"});
    assert_eq!(post(address, "/v1/completions", nothing).json()["choices"][0]["text"], want("a", 5));

    let status = |text: &str| send(address, text).status;
    let body = json!({"prompt": "a", "max_tokens": 1}).to_string();
    let complete = |headers: &str| status(&request("POST", "/v1/completions", headers, &body));
    assert_eq!(status(&request("POST", "/v1/completions", "", "{")), 400);
    assert_eq!(status(&request("GET", "/v1/completions", "", "")), 405);
    assert_eq!(status(&request("GET", "/other", "", "")), 404);
    assert_eq!(status(&request("GET", "/health", "", "")), 200);
    // Pages of other places, and names that are not of this machine.
    assert_eq!(complete("Host: evil.example\r\n"), 403);
    assert_eq!(complete("Origin: https://evil.example\r\n"), 403);
    assert_eq!(complete("Origin: null\r\n"), 403);
    assert_eq!(complete("Host: 127.0.0.1:80\r\nOrigin: http://localhost:3000\r\n"), 200);
    let page = send(address, &request("OPTIONS", "/v1/completions", "Origin: http://localhost:3000\r\n", ""));
    assert_eq!(page.status, 204);
    assert!(page.headers.contains("access-control-allow-origin: http://localhost:3000\r\n"));
    // HTTP that is not clear.
    assert_eq!(status("nonsense\r\n\r\n"), 400);
    assert_eq!(complete("Content-Length: 3\r\n"), 400);
    assert_eq!(complete("Transfer-Encoding: chunked\r\n"), 400);
    assert_eq!(complete("Transfer-Encoding: gzip\r\n"), 501);
    assert_eq!(status("POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: +3\r\n\r\nabc"), 400);
    assert_eq!(status("POST / HTTP/1.1\r\nHost: localhost\r\nContent-Length: 99999999999999999999999\r\n\r\n"), 413);
    assert_eq!(status(&format!("GET /health HTTP/1.1\r\nHost: localhost\r\nX: {}\r\n\r\n", "a".repeat(70_000))), 431);
}

#[test]
fn a_key_closes_the_server() {
    let (address, _) = start("key", 1, Some("secret"));
    let status = |headers: &str| send(address, &request("GET", "/v1/models", headers, "")).status;
    assert_eq!(status(""), 401);
    assert_eq!(status("Authorization: Bearer secreT\r\n"), 401);
    assert_eq!(status("Authorization: Bearer secret1\r\n"), 401);
    assert_eq!(status("Authorization: Basic secret\r\n"), 401);
    assert_eq!(status("Authorization: Bearer secret\r\n"), 200);
    assert_eq!(post(address, "/v1/completions", json!({"prompt": "a"})).status, 401);
    assert_eq!(send(address, &request("GET", "/health", "", "")).status, 200);
}

/// Several requests on a connection, one of them in chunks that come in pieces.
#[test]
fn a_connection_stays_open() {
    let (address, want) = start("open", 1, None);
    let stream = TcpStream::connect(address).unwrap();
    let mut writer = stream.try_clone().unwrap();
    let mut reader = BufReader::new(stream);
    let body = json!({"prompt": "hello", "max_tokens": 6, "temperature": 0}).to_string();
    let text = want("hello", 6);

    writer.write_all(request("POST", "/v1/completions", "", &body).as_bytes()).unwrap();
    assert_eq!(read(&mut reader).json()["choices"][0]["text"], text);

    let (a, b) = body.split_at(11);
    let head = "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n";
    let whole = format!("{head}{:x}\r\n{a}\r\n{:X};x=y\r\n{b}\r\n0\r\nMore: x\r\n\r\n", a.len(), b.len());
    for part in whole.as_bytes().chunks(7) {
        writer.write_all(part).unwrap();
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(read(&mut reader).json()["choices"][0]["text"], text);

    // Two together, and a goodbye.
    let two = request("GET", "/health", "", "") + &request("GET", "/health", "Connection: close\r\n", "");
    writer.write_all(two.as_bytes()).unwrap();
    assert_eq!(read(&mut reader).json(), json!({"status": "ok"}));
    assert!(read(&mut reader).headers.contains("connection: close"));
    assert_eq!(reader.read(&mut [0]).unwrap(), 0);

    // An old client gets a stream without chunks, that ends with the connection.
    let mut old = TcpStream::connect(address).unwrap();
    let body = body.replace("\"max_tokens\"", "\"stream\":true,\"max_tokens\"");
    let head = format!("POST /v1/completions HTTP/1.0\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n", body.len());
    old.write_all((head + &body).as_bytes()).unwrap();
    let mut all = String::new();
    old.read_to_string(&mut all).unwrap();
    assert!(!all.to_ascii_lowercase().contains("transfer-encoding") && all.ends_with("data: [DONE]\n\n"), "{all}");
}

/// The only place is free soon after the client that had it leaves, in streaming or not.
#[test]
fn who_leaves_frees_its_place() {
    let (address, want) = start("leaves", 1, None);
    let texts = |n: usize, stream: bool| {
        // As long as fits in the context.
        let body = json!({"prompt": "hello", "n": n, "max_tokens": 500, "ignore_eos": true, "stream": stream});
        request("POST", "/v1/completions", "", &body.to_string())
    };
    let start = Instant::now();
    assert_eq!(send(address, &texts(1, false)).json()["usage"]["completion_tokens"], 500);
    let one = start.elapsed();
    for stream in [true, false] {
        let mut client = TcpStream::connect(address).unwrap();
        // One after another, because there is one place.
        client.write_all(texts(100, stream).as_bytes()).unwrap();
        std::thread::sleep(Duration::from_millis(100));
        drop(client);
        let start = Instant::now();
        let next = post(address, "/v1/completions", json!({"prompt": "42", "max_tokens": 5, "temperature": 0}));
        assert_eq!(next.json()["choices"][0]["text"], want("42", 5));
        let waited = start.elapsed();
        assert!(waited < one * 20 + Duration::from_millis(600), "{waited:?}, and a text takes {one:?}");
    }
}

#[test]
fn logprobs_penalties_and_logit_bias() {
    let (address, _) = start("lp-bias", 2, None);

    // 1. /v1/completions logprobs (non-streaming and streaming).
    for stream in [false, true] {
        let body = json!({
            "prompt": "hello",
            "max_tokens": 6,
            "temperature": 0,
            "logprobs": 3,
            "ignore_eos": true,
            "stream": stream
        });
        let ans = post(address, "/v1/completions", body);
        assert_eq!(ans.status, 200, "{}", ans.body);
        if !stream {
            let v = ans.json();
            let lp = &v["choices"][0]["logprobs"];
            let tokens = lp["tokens"].as_array().unwrap();
            let lps = lp["token_logprobs"].as_array().unwrap();
            let tops = lp["top_logprobs"].as_array().unwrap();
            let offsets = lp["text_offset"].as_array().unwrap();
            assert_eq!(tokens.len(), 6);
            assert_eq!((lps.len(), tops.len(), offsets.len()), (6, 6, 6));
            for i in 0..6 {
                let p = lps[i].as_f64().unwrap();
                assert!(p <= 1e-6, "logprob must be <= 0, got {p}");
                let top = tops[i].as_object().unwrap();
                // Multiple raw non-UTF8 byte tokens can map to U+FFFD in the JSON object key.
                assert!((1..=3).contains(&top.len()), "{top:?}");
                let best = top.values().map(|x| x.as_f64().unwrap()).fold(f64::NEG_INFINITY, f64::max);
                assert!((p - best).abs() < 1e-4, "greedy token should match top logprob");
            }
        } else {
            let events = ans.events();
            let lp_chunks: Vec<_> = events
                .iter()
                .filter(|e| !e["choices"][0]["logprobs"].is_null())
                .collect();
            assert_eq!(lp_chunks.len(), 6);
        }
    }

    // 2. /v1/chat/completions logprobs + top_logprobs (non-streaming and streaming).
    let messages = json!([{"role": "user", "content": "hi"}]);
    for stream in [false, true] {
        let body = json!({
            "messages": messages,
            "max_completion_tokens": 5,
            "temperature": 0,
            "logprobs": true,
            "top_logprobs": 4,
            "ignore_eos": true,
            "stream": stream
        });
        let ans = post(address, "/v1/chat/completions", body);
        assert_eq!(ans.status, 200, "{}", ans.body);
        if !stream {
            let content = ans.json()["choices"][0]["logprobs"]["content"].as_array().unwrap().clone();
            assert_eq!(content.len(), 5);
            for item in &content {
                assert!(item["token"].is_string());
                assert!(item["logprob"].as_f64().unwrap() <= 1e-6);
                assert!(item["bytes"].is_array());
                assert_eq!(item["top_logprobs"].as_array().unwrap().len(), 4);
            }
        } else {
            let events = ans.events();
            let n: usize = events
                .iter()
                .filter_map(|e| e["choices"][0]["logprobs"]["content"].as_array())
                .map(Vec::len)
                .sum();
            assert_eq!(n, 5);
        }
    }

    // 3. logit_bias forces a specific token ('Z' = id 90).
    let biased = post(
        address,
        "/v1/completions",
        json!({
            "prompt": "hello",
            "max_tokens": 5,
            "temperature": 0,
            "ignore_eos": true,
            "logit_bias": {"90": 100.0}
        }),
    );
    assert_eq!(biased.status, 200, "{}", biased.body);
    assert_eq!(biased.json()["choices"][0]["text"], "ZZZZZ");

    // 4. presence_penalty / frequency_penalty push away from a repeated biased token.
    let rep = post(
        address,
        "/v1/completions",
        json!({
            "prompt": "hello",
            "max_tokens": 6,
            "temperature": 0,
            "ignore_eos": true,
            "logit_bias": {"90": 1.0, "89": 0.5},
            "presence_penalty": 2.0,
            "frequency_penalty": 2.0
        }),
    );
    assert_eq!(rep.status, 200, "{}", rep.body);
    let text = rep.json()["choices"][0]["text"].as_str().unwrap().to_string();
    assert_ne!(text, "ZZZZZZ", "penalties should discourage repeating the same token");
}

#[test]
fn constrained_json_schema_and_grammar() {
    let (address, _) = start("grammar", 2, None);
    let messages = json!([{"role": "user", "content": "hi"}]);

    // 1. response_format: json_object (slight bias toward closing quotes/braces for random weights)
    let obj_ans = post(
        address,
        "/v1/chat/completions",
        json!({
            "messages": messages,
            "max_completion_tokens": 64,
            "temperature": 0,
            "logit_bias": {"34": 3.0, "125": 3.0},
            "response_format": {"type": "json_object"}
        }),
    );
    assert_eq!(obj_ans.status, 200, "{}", obj_ans.body);
    let content = obj_ans.json()["choices"][0]["message"]["content"].as_str().unwrap().to_string();
    let parsed: Json = serde_json::from_str(&content)
        .unwrap_or_else(|e| panic!("not valid JSON ({e}): {content:?}"));
    assert!(parsed.is_object(), "{parsed}");

    // 2. response_format: json_schema
    let schema = json!({
        "type": "object",
        "properties": {
            "ok": {"type": "boolean"},
            "kind": {"type": "string", "enum": ["a", "b"]},
            "count": {"type": "integer"}
        },
        "required": ["ok", "kind", "count"],
        "additionalProperties": false
    });
    let schema_ans = post(
        address,
        "/v1/chat/completions",
        json!({
            "messages": messages,
            "max_completion_tokens": 64,
            "temperature": 0,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "reply", "schema": schema, "strict": true}
            }
        }),
    );
    assert_eq!(schema_ans.status, 200, "{}", schema_ans.body);
    let content = schema_ans.json()["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .to_string();
    let parsed: Json = serde_json::from_str(&content)
        .unwrap_or_else(|e| panic!("not valid JSON ({e}): {content:?}"));
    let map = parsed.as_object().unwrap();
    assert_eq!(map.len(), 3, "{parsed}");
    assert!(map["ok"].is_boolean(), "{parsed}");
    assert!(matches!(map["kind"].as_str(), Some("a" | "b")), "{parsed}");
    assert!(map["count"].is_i64(), "{parsed}");

    // 3. Custom GBNF grammar on /v1/completions
    let gbnf_ans = post(
        address,
        "/v1/completions",
        json!({
            "prompt": "answer:",
            "max_tokens": 16,
            "temperature": 0,
            "grammar": "root ::= (\"yes\" | \"no\") \"-\" [0-9] [0-9]"
        }),
    );
    assert_eq!(gbnf_ans.status, 200, "{}", gbnf_ans.body);
    let out = gbnf_ans.json()["choices"][0]["text"].as_str().unwrap().to_string();
    let (head, tail) = out.split_once('-').unwrap_or_else(|| panic!("bad grammar output: {out:?}"));
    assert!(matches!(head, "yes" | "no"), "{out:?}");
    assert_eq!(tail.len(), 2, "{out:?}");
    assert!(tail.bytes().all(|b| b.is_ascii_digit()), "{out:?}");
    // Tokens by their number: 256 is "he".
    let by_token = json!({"prompt": "answer:", "max_tokens": 16, "grammar": "root ::= <[256]> \"-\" <[256]>"});
    assert_eq!(post(address, "/v1/completions", by_token).json()["choices"][0]["text"], "he-he");

    // 4. vLLM's option, in each path.
    let ask = |path: &str, mut body: Json, wanted: Json| {
        body["structured_outputs"] = wanted;
        body["temperature"] = 0.into();
        let answer = post(address, path, body);
        assert_eq!(answer.status, 200, "{}", answer.body);
        answer.json()
    };
    for (wanted, fits) in [
        (json!({"choice": ["sí", "no"], "disable_any_whitespace": false}), &(|t: &str| ["sí", "no"].contains(&t)) as &dyn Fn(&str) -> bool),
        (json!({"regex": r"^\d{3}-[á-ú]$", "json": null}), &|t| t.len() == 6 && t[..3].parse::<u16>().is_ok() && t[3..].starts_with('-')),
        (json!({"grammar": "root ::= \"x\" [0-9]"}), &|t| t.len() == 2 && t.starts_with('x')),
        (json!({"json": {"enum": ["a", 1]}}), &|t| ["\"a\"", "1"].contains(&t)),
        (json!({"json": "{\"const\": null}"}), &|t| t == "null"),
    ] {
        let user = json!([{"role": "user", "content": "hi"}]);
        let texts = [
            ask("/v1/completions", json!({"prompt": "hi", "max_tokens": 16}), wanted.clone())["choices"][0]["text"].clone(),
            ask("/v1/chat/completions", json!({"messages": user}), wanted.clone())["choices"][0]["message"]["content"].clone(),
            ask("/v1/responses", json!({"input": "hi"}), wanted.clone())["output"][0]["content"][0]["text"].clone(),
            ask("/completion", json!({"prompt": "hi", "n_predict": 16}), wanted.clone())["content"].clone(),
        ];
        assert!(texts.iter().all(|t| t.as_str().is_some_and(fits)), "{wanted}: {texts:?}");
    }

    // 5. The only token that the grammar takes is forbidden: an error, not another token.
    let stuck = json!({"prompt": "a", "n_predict": 4, "grammar": "root ::= \"yz\"", "logit_bias": [[122, false]]});
    let stuck = post(address, "/completion", stuck);
    assert_eq!(stuck.status, 500, "{}", stuck.body);
    assert!(stuck.body.contains("no token of the model can come next"), "{}", stuck.body);
}

#[test]
fn tools_and_tool_choice() {
    let (address, _) = start("tools", 2, None);
    let tools = json!([
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "unit": {"type": "string", "enum": ["c", "f"]}
                    },
                    "required": ["unit"],
                    "additionalProperties": false
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "get_time",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "utc": {"type": "boolean"}
                    },
                    "required": ["utc"],
                    "additionalProperties": false
                }
            }
        }
    ]);
    let messages = json!([{"role": "user", "content": "weather"}]);

    // 1. Named tool_choice (non-streaming and streaming).
    for stream in [false, true] {
        let ans = post(
            address,
            "/v1/chat/completions",
            json!({
                "messages": messages,
                "max_completion_tokens": 64,
                "temperature": 0,
                "tools": tools,
                "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
                "stream": stream
            }),
        );
        assert_eq!(ans.status, 200, "{}", ans.body);
        if !stream {
            let v = ans.json();
            let choice = &v["choices"][0];
            assert_eq!(choice["finish_reason"], "tool_calls", "{v}");
            let calls = choice["message"]["tool_calls"].as_array().unwrap();
            assert_eq!(calls.len(), 1);
            assert_eq!(calls[0]["type"], "function");
            assert_eq!(calls[0]["function"]["name"], "get_weather");
            let args: Json = serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
            assert!(matches!(args["unit"].as_str(), Some("c" | "f")), "{args}");
        } else {
            let events = ans.events();
            // The arguments come as they are written.
            let calls: Vec<&Json> = events.iter().map(|e| &e["choices"][0]["delta"]["tool_calls"][0]).filter(|c| c.is_object()).collect();
            assert!(calls.len() > 3, "{events:?}");
            assert!(calls.iter().all(|call| call["index"] == 0));
            assert_eq!((&calls[0]["type"], &calls[0]["function"]["name"]), (&json!("function"), &json!("get_weather")));
            assert!(calls[0]["id"].is_string() && calls[1..].iter().all(|call| call["id"].is_null()));
            let args: String = calls.iter().map(|call| call["function"]["arguments"].as_str().unwrap()).collect();
            let args: Json = serde_json::from_str(&args).unwrap();
            assert!(matches!(args["unit"].as_str(), Some("c" | "f")), "{args}");
            assert_eq!(events.last().unwrap()["choices"][0]["finish_reason"], "tool_calls");
        }
    }

    // 2. tool_choice: "required" chooses one of the declared tools.
    let req = post(
        address,
        "/v1/chat/completions",
        json!({
            "messages": messages,
            "max_completion_tokens": 64,
            "temperature": 0,
            "tools": tools,
            "tool_choice": "required"
        }),
    );
    assert_eq!(req.status, 200, "{}", req.body);
    let v = req.json();
    assert_eq!(v["choices"][0]["finish_reason"], "tool_calls", "{v}");
    let name = v["choices"][0]["message"]["tool_calls"][0]["function"]["name"].as_str().unwrap();
    assert!(matches!(name, "get_weather" | "get_time"), "{name}");

    // 3. Follow-up turn with role: "tool" and tool_choice: "none".
    let followup = post(
        address,
        "/v1/chat/completions",
        json!({
            "messages": [
                {"role": "user", "content": "weather"},
                {"role": "assistant", "content": null, "tool_calls": v["choices"][0]["message"]["tool_calls"]},
                {"role": "tool", "tool_call_id": "call_1", "content": "{\"temp\": 22}"}
            ],
            "max_completion_tokens": 8,
            "temperature": 0,
            "tools": tools,
            "tool_choice": "none"
        }),
    );
    assert_eq!(followup.status, 200, "{}", followup.body);
    assert!(followup.json()["choices"][0]["message"].get("tool_calls").is_none());
}

/// With tools at hand, a text comes as it is written, and it is the one of an answer that is not in parts.
#[test]
fn a_text_with_tools_comes_in_parts() {
    let (address, _) = start("tools-stream", 2, None);
    let tools = json!([{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]);
    let mut body = json!({"messages": [{"role": "user", "content": "hi"}], "tools": tools, "max_tokens": 30,
        "temperature": 0, "logprobs": true, "n": 2});
    let whole = post(address, "/v1/chat/completions", body.clone()).json();
    body["stream"] = true.into();
    let events = post(address, "/v1/chat/completions", body).events();
    for index in 0..2 {
        let of = |e: &&Json| e["choices"][0]["index"] == index;
        let (mut text, mut logprobs, mut pieces) = (String::new(), Vec::new(), 0);
        for event in events.iter().filter(of) {
            let one = &event["choices"][0];
            let new = one["delta"]["content"].as_str().unwrap_or_default();
            pieces += usize::from(!new.is_empty());
            text += new;
            logprobs.extend(one["logprobs"]["content"].as_array().into_iter().flatten().cloned());
        }
        let want = &whole["choices"][index];
        assert_eq!(text, want["message"]["content"]);
        // The prompt was in the cache only for one of the two, which moves the last bits: the tokens are the same.
        let bytes = |all: &[Json]| -> Vec<Json> { all.iter().map(|one| one["bytes"].clone()).collect() };
        assert_eq!(bytes(&logprobs), bytes(want["logprobs"]["content"].as_array().unwrap()));
        assert_eq!(logprobs.len(), 30);
        assert!(pieces > 5, "{pieces} pieces of {text:?}");
        assert_eq!(events.iter().rfind(of).unwrap()["choices"][0]["finish_reason"], want["finish_reason"]);
    }
}

/// The message that the events of a stream make, put together as Anthropic's clients do.
fn together(answer: &Answer) -> Json {
    let mut all = Json::Null;
    let mut open = None;
    let mut input = String::new();
    let mut events = answer.body.split_terminator("\n\n").map(|event| {
        let (name, data) = event.split_once('\n').unwrap();
        let data: Json = serde_json::from_str(data.strip_prefix("data: ").unwrap()).unwrap();
        assert_eq!(name.strip_prefix("event: "), data["type"].as_str());
        data
    });
    for event in events.by_ref() {
        match event["type"].as_str().unwrap() {
            "message_start" => {
                assert!(all.is_null());
                all = event["message"].clone();
            }
            "content_block_start" => {
                assert_eq!(open.replace(event["index"].clone()), None);
                let content = all["content"].as_array_mut().unwrap();
                assert_eq!(event["index"], content.len());
                content.push(event["content_block"].clone());
            }
            "content_block_delta" => {
                assert_eq!(open.as_ref(), Some(&event["index"]));
                let block = all["content"].as_array_mut().unwrap().last_mut().unwrap();
                let delta = &event["delta"];
                match delta["type"].as_str().unwrap() {
                    "text_delta" => block["text"] = (block["text"].as_str().unwrap().to_string() + delta["text"].as_str().unwrap()).into(),
                    "input_json_delta" => input += delta["partial_json"].as_str().unwrap(),
                    other => panic!("{other}"),
                }
            }
            "content_block_stop" => {
                assert_eq!(open.take(), Some(event["index"].clone()));
                if !input.is_empty() {
                    all["content"].as_array_mut().unwrap().last_mut().unwrap()["input"] = serde_json::from_str(&std::mem::take(&mut input)).unwrap();
                }
            }
            "message_delta" => {
                for name in ["stop_reason", "stop_sequence"] {
                    all[name] = event["delta"][name].clone();
                }
                all["usage"] = event["usage"].clone();
            }
            "message_stop" => break,
            other => panic!("{other}"),
        }
    }
    assert!(events.next().is_none() && open.is_none());
    all
}

#[test]
fn messages_of_anthropic() {
    let (address, want) = start("anthropic", 2, None);
    // Whole and in parts it is the same.
    let ask = |body: Json| {
        let answer = post(address, "/v1/messages", body.clone());
        assert_eq!(answer.status, 200, "{}", answer.body);
        let whole = answer.json();
        let mut body = body;
        body["stream"] = true.into();
        let mut parts = together(&post(address, "/v1/messages", body));
        assert_ne!(whole["id"], parts["id"]);
        assert_eq!(whole["usage"]["output_tokens"], parts["usage"]["output_tokens"]);
        for name in ["id", "usage"] {
            parts[name] = whole[name].clone();
        }
        for (a, b) in whole["content"].as_array().unwrap().iter().zip(parts["content"].as_array_mut().unwrap()) {
            if a["type"] == "tool_use" {
                assert_ne!(a["id"], b["id"]);
                b["id"] = a["id"].clone();
            }
        }
        assert_eq!(whole, parts);
        whole
    };
    let base = json!({"model": "any", "max_tokens": 12, "temperature": 0, "system": [{"type": "text", "text": "be"}],
        "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]});
    let with = |more: Json| {
        let mut body = base.clone();
        body.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        body
    };
    let text = want("<system>be<user>hi<a>", 12);
    let first = ask(base.clone());
    assert_eq!(first["content"], json!([{"type": "text", "text": text}]));
    assert_eq!((&first["type"], &first["role"], &first["model"]), (&json!("message"), &json!("assistant"), &json!("small")));
    assert_eq!((&first["stop_reason"], &first["stop_sequence"]), (&json!("max_tokens"), &Json::Null));
    let count = post(address, "/v1/messages/count_tokens", base.clone()).json();
    let usage = &ask(base.clone())["usage"];
    let read = usage["input_tokens"].as_u64().unwrap() + usage["cache_read_input_tokens"].as_u64().unwrap();
    assert_eq!((count, usage["output_tokens"].as_u64()), (json!({"input_tokens": read}), Some(12)));
    assert_ne!(usage["cache_read_input_tokens"], 0);

    // Its first three characters may be the same, and then nothing is left.
    let word: String = text.chars().skip(5).take(3).collect();
    let stopped = ask(with(json!({"stop_sequences": [word]})));
    assert_eq!((&stopped["stop_reason"], &stopped["stop_sequence"]), (&json!("stop_sequence"), &json!(word)));
    assert_eq!(stopped["content"][0]["text"].as_str().unwrap_or(""), &text[..text.find(&word).unwrap()]);

    let tools = json!([{"name": "get_weather", "description": "Get weather", "input_schema": {"type": "object",
        "properties": {"unit": {"type": "string", "enum": ["c", "f"]}}, "required": ["unit"], "additionalProperties": false}}]);
    // With tools at hand, a text is still a text.
    assert_eq!(ask(with(json!({"tools": tools})))["content"], first["content"]);
    let mut called = Json::Null;
    for choice in [json!({"type": "any"}), json!({"type": "tool", "name": "get_weather"})] {
        called = ask(with(json!({"tools": tools, "tool_choice": choice, "max_tokens": 64})));
        assert_eq!(called["stop_reason"], "tool_use");
        assert_eq!((called["content"].as_array().unwrap().len(), &called["content"][0]["name"]), (1, &json!("get_weather")));
        assert!(["c", "f"].iter().any(|unit| called["content"][0]["input"] == json!({"unit": unit})), "{called}");
    }
    let result = json!({"type": "tool_result", "tool_use_id": called["content"][0]["id"], "content": "22"});
    let next = with(json!({"tools": tools, "messages": [{"role": "user", "content": "hi"},
        {"role": "assistant", "content": called["content"]}, {"role": "user", "content": [result, {"type": "text", "text": "so"}]}]}));
    // The template gets the arguments as an object, not as a text.
    let unit = called["content"][0]["input"]["unit"].as_str().unwrap();
    let text = format!("<system>be<user>hi<assistant>{{\"unit\": \"{unit}\"}}<tool>22<user>so<a>");
    assert_eq!(ask(next)["content"][0]["text"], want(&text, 12));

    for (path, wrong, status) in [
        ("/v1/messages", json!({"messages": [{"role": "user", "content": [{"type": "image"}]}]}), 400),
        ("/v1/messages", with(json!({"max_tokens": 0})), 400),
        ("/v1/messages/count_tokens", json!({}), 400),
    ] {
        let answer = post(address, path, wrong);
        assert_eq!((answer.status, &answer.json()["type"]), (status, &json!("error")), "{}", answer.body);
        assert_eq!(answer.json()["error"]["type"], "invalid_request_error");
    }
    assert_eq!(send(address, &request("GET", "/v1/messages", "", "")).status, 405);
    let (closed, _) = start("anthropic-key", 1, Some("secret"));
    let wrong = post(closed, "/v1/messages?beta=true", base.clone());
    assert_eq!((wrong.status, &wrong.json()["error"]["type"]), (401, &json!("authentication_error")));
    let text = request("POST", "/v1/messages?beta=true", "X-Api-Key: secret\r\n", &base.to_string());
    assert_eq!(send(closed, &text).status, 200);
}

#[test]
fn metrics_of_prometheus() {
    let (address, _) = start("metrics", 2, Some("secret"));
    let auth = "Authorization: Bearer secret\r\n";
    let get = |headers: &str| send(address, &request("GET", "/metrics", headers, ""));
    assert_eq!(get("").status, 401);
    let of = |name: &str| -> f64 {
        let answer = get(auth);
        assert_eq!(answer.status, 200);
        let line = answer.body.lines().find_map(|l| l.strip_prefix(&format!("llamacpp:{name} ")));
        line.unwrap_or_else(|| panic!("no {name}")).parse().unwrap()
    };
    assert_eq!((of("prompt_tokens_total"), of("requests_deferred")), (0.0, 0.0));
    let body = json!({"prompt": vec![5; 40], "max_tokens": 6, "ignore_eos": true}).to_string();
    let mut cached = 0;
    for _ in 0..2 {
        let answer = send(address, &request("POST", "/v1/completions", auth, &body)).json();
        assert_eq!(answer["usage"]["completion_tokens"], 6);
        cached += answer["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap();
    }
    assert!(cached > 0);
    assert_eq!(of("prompt_tokens_cached_total"), cached as f64);
    assert_eq!(of("prompt_tokens_total"), (80 - cached) as f64);
    // The last token of a text does not go through the model.
    assert_eq!((of("tokens_predicted_total"), of("n_decode_total"), of("n_tokens_max")), (12.0, 12.0, 45.0));
    assert!(of("prompt_seconds_total") > 0.0 && of("tokens_predicted_seconds_total") > 0.0);
}

/// A model that cannot go back to any position goes back to the end of the last message of the user.
#[test]
fn conversations_with_a_linear_state() {
    let (address, where_) = channel();
    std::thread::spawn(move || {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/small-qwen35");
        let wish = Wish { path, template: Some(TEMPLATE.into()), ..Wish::default() };
        let options = Options { setup: device(), parallel: 1, context: Some(512), ..Options::default() };
        let first = options.load(&wish).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        address.send(listener.local_addr().unwrap()).unwrap();
        serve(&listener, &options, Some(first)).unwrap();
    });
    let address = where_.recv().unwrap();
    let user = json!({"role": "user", "content": "tell me something long enough"});
    let next = json!([user, {"role": "assistant", "content": "not what it wrote"}, {"role": "user", "content": "more"}]);
    let mut kept = 0;
    for messages in [json!([user]), next] {
        let body = json!({"messages": messages, "max_tokens": 5, "temperature": 0, "add_generation_prompt": false});
        let count = post(address, "/v1/chat/completions/input_tokens", body.clone()).json()["input_tokens"].clone();
        let mut body = body;
        body["add_generation_prompt"] = true.into();
        let answer = post(address, "/v1/chat/completions", body);
        assert_eq!(answer.status, 200, "{}", answer.body);
        assert_eq!(answer.json()["usage"]["prompt_tokens_details"]["cached_tokens"], kept);
        kept = count.as_u64().unwrap();
        assert!(kept > 16);
    }
    // Another conversation goes on from the end of the same system and tools.
    let ask = |system: &str, user: &str| {
        let messages = json!([{"role": "system", "content": system}, {"role": "user", "content": user}]);
        let body = json!({"messages": messages, "max_tokens": 5, "temperature": 0});
        let said = post(address, "/v1/chat/completions", body).json();
        let cached = said["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap();
        (cached, said["choices"][0]["message"]["content"].clone())
    };
    let system = "a system that says how to answer, and is always the same";
    let (none, exact) = ask(system, "who are you?");
    assert!(none < 16);
    let (cached, _) = ask(system, "another thing");
    assert!(cached as usize > 16, "{cached}");
    assert_eq!(ask(system, "who are you?"), (cached, exact));
}

/// The response that ends a stream of `/v1/responses`, which must be the one that its events tell.
fn told(answer: &Answer) -> Json {
    let (mut output, mut text, mut last) = (Vec::new(), String::new(), Json::Null);
    let mut item = Json::Null;
    for (i, event) in answer.body.split_terminator("\n\n").enumerate() {
        let (name, data) = event.split_once('\n').unwrap();
        let event: Json = serde_json::from_str(data.strip_prefix("data: ").unwrap()).unwrap();
        let kind = event["type"].as_str().unwrap();
        assert_eq!((name.strip_prefix("event: ").unwrap(), &event["sequence_number"]), (kind, &json!(i)));
        if kind.starts_with("response.output") || kind.starts_with("response.function") {
            assert_eq!(event["output_index"], output.len());
        }
        match kind {
            "response.created" => assert_eq!((i, &event["response"]["status"]), (0, &json!("in_progress"))),
            "response.output_item.added" => item = event["item"].clone(),
            "response.output_text.delta" | "response.function_call_arguments.delta" => {
                assert_eq!(event["item_id"], item["id"]);
                text += event["delta"].as_str().unwrap();
            }
            "response.output_item.done" => {
                let done = event["item"].clone();
                let whole = if done["type"] == "message" { &done["content"][0]["text"] } else { &done["arguments"] };
                assert_eq!((whole, &done["id"]), (&json!(std::mem::take(&mut text)), &item["id"]));
                output.push(done);
            }
            _ => {}
        }
        last = event;
    }
    assert_eq!(last["response"]["output"], json!(output));
    assert_eq!(last["type"], format!("response.{}", last["response"]["status"].as_str().unwrap()));
    last["response"].clone()
}

#[test]
fn responses_of_openai() {
    let (address, want) = start("responses", 2, None);
    // Whole and in parts it is the same.
    let ask = |body: Json| {
        let answer = post(address, "/v1/responses", body.clone());
        assert_eq!(answer.status, 200, "{}", answer.body);
        let mut body = body;
        body["stream"] = true.into();
        let parts = told(&post(address, "/responses", body));
        let whole = answer.json();
        assert_eq!(whole["output"].as_array().unwrap().len(), parts["output"].as_array().unwrap().len());
        for (a, b) in whole["output"].as_array().unwrap().iter().zip(parts["output"].as_array().unwrap()) {
            for name in ["type", "content", "arguments", "status", "name"] {
                assert_eq!(a[name], b[name]);
            }
        }
        for name in ["status", "incomplete_details", "tools"] {
            assert_eq!(whole[name], parts[name]);
        }
        whole
    };
    let base = json!({"model": "any", "instructions": "be", "input": "hi", "max_output_tokens": 12, "temperature": 0});
    let with = |more: Json| {
        let mut body = base.clone();
        body.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        body
    };
    let first = ask(base.clone());
    let text = want("<system>be<user>hi<a>", 12);
    assert_eq!(first["output"][0]["content"][0]["text"], text);
    assert_eq!((&first["object"], &first["status"], &first["temperature"]), (&json!("response"), &json!("incomplete"), &json!(0.0)));
    assert_eq!(first["incomplete_details"], json!({"reason": "max_output_tokens"}));
    let count = post(address, "/v1/responses/input_tokens", base.clone()).json();
    let usage = &first["usage"];
    assert_eq!((&count["input_tokens"], &usage["output_tokens"]), (&usage["input_tokens"], &json!(12)));
    assert_eq!(usage["output_tokens_details"]["reasoning_tokens"], 0);

    let tools = json!([{"type": "function", "name": "get_weather", "parameters": {"type": "object",
        "properties": {"unit": {"type": "string", "enum": ["c", "f"]}}, "required": ["unit"], "additionalProperties": false}}]);
    let choice = json!({"type": "function", "name": "get_weather"});
    let called = ask(with(json!({"tools": tools, "tool_choice": choice, "max_output_tokens": 64})));
    assert_eq!((&called["status"], &called["incomplete_details"]), (&json!("completed"), &Json::Null));
    let call = &called["output"][0];
    assert_eq!((&call["type"], &call["name"]), (&json!("function_call"), &json!("get_weather")));
    let args: Json = serde_json::from_str(call["arguments"].as_str().unwrap()).unwrap();
    let unit = args["unit"].as_str().unwrap();
    // The items of the answer go in the next request as they came.
    let input = json!([{"role": "user", "content": "hi"}, call, {"type": "function_call_output", "call_id": call["call_id"], "output": "22"}]);
    let prompt = format!("<system>be<user>hi<assistant>{{\"unit\": \"{unit}\"}}<tool>22<a>");
    let next = ask(with(json!({"input": input, "tools": tools})));
    assert_eq!(next["output"][0]["content"][0]["text"], want(&prompt, 12));

    for wrong in [json!({"input": []}), with(json!({"previous_response_id": "resp_1"})), with(json!({"tools": [{"type": "web_search"}]}))] {
        let answer = post(address, "/v1/responses", wrong);
        assert_eq!((answer.status, &answer.json()["error"]["type"]), (400, &json!("invalid_request_error")), "{}", answer.body);
    }
}

/// The parts of a stream of llama.cpp, which has no `[DONE]`.
fn parts(answer: &Answer) -> Vec<Json> {
    assert!(answer.headers.contains("content-type: text/event-stream"), "{}", answer.headers);
    let one = |l: &str| serde_json::from_str(l.strip_prefix("data: ").unwrap()).unwrap();
    answer.body.split_terminator("\n\n").map(one).collect()
}

#[test]
fn completions_of_llama() {
    let (address, want) = start("llama", 2, None);
    let ask = |more: Json| {
        let mut body = json!({"prompt": "hello", "n_predict": 20, "temperature": 0});
        body.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        post(address, "/completion", body)
    };
    let text = want("hello", 20);
    let whole = ask(json!({"return_tokens": true, "n_probs": 2})).json();
    assert_eq!(whole["content"], text);
    assert_eq!((&whole["stop"], &whole["prompt"], &whole["model"]), (&json!(true), &json!("hello"), &json!("small")));
    let count = whole["tokens_predicted"].as_u64().unwrap() as usize;
    assert_eq!(whole["tokens"].as_array().unwrap().len(), count);
    assert_eq!(whole["timings"]["predicted_n"], count);
    assert_eq!(whole["generation_settings"]["n_predict"], 20);
    let probs = whole["completion_probabilities"].as_array().unwrap();
    assert_eq!(probs.len(), count);
    // Greedy takes the most likely one.
    assert!(probs.iter().all(|p| p["id"] == p["top_logprobs"][0]["id"] && p["top_logprobs"][1]["logprob"].is_number()));
    assert_eq!(ask(json!({})).json()["tokens"], json!([]));

    let events = parts(&ask(json!({"stream": true})));
    let (last, rest) = events.split_last().unwrap();
    assert_eq!(rest.iter().map(|e| e["content"].as_str().unwrap()).collect::<String>(), text);
    let tokens: Vec<_> = rest.iter().flat_map(|e| e["tokens"].as_array().unwrap().clone()).collect();
    assert_eq!(Json::from(tokens), whole["tokens"]);
    assert!(rest.iter().all(|e| e["stop"] == false));
    assert_eq!((&last["stop"], &last["content"], &last["stop_type"]), (&json!(true), &json!(""), &whole["stop_type"]));

    let word: String = text.chars().skip(5).take(2).collect();
    let cut = ask(json!({"stop": [word]})).json();
    assert_eq!(cut["content"], text[..text.find(&word).unwrap()]);
    assert_eq!((&cut["stop_type"], &cut["stopping_word"]), (&json!("word"), &json!(word)));

    // Without a limit it fills the context, and an end that is forbidden never comes.
    let full = ask(json!({"n_predict": -1, "ignore_eos": true, "response_fields": ["truncated", "stop_type", "generation_settings/top_k", "no"]}));
    assert_eq!(full.json(), json!({"truncated": true, "stop_type": "limit", "generation_settings/top_k": 40}));
    let nothing = ask(json!({"n_predict": 0})).json();
    assert_eq!((&nothing["content"], &nothing["tokens_predicted"]), (&json!(""), &json!(0)));

    // Several prompts give a list; texts and tokens together are one.
    let several = ask(json!({"prompt": ["hello", [104, "i"], {"prompt_string": "42"}]})).json();
    let texts: Vec<_> = several.as_array().unwrap().iter().map(|a| a["content"].clone()).collect();
    assert_eq!(texts, [text.clone(), want("hi", 20), want("42", 20)]);
    assert_eq!(ask(json!({"prompt": [104, "i"]})).json()["content"], want("hi", 20));

    // What clients send although it asks for nothing.
    let defaults = json!({"mirostat": 0, "typical_p": 1.0, "xtc_probability": 0, "dry_multiplier": 0, "repeat_penalty": 1.0,
        "cache_prompt": true, "id_slot": -1, "grammar": "", "logit_bias": [], "lora": [], "top_k": -1, "stop": []});
    assert_eq!(ask(defaults).json()["content"], text);
    let first = whole["tokens"][0].clone();
    let other = ask(json!({"logit_bias": [[first, false]], "return_tokens": true})).json();
    assert!(!other["tokens"].as_array().unwrap().contains(&first));
    for wrong in [
        json!({"mirostat": 0.5}),
        json!({"adaptive_target": 0.5}),
        json!({"typical_p": "x"}),
        json!({"dry_sequence_breakers": "x"}),
        json!({"samplers": ["infill"]}),
        json!({"grammar": "root ::= \"a\"", "grammar_lazy": true}),
        json!({"grammar": "root ::= \"a\"", "grammar_lazy": true, "grammar_triggers": []}),
        json!({"grammar": "root ::= \"a\"", "grammar_lazy": true, "grammar_triggers": [{"type": 1, "value": "a"}]}),
        json!({"grammar": "root ::= \"a\"", "grammar_lazy": true, "grammar_triggers": [{"type": 2, "value": "a(?=b)"}]}),
        json!({"preserved_tokens": "a"}),
        json!({"reasoning_budget_tokens": -2}),
        json!({"reasoning_budget_message": 1}),
        json!({"reasoning_budget_start_tag": "<x>"}),
        json!({"lora": [{"id": 0, "scale": 1.0}]}),
        json!({"n_predict": -2}),
        json!({"repeat_penalty": 0}),
        json!({"prompt": null}),
        json!({"prompt": ""}),
        json!({"prompt": [259]}),
        json!({"prompt": {"prompt_string": "a", "multimodal_data": ["x"]}}),
        json!({"grammar": "root ::= \"a\"", "json_schema": {}}),
        json!({"json_schema": {}, "structured_outputs": {"choice": ["a"]}}),
        json!({"structured_outputs": {"choice": ["a"], "regex": "a"}}),
        json!({"structured_outputs": {}}),
        json!({"structured_outputs": {"choice": []}}),
        json!({"structured_outputs": {"choice": [1]}}),
        json!({"structured_outputs": {"regex": "(a"}}),
        json!({"structured_outputs": {"regex": 1}}),
        json!({"structured_outputs": {"structural_tag": "{}"}}),
        json!({"guided_choice": ["a"]}),
        json!({"logit_bias": [[9999, 1]]}),
    ] {
        let answer = ask(wrong.clone());
        assert_eq!(answer.status, 400, "{wrong}: {}", answer.body);
        assert_eq!(answer.json()["error"]["code"], 400);
    }

    // The steps of sampling, in the order of the request. Without temperature some still change the text.
    let given = json!({"ignore_eos": true, "samplers": ["temperature", "dry", "top-k"], "typical_p": 0.5, "min_keep": 2,
        "mirostat_tau": 4.0, "dry_multiplier": 0, "dry_sequence_breakers": ["."]});
    let settings = ask(given.clone()).json()["generation_settings"].clone();
    assert_eq!(settings["samplers"], json!(["temperature", "dry", "top_k"]));
    for name in ["typical_p", "min_keep", "mirostat_tau", "dry_sequence_breakers"] {
        assert_eq!(settings[name], given[name], "{name}");
    }
    let tokens = |more: Json| -> Vec<u64> {
        let mut body = json!({"n_predict": 60, "ignore_eos": true, "return_tokens": true});
        body.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        serde_json::from_value(ask(body).json()["tokens"].clone()).unwrap()
    };
    let twice = |t: &[u64]| t.windows(3).enumerate().any(|(i, w)| t[..i + 2].windows(3).any(|v| v == w));
    assert!(twice(&tokens(json!({}))));
    assert!(!twice(&tokens(json!({"dry_multiplier": 1e6, "dry_sequence_breakers": []}))));
    for more in [json!({"mirostat": 2}), json!({"xtc_probability": 1, "xtc_threshold": 0.01}), json!({"dynatemp_range": 0.7})] {
        let mut more = more;
        more.as_object_mut().unwrap().extend(json!({"temperature": 0.8, "seed": 3}).as_object().unwrap().clone());
        assert_eq!(tokens(more.clone()), tokens(more.clone()), "{more}");
    }
}

/// What a text repeats is guessed, and it comes out the same. A model that cannot go back is not loaded with that.
#[test]
fn guesses_without_a_model() {
    let (_, want) = start("no-guesses", 1, None);
    let (address, where_) = channel();
    std::thread::spawn(move || {
        let options = Options { setup: device(), parallel: 2, context: Some(512), ngram: Some((1, 8)), ..Options::default() };
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/small-qwen35");
        let why = options.load(&Wish { path, ..Wish::default() }).err().unwrap().to_string();
        assert!(why.contains("n-grams"), "{why}");
        let dir = Dir::new("guesses");
        write(&dir, 2);
        let first = options.load(&Wish { path: dir.0.clone(), ..Wish::default() }).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        address.send(listener.local_addr().unwrap()).unwrap();
        serve(&listener, &options, Some(first)).unwrap();
    });
    let address = where_.recv().unwrap();
    for prompt in ["hello", "hello hello hello", "one two one two one"] {
        let body = json!({"prompt": prompt, "max_tokens": 60, "temperature": 0});
        assert_eq!(post(address, "/v1/completions", body).json()["choices"][0]["text"], want(prompt, 60), "{prompt}");
    }
    let text = send(address, &request("GET", "/metrics", "", "")).body;
    let drafted = text.lines().find_map(|l| l.strip_prefix("llamacpp:spec_decode_num_draft_tokens_total "));
    assert!(drafted.unwrap().parse::<f64>().unwrap() > 0.0, "{text}");
}

/// The adapters of the server, with their strengths or with others for a text or for all.
#[test]
fn adapters() {
    let (address, want) = start_all("adapters", 2, None, json!({}), Some(0.5));
    let (_, plain) = start("no-adapters", 1, None);
    assert_ne!(want("hello", 20), plain("hello", 20));
    let all = send(address, &request("GET", "/lora-adapters", "", "")).json();
    assert_eq!((all.as_array().unwrap().len(), &all[0]["id"], &all[0]["scale"]), (1, &json!(0), &json!(0.5)));
    let ask = |lora: Json| {
        post(address, "/completion", json!({"prompt": "hello", "n_predict": 20, "temperature": 0, "lora": lora}))
    };
    for same in [json!(null), json!([]), json!([{"id": 0, "scale": 0.5}])] {
        let answer = ask(same.clone()).json();
        assert_eq!(answer["content"], want("hello", 20), "{same}");
        assert_eq!(answer["generation_settings"]["lora"], json!([{"id": 0, "scale": 0.5}]));
    }
    // Another strength for one text, and for all those that come after.
    let half = |scale: Json| json!([{"id": 0, "scale": scale}]);
    let whole = start_all("whole-adapter", 1, None, json!({}), Some(2.0)).1("hello", 20);
    assert_ne!(whole, want("hello", 20));
    let other = ask(half(json!(2))).json();
    assert_eq!((&other["content"], &other["generation_settings"]["lora"]), (&json!(whole), &half(json!(2.0))));
    assert_eq!(ask(half(json!(0))).json()["content"], plain("hello", 20));
    assert_eq!(ask(json!([{"id": 1, "scale": 0}])).json()["content"], plain("hello", 20));
    let open_ai = json!({"prompt": "hello", "max_tokens": 20, "temperature": 0, "lora": half(json!(2))});
    assert_eq!(post(address, "/v1/completions", open_ai).json()["choices"][0]["text"], whole);
    assert_eq!(ask(json!([])).json()["content"], want("hello", 20));
    assert_eq!(post(address, "/lora-adapters", half(json!(2))).json(), json!({"success": true}));
    assert_eq!(ask(json!([])).json()["content"], whole);
    assert_eq!(send(address, &request("GET", "/lora-adapters", "", "")).json()[0]["scale"], 2.0);
    // One that is not named is off.
    assert_eq!(post(address, "/lora-adapters", json!([])).status, 200);
    assert_eq!(ask(json!(null)).json()["content"], plain("hello", 20));
    for wrong in [json!([{"id": 0}]), json!([{"id": 1, "scale": 0.5}]), json!([{"id": 0, "scale": 1e300}]), json!({"id": 0}), json!([1])] {
        assert_eq!(ask(wrong.clone()).status, 400, "{wrong}");
        assert_eq!(post(address, "/lora-adapters", wrong.clone()).status, 400, "{wrong}");
    }
}

/// Adapters that requests load, name as `model` and unload, only from their directory.
#[test]
fn adapters_while_it_runs() {
    let plain = start("no-later", 1, None).1;
    let with = |name, strength| start_all(name, 1, None, json!({}), Some(strength)).1;
    let (once, half) = (with("later-alone", 1.0), with("later-half", 0.5));
    // The same adapter at two strengths: one comes with the model and the other later.
    let both = with("later-both", 1.5);
    let (address, where_) = channel();
    std::thread::spawn(move || {
        let dir = Dir::new("later");
        write(&dir, 2);
        let loras = dir.0.join("loras");
        std::fs::create_dir(&loras).unwrap();
        let first = adapter(&dir, "mlp.down_proj", [64, 128], 0.5);
        std::fs::create_dir(loras.join("one")).unwrap();
        for file in ["adapter_model.safetensors", "adapter_config.json"] {
            std::fs::copy(first.path.join(file), loras.join("one").join(file)).unwrap();
        }
        #[cfg(unix)]
        std::os::unix::fs::symlink(&first.path, loras.join("link")).unwrap();
        std::fs::write(loras.join("broken.gguf"), b"GGUF\x03\0\0\0\xff\xff\xff\xff\xff\xff\xff\xff").unwrap();
        let options = Options { setup: device(), parallel: 4, context: Some(512), loras: Some(loras), ..Options::default() };
        let wish = Wish { path: dir.0.clone(), name: Some("small".into()), template: Some(TEMPLATE.into()), loras: vec![first], ..Wish::default() };
        let first = options.load(&wish).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        address.send((listener.local_addr().unwrap(), wish.loras[0].path.clone())).unwrap();
        serve(&listener, &options, Some(first)).unwrap();
    });
    let (address, outside) = where_.recv().unwrap();
    let load = |name: &str, path: &str| post(address, "/v1/load_lora_adapter", json!({"lora_name": name, "lora_path": path}));
    let unload = |name: &str| post(address, "/v1/unload_lora_adapter", json!({"lora_name": name})).status;
    let ask = |model: &str, more: Json| {
        let mut body = json!({"prompt": "hello", "max_tokens": 20, "temperature": 0, "model": model});
        body.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        post(address, "/v1/completions", body)
    };
    let text = |answer: Answer| answer.json()["choices"][0]["text"].as_str().unwrap_or_else(|| panic!("{}", answer.body)).to_string();
    assert_eq!(text(ask("small", json!({}))), half("hello", 20));
    assert_eq!(ask("one", json!({})).status, 404);
    // Nothing out of the directory, and nothing that says what is there.
    let outside = outside.to_string_lossy().into_owned();
    let whys = [&*outside, "/etc/passwd", "../adapter-mlp.down_proj", "link", "none"].map(|path| {
        let answer = load("one", path);
        assert_eq!(answer.status, 400, "{path}");
        answer.json()["error"]["message"].as_str().unwrap().replace(path, "")
    });
    assert!(whys.iter().all(|why| *why == whys[0]), "{whys:?}");
    for (name, path) in [("one", "broken.gguf"), ("one", "."), ("small", "one"), ("", "one")] {
        assert_eq!(load(name, path).status, 400, "{name} {path}");
    }
    assert_eq!(post(address, "/v1/load_lora_adapter", json!({"lora_name": "one"})).status, 400);
    assert_eq!(load("one", "one").status, 200);
    assert_eq!(load("one", "one").status, 400);
    let models = send(address, &request("GET", "/v1/models", "", "")).json();
    assert_eq!((&models["data"][1]["id"], &models["data"][1]["parent"]), (&json!("one"), &json!("small")));
    let answer = ask("one", json!({}));
    assert_eq!((text(ask("one", json!({}))), answer.json()["model"].as_str()), (both("hello", 20), Some("one")));
    assert_eq!(text(ask("one", json!({"lora": [{"id": 0, "scale": 0}]}))), once("hello", 20));
    assert_eq!(text(ask("small", json!({"lora": [{"id": 0, "scale": 0}]}))), plain("hello", 20));
    // All at once, in the same steps.
    std::thread::scope(|threads| {
        let (ask, text) = (&ask, &text);
        let all = ["one", "small", "one", "small"].map(|model| (model, threads.spawn(move || text(ask(model, json!({"max_tokens": 60}))))));
        for (model, got) in all {
            assert_eq!(got.join().unwrap(), if model == "one" { both("hello", 60) } else { half("hello", 60) });
        }
    });
    assert_eq!((unload("one"), unload("one"), ask("one", json!({})).status), (200, 404, 404));
    assert_eq!(text(ask("small", json!({}))), half("hello", 20));
    assert_eq!(load("one", "one").status, 200);
    assert_eq!(text(ask("one", json!({}))), both("hello", 20));
    // Only with a directory.
    let (other, _) = start("no-lora-dir", 1, None);
    assert_eq!(post(other, "/v1/load_lora_adapter", json!({"lora_name": "a", "lora_path": "a"})).status, 403);
}

/// What llama.cpp's clients send to the paths of OpenAI.
#[test]
fn options_of_llama_in_the_paths_of_openai() {
    let (address, want) = start("llama-openai", 1, None);
    let messages = json!([{"role": "user", "content": "hi"}]);
    for (path, start) in [
        ("/v1/completions", json!({"prompt": "hello", "temperature": 0})),
        ("/chat/completions", json!({"messages": messages, "temperature": 0})),
    ] {
        let ask = |more: Json| {
            let mut body = start.clone();
            body.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
            post(address, path, body)
        };
        let text = |a: Answer| {
            let choice = &a.json()["choices"][0];
            let text = choice["text"].as_str().or(choice["message"]["content"].as_str());
            text.unwrap_or_else(|| panic!("{}", a.body)).to_string()
        };
        let alone = want(if path == "/v1/completions" { "hello" } else { "<user>hi<a>" }, 20);
        let off = json!({"n_predict": 20, "mirostat": 0, "repeat_penalty": 1.0, "grammar": "", "seed": -1});
        assert_eq!(text(ask(off)), alone);
        // Strong enough to never write a token of the last ones twice.
        let new = text(ask(json!({"n_predict": 20, "repeat_penalty": 1e6, "ignore_eos": true})));
        assert_ne!(new, alone);
        assert_eq!(text(ask(json!({"n_predict": 20, "json_schema": {"const": "ok"}}))), "\"ok\"");
        for wrong in [json!({"mirostat": "x"}), json!({"samplers": ["other"]}), json!({"repeat_penalty": -1})] {
            let answer = ask(wrong.clone());
            assert_eq!(answer.status, 400, "{wrong}: {}", answer.body);
            assert!(answer.json()["error"]["code"].is_null());
        }
    }
}

#[test]
fn defaults_of_the_server() {
    let (address, want) = start_with("defaults", 1, None, json!({"temperature": 0, "n_predict": 7}));
    let ask = |path: &str, body: Json| post(address, path, body).json();
    assert_eq!(ask("/completion", json!({"prompt": "hello"}))["content"], want("hello", 7));
    assert_eq!(ask("/v1/completions", json!({"prompt": "hello"}))["choices"][0]["text"], want("hello", 7));
    // What a request says goes first, by any of its names.
    assert_eq!(ask("/v1/completions", json!({"prompt": "hello", "max_tokens": 3}))["choices"][0]["text"], want("hello", 3));
    let props = send(address, &request("GET", "/props", "", "")).json();
    assert_eq!(props["default_generation_settings"]["params"]["n_predict"], 7);

    // `--reverse-prompt`: an empty list is none.
    let all = want("hello", 7);
    let end = all.chars().nth(2).unwrap().to_string();
    let (address, _) = start_with("defaults-stop", 1, None, json!({"temperature": 0, "n_predict": 7, "stop": [end]}));
    let cut = all.split(&end).next().unwrap();
    for path in ["/completion", "/v1/completions"] {
        let text = |body: Json| {
            let said = post(address, path, body).json();
            said.get("content").unwrap_or(&said["choices"][0]["text"]).clone()
        };
        assert_eq!(text(json!({"prompt": "hello"})), cut);
        assert_eq!(text(json!({"prompt": "hello", "stop": []})), cut);
        assert_eq!(text(json!({"prompt": "hello", "stop": ["\u{1}no"]})), all);
    }
}

/// `n_cache_reuse`: what comes after a part that is gone, or another now, is not read again.
#[test]
fn parts_of_a_prompt() {
    let (start, old, page) = ("the start", " what goes away", " and a page that stays, of more than some tokens");
    let (first, second) = (format!("{start}{old}{page}"), format!("{start}{page}"));
    let (address, _) = start_with("parts", 1, None, json!({"temperature": 0, "n_predict": 1}));
    let cached = |path: &str, prompt: &str, more: Json| {
        let mut body = json!({"prompt": prompt});
        body.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        let said = post(address, path, body).json();
        said["timings"]["cache_n"].as_u64().or(said["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64()).unwrap_or_else(|| panic!("{said}"))
    };
    for path in ["/completion", "/v1/completions"] {
        let of = |more: Json| {
            cached(path, "\u{1}", json!({}));
            cached(path, &first, json!({}));
            cached(path, &second, more)
        };
        let less = of(json!({}));
        assert_eq!(of(json!({"n_cache_reuse": 0})), less);
        assert_eq!(of(json!({"n_cache_reuse": 16, "cache_prompt": false})), less);
        let more = of(json!({"n_cache_reuse": 16}));
        assert!(more >= less + 16, "{path}");
        cached(path, &first, json!({}));
        assert!(cached(path, &format!("{start} is new here{page}"), json!({"n_cache_reuse": 16})) >= less + 16, "{path}");
        assert_eq!(post(address, path, json!({"prompt": "a", "n_cache_reuse": -1})).status, 400);
    }
}

/// `n_indent` and `t_max_predict_ms`, with a grammar that says what the model writes.
#[test]
fn ends_of_code() {
    let (address, _) = start_with("ends", 2, None, json!({"temperature": 0}));
    let code = "f:\n  a\n \t b\n c\n  d\n";
    let grammar = format!("root ::= {}", json!(code));
    let ask = |extra: Json| {
        let mut body = json!({"prompt": "x", "grammar": grammar, "stop": ["c"]});
        body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        body
    };
    for (indent, want, stop) in [(0, "f:\n  a\n \t b\n ", "word"), (1, "f:\n  a\n \t b\n ", "word"),
        (2, "f:\n  a\n \t b\n ", "limit"), (3, "f:\n  ", "limit")]
    {
        let body = ask(json!({"n_indent": indent, "stop": if indent < 2 { vec!["c"] } else { vec![] }}));
        let whole = post(address, "/completion", body.clone()).json();
        assert_eq!((&whole["content"], &whole["stop_type"]), (&json!(want), &json!(stop)), "{indent}");
        let mut body = body;
        body["stream"] = true.into();
        let parts = post(address, "/completion", body).body;
        let parts: Vec<Json> = parts.split_terminator("\n\n").map(|l| serde_json::from_str(&l["data: ".len()..]).unwrap()).collect();
        assert_eq!(parts.iter().map(|p| p["content"].as_str().unwrap()).collect::<String>(), want);
        assert_eq!(parts.last().unwrap()["stop_type"], stop);
    }
    // The word goes first where the line would be cut before it.
    let both = post(address, "/completion", ask(json!({"n_indent": 2}))).json();
    assert_eq!((&both["stop_type"], &both["stopping_word"]), (&json!("word"), &json!("c")), "{both}");
    let chat = post(address, "/v1/completions", ask(json!({"n_indent": 3, "max_tokens": 99}))).json();
    assert_eq!((&chat["choices"][0]["text"], &chat["choices"][0]["finish_reason"]), (&json!("f:\n  "), &json!("length")));

    let grammar = format!("root ::= {}", json!("line\n".repeat(80)));
    let timed = post(address, "/completion", json!({"prompt": "x", "grammar": grammar, "t_max_predict_ms": 1})).json();
    let text = timed["content"].as_str().unwrap();
    assert!(text.ends_with('\n') && text.len() < 5 * 80, "{text:?}");
    assert_eq!(timed["stop_type"], "limit");
    let free = post(address, "/completion", json!({"prompt": "x", "grammar": grammar, "t_max_predict_ms": 0})).json();
    assert_eq!(free["content"], "line\n".repeat(80));
}

#[test]
fn probabilities_after_the_steps() {
    let (address, _) = start("drawn", 1, None);
    let ask = |extra: Json| {
        let mut body = json!({"prompt": "hello", "n_predict": 4, "n_probs": 5, "post_sampling_probs": true, "seed": 3});
        body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        let said = post(address, "/completion", body).json();
        assert_eq!(said["generation_settings"]["post_sampling_probs"], true);
        said["completion_probabilities"].as_array().unwrap().clone()
    };
    for one in ask(json!({"top_k": 3, "top_p": 1, "min_p": 0})) {
        let top = one["top_probs"].as_array().unwrap();
        let sum: f64 = top.iter().map(|t| t["prob"].as_f64().unwrap()).sum();
        assert!(top.len() == 3 && (sum - 1.0).abs() < 1e-5, "{one}");
        assert!(top.iter().any(|t| t["id"] == one["id"] && t["prob"] == one["prob"]), "{one}");
        assert!(one.get("logprob").is_none());
    }
    for one in ask(json!({"temperature": 0})) {
        assert_eq!((&one["prob"], one["top_probs"].as_array().unwrap().len()), (&json!(1.0), 1));
    }
}

/// What the model thinks goes apart in a conversation, unless it is asked for as it is.
#[test]
fn thinking_goes_apart() {
    let (address, _) = start("apart", 2, None);
    let written = "<think>\nwhy</think>\n\nyes";
    let tools = json!([{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]);
    let apart = (Some("why"), "yes");
    for (format, whole, stream) in [
        (Json::Null, apart, apart),
        (json!("deepseek"), apart, apart),
        (json!("deepseek-legacy"), apart, (None, written)),
        (json!("none"), (None, written), (None, written)),
    ] {
        for tools in [json!([]), tools.clone()] {
            let mut body = json!({"messages": [{"role": "user", "content": "a"}], "max_tokens": 99, "logprobs": true,
                "grammar": format!("root ::= {}", json!(written)), "tools": tools, "reasoning_format": format});
            let one = post(address, "/v1/chat/completions", body.clone()).json()["choices"][0].clone();
            assert_eq!((one["message"]["reasoning_content"].as_str(), one["message"]["content"].as_str().unwrap()), whole, "{format}: {one}");
            body["stream"] = true.into();
            let events = post(address, "/v1/chat/completions", body).events();
            let all = |key: &str| events.iter().filter_map(|e| e["choices"][0]["delta"][key].as_str()).collect::<String>();
            assert_eq!((Some(&all("reasoning_content")[..]).filter(|t| !t.is_empty()), &all("content")[..]), stream, "{format}");
            let logprobs: Vec<Json> = events.iter().filter_map(|e| e["choices"][0]["logprobs"]["content"].as_array()).flatten().cloned().collect();
            assert_eq!(json!(logprobs), one["logprobs"]["content"], "{format}");
        }
    }
    let wrong = json!({"messages": [{"role": "user", "content": "a"}], "reasoning_format": "x"});
    assert_eq!(post(address, "/v1/chat/completions", wrong).status, 400);
}

/// The thinking ends after so many tokens, in each path. The small model has no token for `<think>`, but several.
#[test]
fn reasoning_budget() {
    let (address, _) = start_with("budget", 2, None, json!({"temperature": 0, "reasoning_budget_message": ".", "logit_bias": {"120": 100}}));
    let text = |body: Json| {
        let said = post(address, "/v1/completions", body).json();
        said["choices"][0]["text"].as_str().unwrap_or_else(|| panic!("{said}")).to_string()
    };
    let whole = "xxx.</think>xxxx";
    let ids = post(address, "/tokenize", json!({"content": ".</think>"})).json()["tokens"].as_array().unwrap().len();
    for name in ["reasoning_budget_tokens", "thinking_budget_tokens"] {
        assert_eq!(text(json!({"prompt": "a<think>", "max_tokens": 3 + ids + 4, name: 3})), whole);
    }
    let zero = json!({"prompt": "a<think>", "n_predict": ids, "reasoning_budget_tokens": 0, "n_probs": 1});
    let zero = post(address, "/completion", zero).json();
    assert_eq!(zero["content"], ".</think>");
    assert_eq!(zero["generation_settings"]["reasoning_budget_tokens"], 0);
    // In a conversation, whose template ends in <a>, it does not think.
    let said = post(address, "/v1/chat/completions", json!({"messages": [{"role": "user", "content": "<think>"}], "max_tokens": 5, "reasoning_budget_tokens": 0}));
    assert_eq!(said.json()["choices"][0]["message"]["content"], "xxxxx");
    // Without limit, without thinking, and with a grammar that does not think.
    assert_eq!(text(json!({"prompt": "a<think>", "max_tokens": 9, "reasoning_budget_tokens": -1})), "xxxxxxxxx");
    assert_eq!(text(json!({"prompt": "a", "max_tokens": 9, "reasoning_budget_tokens": 0})), "xxxxxxxxx");
    let ruled = json!({"prompt": "a<think>", "max_tokens": 9, "reasoning_budget_tokens": 0, "grammar": "root ::= \"yes\""});
    assert_eq!(text(ruled), "yes");
}

#[test]
fn lazy_grammar() {
    let (address, want) = start_with("lazy", 2, None, json!({"temperature": 0, "max_tokens": 12}));
    let free = want("hello", 12);
    // The trigger is a letter that the model writes by itself after others.
    let (prompt, ids, at) = (b'a'..=b'z').find_map(|c| {
        let prompt = char::from(c).to_string();
        let said = post(address, "/completion", json!({"prompt": prompt, "n_predict": 12, "return_tokens": true})).json();
        let ids = said["tokens"].as_array().unwrap().clone();
        let letter = |id: &Json| {
            let text = post(address, "/detokenize", json!({"tokens": [id]})).json()["content"].clone();
            text.as_str().unwrap().bytes().all(|b| b.is_ascii_graphic())
        };
        let at = (1..ids.len()).find(|&i| !ids[..i].contains(&ids[i]) && letter(&ids[i]))?;
        Some((prompt, ids, at))
    }).unwrap();
    for path in ["/completion", "/v1/completions"] {
        let body = json!({"prompt": prompt, "n_predict": 12, "grammar": format!("root ::= <[{}]> \" done\"", ids[at]),
            "grammar_lazy": true, "grammar_triggers": [{"type": 0, "value": "", "token": ids[at]}]});
        let said = post(address, path, body).json();
        let text = if path == "/completion" { &said["content"] } else { &said["choices"][0]["text"] };
        let before = post(address, "/v1/completions", json!({"prompt": prompt, "max_tokens": at + 1})).json()["choices"][0]["text"].clone();
        assert_eq!(*text, format!("{}{}", before.as_str().unwrap(), " done"), "{said}");
    }
    // By a regular expression: from the letter on, whatever is before it.
    let letter = post(address, "/detokenize", json!({"tokens": [ids[at]]})).json()["content"].as_str().unwrap().to_string();
    let quoted: String = letter.chars().map(|c| format!("\\u{:04x}", c as u32)).collect();
    for (kind, src) in [(2, format!("({quoted})")), (3, format!("[\\s\\S]*?({quoted})[\\s\\S]*"))] {
        let body = json!({"prompt": prompt, "n_predict": 12, "grammar": format!("root ::= {} \" done\"", json!(letter)),
            "grammar_lazy": true, "grammar_triggers": [{"type": kind, "value": src}]});
        let said = post(address, "/completion", body).json()["content"].as_str().unwrap().to_string();
        assert!(said.ends_with(&format!("{letter} done")) && said.matches(&letter).count() == 1, "{said}");
    }
    let bad = json!({"prompt": "a", "grammar": "root ::= \"a\"", "grammar_lazy": true, "grammar_triggers": [{"type": 2, "value": "a(?=b)"}]});
    assert!(post(address, "/completion", bad).json()["error"]["message"].as_str().unwrap().contains("lookaround"));
    // Without it, the text is free.
    let never = json!({"prompt": "hello", "grammar": "root ::= \"zzzzzz\"", "grammar_lazy": true,
        "grammar_triggers": [{"type": 1, "value": "zzzzzz"}]});
    assert_eq!(post(address, "/v1/completions", never).json()["choices"][0]["text"], free);
}

#[test]
fn echo_and_suffix() {
    let (address, want) = start_with("echo", 2, None, json!({"temperature": 0, "max_tokens": 5}));
    let ask = |body: Json| post(address, "/v1/completions", body);
    let texts = |said: Json| -> Vec<String> {
        said["choices"].as_array().unwrap().iter().map(|c| c["text"].as_str().unwrap().into()).collect()
    };
    let (a, b) = (format!("hello{}", want("hello", 5)), format!("a{}", want("a", 5)));
    let both = json!({"prompt": ["hello", "a"], "echo": true});
    assert_eq!(texts(ask(both.clone()).json()), [a.clone(), b.clone()]);
    let mut stream = both;
    stream["stream"] = true.into();
    let mut got = [String::new(), String::new()];
    for part in ask(stream).events() {
        let one = &part["choices"][0];
        got[one["index"].as_u64().unwrap() as usize] += one["text"].as_str().unwrap();
    }
    assert_eq!(got, [a.clone(), b]);
    let ids = post(address, "/tokenize", json!({"content": "hello"})).json()["tokens"].clone();
    assert_eq!(texts(ask(json!({"prompt": ids, "echo": true})).json()), [a]);

    // With the log-probabilities of the prompt, and the same in a stream.
    let scored = json!({"prompt": ["hello", [104, 105, 106]], "echo": true, "logprobs": 2, "max_tokens": 3, "ignore_eos": true});
    let whole = ask(scored.clone()).json();
    let mut stream = scored;
    stream["stream"] = true.into();
    let parts = ask(stream).events();
    for (i, one) in whole["choices"].as_array().unwrap().iter().enumerate() {
        let lps = &one["logprobs"];
        let list = |name: &str| lps[name].as_array().unwrap().clone();
        let (tokens, offsets) = (list("tokens"), list("text_offset"));
        let read = if i == 0 { ids.as_array().unwrap().len() } else { 3 };
        assert_eq!(tokens.len(), read + 3, "{one}");
        assert!(list("token_logprobs")[0].is_null() && list("top_logprobs")[0].is_null(), "{one}");
        for (p, top) in list("token_logprobs").iter().zip(list("top_logprobs")).skip(1) {
            let best = top.as_object().unwrap().values().map(|v| v.as_f64().unwrap()).fold(f64::MIN, f64::max);
            assert!(p.as_f64().unwrap() <= best && best <= 0.0, "{one}");
        }
        assert_eq!(offsets[read], one["text"].as_str().unwrap().len() - tokens[read..].iter().map(|t| t.as_str().unwrap().len()).sum::<usize>());
        for name in ["tokens", "token_logprobs", "top_logprobs", "text_offset"] {
            let of = parts.iter().map(|p| &p["choices"][0]).filter(|c| c["index"] == i && !c["logprobs"].is_null());
            let all: Vec<Json> = of.flat_map(|c| c["logprobs"][name].as_array().unwrap().clone()).collect();
            // With others beside, what a text gives changes in the last digits.
            match name {
                "tokens" | "text_offset" => assert_eq!(all, list(name), "{name}"),
                _ => assert_eq!(all.len(), list(name).len(), "{name}"),
            }
            if name == "token_logprobs" {
                let near = |a: &Json, b: &Json| (a.as_f64().unwrap() - b.as_f64().unwrap()).abs() < 1e-3;
                assert!(all[0].is_null() && all.iter().zip(&list(name)).skip(1).all(|(a, b)| near(a, b)), "{all:?}");
            }
        }
    }
    // This model has no tokens for it.
    assert_eq!(texts(ask(json!({"prompt": "hello", "suffix": ""})).json()), [want("hello", 5)]);
    assert_eq!(ask(json!({"prompt": "hello", "suffix": "x"})).status, 501);
}

#[test]
fn other_paths_of_llama() {
    let (address, _) = start("llama-paths", 2, Some("secret"));
    let key = "X-Api-Key: secret\r\n";
    let post = |path: &str, body: Json| send(address, &request("POST", path, key, &body.to_string()));
    let get = |path: &str| send(address, &request("GET", path, key, ""));
    assert_eq!(send(address, &request("GET", "/props", "", "")).status, 401);
    assert_eq!(send(address, &request("GET", "/v1/health", "", "")).status, 200);

    let ids = post("/tokenize", json!({"content": "hello<|im_end|>"})).json();
    assert_eq!(ids["tokens"].as_array().unwrap().last(), Some(&json!(258)));
    assert_eq!(post("/detokenize", ids.clone()).json(), json!({"content": "hello<|im_end|>"}));
    let plain = post("/tokenize", json!({"content": "<|im_end|>", "parse_special": false})).json();
    assert!(!plain["tokens"].as_array().unwrap().contains(&json!(258)));
    let pieces = post("/tokenize", json!({"content": "hé", "with_pieces": true})).json();
    let pieces: Vec<_> = pieces["tokens"].as_array().unwrap().iter().map(|t| t["piece"].clone()).collect();
    assert_eq!(pieces, [json!("h"), json!([195]), json!([169])]);

    let messages = json!([{"role": "user", "content": "hi"}]);
    assert_eq!(post("/apply-template", json!({"messages": messages})).json(), json!({"prompt": "<user>hi<a>"}));
    let open = json!({"messages": messages, "add_generation_prompt": false});
    assert_eq!(post("/apply-template", open).json(), json!({"prompt": "<user>hi"}));
    let count = post("/v1/chat/completions/input_tokens", json!({"messages": messages})).json();
    let tokens = post("/tokenize", json!({"content": "<user>hi<a>"})).json();
    assert_eq!(count["input_tokens"], tokens["tokens"].as_array().unwrap().len());

    let props = get("/props").json();
    assert_eq!((&props["total_slots"], &props["model_alias"]), (&json!(2), &json!("small")));
    assert_eq!(props["chat_template"], TEMPLATE);
    assert_eq!(props["default_generation_settings"]["n_ctx"], 512);
    let slots = get("/slots?fail_on_no_slot=1").json();
    assert!(slots.as_array().unwrap().iter().enumerate().all(|(i, s)| s["id"] == i && s["is_processing"] == false));
    let models = get("/models").json();
    assert_eq!((&models["data"][0]["status"]["value"], &models["directory"]), (&json!("loaded"), &json!(null)));
    assert_eq!(get("/").status, 404);

    // This model has no tokens to fill in the middle.
    let missing = post("/infill", json!({"input_prefix": "a", "input_suffix": "b"}));
    assert_eq!((missing.status, &missing.json()["error"]["type"]), (501, &json!("not_supported_error")));
    // It writes, and its file says nothing of vectors: only those of each token.
    assert_eq!(post("/v1/embeddings", json!({"input": "a"})).status, 400);
    assert_eq!(post("/embedding", json!({"content": "a"})).json()[0]["embedding"].as_array().unwrap().len(), 1);
    assert_eq!(get("/completion").status, 405);
}

/// Several models at once: each request goes to the one it names, and the one used longest ago leaves.
#[test]
fn several_models() {
    let (dir, made) = (Dir::new("several"), Dir::new("several-source"));
    write(&made, 2);
    for name in ["a.gguf", "b ñ.gguf", "c.gguf"] {
        Source::open(&made.0, &setup()).unwrap().save(dir.0.join(name)).unwrap();
    }
    let options = Options {
        setup: device(),
        models: Some(dir.0.clone()),
        models_max: 2,
        parallel: 2,
        context: Some(512),
        ..Options::default()
    };
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    std::thread::spawn(move || serve(&listener, &options, None).unwrap());
    let get = |path: &str| send(address, &request("GET", path, "", ""));
    let wait = |want: &[&str]| {
        let end = Instant::now() + Duration::from_secs(60);
        loop {
            let all = get("/models").json()["data"].as_array().unwrap().clone();
            let of = |value: &str| -> Vec<String> {
                all.iter().filter(|m| m["status"]["value"] == value).map(|m| m["id"].as_str().unwrap().into()).collect()
            };
            if of("loading").is_empty() && of("loaded") == want {
                return;
            }
            assert!(Instant::now() < end, "{all:?} and not {want:?}");
            std::thread::sleep(Duration::from_millis(10));
        }
    };
    let load = |id: &str| assert_eq!(post(address, "/models/load", json!({"model": id})).status, 200);
    let ask = |model: Json, max: usize| {
        post(address, "/v1/completions", json!({"model": model, "prompt": "hello", "max_tokens": max, "temperature": 0, "ignore_eos": true}))
    };
    assert_eq!(ask("a".into(), 9).status, 503);
    load("a.gguf");
    wait(&["a.gguf"]);
    // Only one, but it is not the one that is asked for.
    let refused = ask("b ñ".into(), 9);
    assert_eq!((refused.status, &refused.json()["error"]["code"]), (404, &json!("model_not_found")));
    let want = ask(Json::Null, 9).json()["choices"].clone();
    load("b ñ.gguf");
    wait(&["a.gguf", "b ñ.gguf"]);
    assert_eq!(ask(Json::Null, 9).status, 400);
    assert_eq!(get("/v1/models").json()["data"].as_array().unwrap().len(), 2);
    assert_eq!((get("/props").status, get("/props?model=c").status), (400, 404));
    for (query, path) in [("a", "a.gguf"), ("b%20%c3%b1.gguf", "b ñ.gguf"), ("b+%C3%B1", "b ñ.gguf")] {
        assert!(get(&format!("/props?model={query}")).json()["model_path"].as_str().unwrap().ends_with(path));
    }
    // Both write at the same time.
    std::thread::scope(|threads| {
        let both = ["a", "b ñ", "a.gguf", "b ñ.gguf"].map(|name| (name, threads.spawn(move || ask(name.into(), 9).json())));
        for (name, answer) in both {
            let answer = answer.join().unwrap();
            assert_eq!((&answer["choices"], &answer["model"]), (&want, &json!(name.trim_end_matches(".gguf"))));
        }
    });
    // "a" is asked for after "b", and goes on while the other two change places.
    let long = ask("a".into(), 480).json()["choices"].clone();
    std::thread::scope(|threads| {
        let text = threads.spawn(|| ask("a".into(), 480));
        std::thread::sleep(Duration::from_millis(5));
        load("c.gguf");
        assert_eq!(text.join().unwrap().json()["choices"], long);
    });
    wait(&["a.gguf", "c.gguf"]);
    assert_eq!((ask("b ñ".into(), 9).status, ask("c".into(), 9).status), (404, 200));
    // Loading again one that there is does not take the place of another.
    assert_eq!(post(address, "/models/load", json!({"model": "a.gguf", "context": 64})).status, 200);
    wait(&["a.gguf", "c.gguf"]);
    assert_eq!(get("/props?model=a").json()["default_generation_settings"]["n_ctx"], 64);
    assert_eq!(post(address, "/models/delete", json!({"model": "c.gguf"})).status, 409);
    assert_eq!(post(address, "/models/unload", json!({"model": "b ñ"})).status, 404);
    assert_eq!(post(address, "/models/unload", json!({"model": "a"})).status, 200);
    wait(&["c.gguf"]);
    load("a.gguf");
    wait(&["a.gguf", "c.gguf"]);
    assert_eq!(post(address, "/models/unload", json!({})).status, 200);
    wait(&[]);
}

/// A request loads the model that it names, and waits for its turn without cutting the texts of others.
#[test]
fn requests_load_their_models() {
    let (dir, made) = (Dir::new("autoload"), Dir::new("autoload-source"));
    write(&made, 2);
    for name in ["a.gguf", "b.gguf"] {
        Source::open(&made.0, &setup()).unwrap().save(dir.0.join(name)).unwrap();
    }
    std::fs::write(dir.0.join("broken.gguf"), "GGUF and nothing else").unwrap();
    for max in [1, 2] {
        let options = Options {
            setup: device(),
            models: Some(dir.0.clone()),
            models_max: max,
            autoload: true,
            parallel: 2,
            context: Some(512),
            ..Options::default()
        };
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        std::thread::spawn(move || serve(&listener, &options, None).unwrap());
        let get = |path: &str| send(address, &request("GET", path, "", ""));
        let ask = |model: Json, max: usize| {
            post(address, "/v1/completions", json!({"model": model, "prompt": "hello", "max_tokens": max, "temperature": 0, "ignore_eos": true}))
        };
        let there = |id: &str| {
            let all = get("/models").json();
            all["data"].as_array().unwrap().iter().any(|m| m["id"] == id && m["status"]["value"] == "loaded")
        };
        let names: Vec<Json> = get("/v1/models").json()["data"].as_array().unwrap().iter().map(|m| m["id"].clone()).collect();
        assert_eq!(names, ["a", "b", "broken"]);
        // To look does not load.
        assert_eq!((get("/props?model=a").status, ask(Json::Null, 9).status, ask("c".into(), 9).status), (503, 503, 404));
        let first = ask("a.gguf".into(), 60).json();
        assert_eq!(first["model"], "a");
        assert_eq!(ask(Json::Null, 60).json()["choices"], first["choices"]);
        std::thread::scope(|threads| {
            for i in 0..6 {
                let (ask, first) = (&ask, &first);
                threads.spawn(move || {
                    for turn in 0..3 {
                        let name = if (i + turn) % 2 == 0 { "a" } else { "b" };
                        let answer = ask(name.into(), 60);
                        assert_eq!(answer.status, 200, "{}", answer.body);
                        let answer = answer.json();
                        assert_eq!((&answer["model"], &answer["choices"]), (&json!(name), &first["choices"]));
                    }
                });
            }
        });
        // One that is not valid is tried only once.
        assert_eq!(ask("broken".into(), 9).status, 500);
        assert_eq!(ask("a".into(), 9).status, 200);
        let before = ["a.gguf", "b.gguf"].map(&there);
        let refused = ask("broken".into(), 9);
        assert_eq!((refused.status, &refused.json()["error"]["code"]), (500, &json!("model_not_loaded")));
        assert!(before[0] && before == ["a.gguf", "b.gguf"].map(&there));
    }
}

/// Loading, changing and deleting the models of a directory, without one at the start.
#[test]
fn models_of_a_directory() {
    let dir = Dir::new("managed");
    let made = Dir::new("managed-source");
    write(&made, 2);
    let save = |name: &str| Source::open(&made.0, &setup()).unwrap().save(dir.0.join(name)).unwrap();
    save("one.gguf");
    save("two.gguf");
    std::fs::write(dir.0.join("broken.gguf"), "GGUF and nothing else").unwrap();
    std::fs::write(dir.0.join("notes.txt"), "not a model").unwrap();
    let adapter = b"GGUF\x03\0\0\0general.type\x08\0\0\0\x07\0\0\0\0\0\0\0adapter";
    std::fs::write(dir.0.join("lora.gguf"), adapter).unwrap();
    std::fs::write(made.0.join("outside.gguf"), "GGUF").unwrap();

    let options = Options {
        setup: device(),
        models: Some(dir.0.clone()),
        page: true,
        parallel: 2,
        context: Some(512),
        ..Options::default()
    };
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    std::thread::spawn(move || serve(&listener, &options, None).unwrap());
    let get = |path: &str| send(address, &request("GET", path, "", ""));
    let ask = |path: &str, model: &str| post(address, path, json!({"model": model})).status;
    let status = |id: &str| {
        let all = get("/models").json();
        all["data"].as_array().unwrap().iter().find(|m| m["id"] == id).map(|m| m["status"].clone())
    };
    let wait = |id: &str| {
        let end = Instant::now() + Duration::from_secs(60);
        while get("/models").json()["data"].as_array().unwrap().iter().any(|m| m["status"]["value"] == "loading") {
            assert!(Instant::now() < end, "{id} is still loading");
            std::thread::sleep(Duration::from_millis(10));
        }
        status(id).unwrap()
    };
    let complete = || post(address, "/v1/completions", json!({"prompt": "hello", "max_tokens": 9, "temperature": 0}));

    // The page, which runs nothing from outside.
    for path in ["/", "/app.js", "/style.css", "/icon.svg"] {
        let page = get(path);
        assert_eq!(page.status, 200, "{path}");
        assert!(page.headers.contains("content-security-policy: default-src 'none'"), "{}", page.headers);
    }
    assert_eq!((complete().status, get("/props").status, get("/health").status), (503, 503, 200));
    assert_eq!(get("/v1/models").json()["data"], json!([]));
    let ids = get("/models").json()["data"].as_array().unwrap().iter().map(|m| m["id"].clone()).collect::<Vec<_>>();
    assert_eq!(ids, ["broken.gguf", "lora.gguf", "one.gguf", "two.gguf"]);
    // The memory of the devices, which are looked for in the first seconds.
    let end = Instant::now() + Duration::from_secs(60);
    let state = loop {
        let state = get("/models").json();
        if state["devices"].as_array().is_some_and(|all| !all.is_empty()) {
            break state;
        }
        assert!(Instant::now() < end, "there are no devices");
        std::thread::sleep(Duration::from_millis(50));
    };
    assert_eq!(state["defaults"]["context"], 512);
    assert!(state["defaults"]["device"].is_string());
    let cpu = state["devices"].as_array().unwrap().iter().find(|d| d["id"] == "cpu").unwrap();
    if cfg!(any(windows, target_os = "linux")) {
        assert!(cpu["memory"].as_u64().unwrap() >= cpu["free"].as_u64().unwrap() && cpu["free"].as_u64().unwrap() > 0);
    }

    assert_eq!(ask("/models/load", "one.gguf"), 200);
    assert_eq!(wait("one.gguf")["value"], "loaded");
    let text = complete();
    assert_eq!(text.status, 200);
    let text = text.json();
    assert_eq!(text["model"], "one");

    // A text of a model that goes away ends with an error, and the next model answers.
    let long = json!({"prompt": "hello", "max_tokens": 480, "ignore_eos": true, "stream": true});
    let cut = std::thread::spawn(move || post(address, "/v1/completions", long).body);
    let end = Instant::now() + Duration::from_secs(20);
    while !cut.is_finished() && get("/slots").json().as_array().unwrap().iter().all(|s| s["is_processing"] == false) {
        assert!(Instant::now() < end, "the text does not start");
    }
    let options = json!({"model": "two.gguf", "quant": "q8_0", "context": 64});
    assert_eq!(post(address, "/models/load", options).status, 200);
    assert_eq!(wait("two.gguf")["value"], "loaded");
    assert!(cut.join().unwrap().contains("the model was unloaded"));
    assert_eq!(status("one.gguf").unwrap()["value"], "unloaded");
    assert_eq!(get("/props").json()["default_generation_settings"]["n_ctx"], 64);
    assert_eq!(complete().json()["model"], "two");

    // What cannot be loaded says why, and the server goes on.
    for wrong in [json!({"model": "one.gguf", "quant": "what"}), json!({"model": "one.gguf", "loops": 2})] {
        assert_eq!(post(address, "/models/load", wrong).status, 200);
        assert_eq!(wait("one.gguf")["failed"], true);
    }
    assert_eq!(ask("/models/load", "broken.gguf"), 200);
    let broken = wait("broken.gguf");
    assert_eq!((&broken["value"], &broken["failed"]), (&json!("unloaded"), &json!(true)));
    assert!(broken["error"].is_string());
    assert_eq!(complete().status, 503);
    assert_eq!(ask("/models/load", "one.gguf"), 200);
    assert_eq!(wait("one.gguf")["value"], "loaded");
    assert_eq!(complete().json()["choices"], text["choices"]);

    // Only what is in the directory, and not what is in use.
    let outside = format!("../{}/outside.gguf", made.0.file_name().unwrap().to_str().unwrap());
    for id in [outside.as_str(), "notes.txt", "", "."] {
        assert_eq!((ask("/models/load", id), ask("/models/delete", id)), (404, 404), "{id}");
    }
    assert_eq!(ask("/models/delete", "one.gguf"), 409);
    assert_eq!(ask("/models/delete", "two.gguf"), 200);
    assert!(!dir.0.join("two.gguf").exists() && dir.0.join("notes.txt").exists() && made.0.join("outside.gguf").exists());
    assert_eq!(status("two.gguf"), None);
    assert_eq!(post(address, "/models/unload", json!({})).status, 200);
    let end = Instant::now() + Duration::from_secs(20);
    while status("one.gguf").unwrap()["value"] != "unloaded" {
        assert!(Instant::now() < end);
    }
    assert_eq!(complete().status, 503);

    // An adapter is seen, and is not taken for a model.
    let all = get("/models").json();
    let adapters = all["data"].as_array().unwrap().iter().filter(|m| m["adapter"] == true).map(|m| &m["id"]);
    assert_eq!(adapters.collect::<Vec<_>>(), ["lora.gguf"]);
    assert_eq!((ask("/models/load", "lora.gguf"), ask("/models/delete", "lora.gguf")), (400, 200));
    for wrong in [json!({"sort": "x"}), json!({"kind": "x"}), json!({"cursor": "a&b"}), json!({"max_parameters": -1})] {
        assert_eq!(post(address, "/models/search", wrong.clone()).status, 400, "{wrong}");
    }
    for repo in ["", "../x", "-o/x", "https://evil.example/a/b"] {
        assert_eq!(post(address, "/models/files", json!({"repo": repo})).status, 400, "{repo}");
    }
    assert_eq!(post(address, "/models/cancel", json!({"id": 1})).status, 404);
    let page = request("POST", "/models/unload", "Origin: https://evil.example\r\n", "{}");
    assert_eq!(send(address, &page).status, 403);
}

/// The channels of gpt-oss and the sections of Cohere, which a grammar makes the model write: the thought goes apart, and
/// no mark is left.
#[test]
fn channels() {
    let (address, where_) = channel();
    std::thread::spawn(move || {
        let dir = Dir::new("channels");
        write(&dir, 2);
        // They take the places of bytes that nobody writes.
        let path = dir.0.join("tokenizer.json");
        let mut tokenizer: Json = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let channels = ["channel", "message", "start", "end", "constrain", "call", "return"];
        let sections = ["START_THINKING", "END_THINKING", "START_TEXT", "END_TEXT", "START_ACTION", "END_ACTION"];
        for (id, token) in (1..).zip(channels).chain((14..).zip(sections)) {
            let vocab = tokenizer["model"]["vocab"].as_object_mut().unwrap();
            vocab.retain(|_, old| *old != id);
            let token = json!({"id": id, "content": format!("<|{token}|>"), "special": true});
            tokenizer["added_tokens"].as_array_mut().unwrap().push(token);
        }
        std::fs::write(&path, tokenizer.to_string()).unwrap();
        let wish = Wish { path: dir.0.clone(), template: Some(TEMPLATE.into()), ..Wish::default() };
        let options = Options { setup: device(), parallel: 1, context: Some(512), ..Options::default() };
        let first = options.load(&wish).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        address.send(listener.local_addr().unwrap()).unwrap();
        serve(&listener, &options, Some(first)).unwrap();
    });
    let address = where_.recv().unwrap();
    let thought = r#"<|channel|> "analysis" <|message|> "why" <|end|> <|start|> "assistant""#;
    let text = format!(r#"root ::= {thought} <|channel|> "final" <|message|> "yes""#);
    let call = format!(r#"root ::= {thought} <|channel|> "commentary to=functions.f " <|constrain|> "json" <|message|> "{{}}""#);
    let tools = json!([{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]);
    let ask = |more: Json| {
        let mut body = json!({"messages": [{"role": "user", "content": "a"}], "max_tokens": 99});
        body.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        post(address, "/v1/chat/completions", body)
    };
    let thought = r#"<|START_THINKING|> "why" <|END_THINKING|>"#;
    let section = format!(r#"root ::= {thought} <|START_TEXT|> "yes" <|END_TEXT|>"#);
    let action = r#"<|START_ACTION|> "[{\"tool_call_id\": \"0\", \"tool_name\": \"f\", \"parameters\": {}}]" <|END_ACTION|>"#;
    for (text, tools) in [(&text, json!([])), (&text, tools.clone()), (&section, json!([])), (&section, tools.clone())] {
        let one = ask(json!({"grammar": text, "tools": tools})).json()["choices"][0].clone();
        assert_eq!(one["message"], json!({"role": "assistant", "content": "yes", "reasoning_content": "why"}), "{one}");
        assert_eq!(one["finish_reason"], "stop");
        let parts = ask(json!({"grammar": text, "tools": tools, "stream": true})).events();
        let all = |key: &str| parts.iter().filter_map(|e| e["choices"][0]["delta"][key].as_str()).collect::<String>();
        assert_eq!((all("reasoning_content"), all("content")), ("why".into(), "yes".into()), "{parts:?}");
    }
    for call in [call, format!("root ::= {thought} {action}")] {
        let one = ask(json!({"grammar": call, "tools": tools})).json()["choices"][0].clone();
        let message = &one["message"];
        assert_eq!((&one["finish_reason"], &message["reasoning_content"]), (&json!("tool_calls"), &json!("why")), "{one}");
        assert_eq!(message["tool_calls"][0]["function"], json!({"name": "f", "arguments": "{}"}));
    }
    // The limit to thinking, with the first of the marks that the model has: its prompt is in the middle of a thought.
    let cut = json!({"prompt": "a<|START_THINKING|>", "max_tokens": 9, "temperature": 0, "logit_bias": {"120": 100},
        "reasoning_budget_tokens": 3, "reasoning_budget_start_tag": "<|START_THINKING|>", "preserved_tokens": ["<|END_THINKING|>"]});
    let cut = post(address, "/v1/completions", cut).json();
    assert_eq!(cut["choices"][0]["text"], "xxx<|END_THINKING|>xxxxx", "{cut}");
    for text in [text, section] {
        let body = json!({"input": "a", "grammar": text});
        let output = post(address, "/v1/responses", body).json()["output"].clone();
        assert_eq!((&output[0]["type"], &output[1]["content"][0]["text"]), (&json!("reasoning"), &json!("yes")), "{output}");
    }
}

/// A server of a model of tests/data, which reads whole texts.
fn reader(name: &'static str, pooling: Option<Pooling>) -> SocketAddr {
    let (address, where_) = channel();
    std::thread::spawn(move || {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data").join(name);
        let options = Options { setup: device(), parallel: 2, ..Options::default() };
        let first = options.load(&Wish { path, pooling, template: Some(TEMPLATE.into()), ..Wish::default() }).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        address.send(listener.local_addr().unwrap()).unwrap();
        serve(&listener, &options, Some(first)).unwrap();
    });
    where_.recv().unwrap()
}

fn numbers(v: &Json) -> Vec<f32> {
    v.as_array().unwrap_or_else(|| panic!("{v}")).iter().map(|x| x.as_f64().unwrap() as f32).collect()
}

#[test]
fn vectors_of_texts() {
    let address = reader("small-nomic-bert", Some(Pooling::Mean));
    let ask = |body: Json| post(address, "/v1/embeddings", body);
    let answer = ask(json!({"input": ["hello", "the end"], "model": "x"})).json();
    assert_eq!((&answer["object"], &answer["usage"]["prompt_tokens"]), (&json!("list"), &json!(12)));
    let [a, b] = [0, 1].map(|i| {
        let one = &answer["data"][i];
        assert_eq!((&one["index"], &one["object"]), (&json!(i), &json!("embedding")));
        numbers(&one["embedding"])
    });
    assert!(a.len() == 48 && a != b);
    let near = |a: &[f32], b: &[f32]| a.len() == b.len() && a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-5);
    let length = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!((length(&a) - 1.0).abs() < 1e-5);
    // As tokens, as bytes, without changing its length, and only its first values.
    let ids = post(address, "/tokenize", json!({"content": "the end"})).json()["tokens"].clone();
    for input in [ids.clone(), json!([ids])] {
        assert!(near(&numbers(&ask(json!({"input": input})).json()["data"][0]["embedding"]), &b));
    }
    let packed = ask(json!({"input": "hello", "encoding_format": "base64"})).json();
    assert_eq!(packed["data"][0]["embedding"].as_str().unwrap().len(), 256);
    let raw = numbers(&ask(json!({"input": "hello", "embd_normalize": -1})).json()["data"][0]["embedding"]);
    assert!(near(&raw.iter().map(|x| x / length(&raw)).collect::<Vec<_>>(), &a));
    let short = numbers(&ask(json!({"input": "hello", "dimensions": 8})).json()["data"][0]["embedding"]);
    assert!(near(&short, &a[..8].iter().map(|x| x / length(&a[..8])).collect::<Vec<_>>()));
    // The one of llama.cpp.
    let theirs = post(address, "/embedding", json!({"content": "hello"})).json();
    assert!(near(&numbers(&theirs[0]["embedding"][0]), &a));
    for wrong in [
        json!({}), json!({"input": ""}), json!({"input": []}), json!({"input": ["a", ""]}), json!({"input": [[1], 2]}),
        json!({"input": [99999]}), json!({"input": "a".repeat(513)}), json!({"input": "a", "dimensions": 49}),
        json!({"input": "a", "encoding_format": "int8"}), json!({"input": {"a": 1}}),
    ] {
        assert_eq!(ask(wrong.clone()).status, 400, "{wrong}");
    }
    assert_eq!(ask(json!({"input": "a".repeat(512)})).status, 200);
    for (path, body) in [
        ("/v1/completions", json!({"prompt": "a"})), ("/completion", json!({"prompt": "a"})),
        ("/v1/chat/completions", json!({"messages": [{"role": "user", "content": "a"}]})),
        ("/v1/rerank", json!({"query": "a", "documents": ["b"]})),
    ] {
        assert_eq!(post(address, path, body).status, 501, "{path}");
    }
}

/// One that reads a text and answers with another.
#[test]
fn a_model_that_answers() {
    let address = reader("small-flan-t5", Some(Pooling::Mean));
    let ask = |more: Json| {
        let mut body = json!({"prompt": "hello", "max_tokens": 6, "temperature": 0, "ignore_eos": true});
        body.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        post(address, "/v1/completions", body)
    };
    let one = ask(json!({})).json();
    assert_eq!(one["usage"]["total_tokens"], 11, "{one}");
    let text = one["choices"][0]["text"].clone();
    let pieces = ask(json!({"stream": true})).events();
    assert_eq!(text, pieces.iter().filter_map(|e| e["choices"][0]["text"].as_str()).collect::<String>());
    assert_eq!(ask(json!({"prompt": ["bye", "hello"]})).json()["choices"][1]["text"], text);
    assert_eq!(ask(json!({"prompt": "a".repeat(512)})).status, 200);
    // Longer than what it reads, the token that starts an answer, and what goes on with the same text.
    for wrong in [json!({"prompt": "a".repeat(513)}), json!({"prompt": [5, 302]}), json!({"echo": true})] {
        assert_eq!(ask(wrong.clone()).status, 400, "{wrong}");
    }
    let vector = post(address, "/v1/embeddings", json!({"input": "hello"})).json();
    assert_eq!(numbers(&vector["data"][0]["embedding"]).len(), 48);
}

/// One that fills its answer in any order, and gives it in that of the text.
#[test]
fn a_model_that_writes_by_diffusion() {
    let address = reader("small-llada", None);
    let ask = |more: Json| {
        let mut body = json!({"prompt": "hello", "max_tokens": 9, "temperature": 0, "ignore_eos": true});
        body.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        post(address, "/v1/completions", body)
    };
    let one = ask(json!({})).json();
    assert_eq!((&one["usage"]["completion_tokens"], &one["choices"][0]["finish_reason"]), (&json!(9), &json!("length")), "{one}");
    let text = one["choices"][0]["text"].clone();
    let pieces = ask(json!({"stream": true})).events();
    assert_eq!(text, pieces.iter().filter_map(|e| e["choices"][0]["text"].as_str()).collect::<String>());
    // More than those that go at once.
    let many = ask(json!({"prompt": ["bye", "hello", "a", "hello"]})).json();
    assert_eq!((&many["choices"][1]["text"], &many["choices"][3]["text"]), (&text, &text));
    let messages = json!([{"role": "user", "content": "hello"}]);
    let chat = post(address, "/v1/chat/completions", json!({"messages": messages, "temperature": 0.7, "ignore_eos": true})).json();
    assert_eq!(chat["usage"]["completion_tokens"], 128, "without a limit, {chat}");
    for wrong in [json!({"grammar": "root ::= \"a\""}), json!({"repeat_penalty": 1.1}), json!({"logprobs": 2}), json!({"prompt": [5, 299]})] {
        assert_eq!(ask(wrong.clone()).status, 400, "{wrong}");
    }
}

#[test]
fn vectors_of_tokens() {
    let address = reader("small-nomic-bert", None);
    assert_eq!(post(address, "/v1/embeddings", json!({"input": "hello"})).status, 400);
    let all = post(address, "/embedding", json!({"input": ["hello", "a"]})).json();
    assert_eq!([0, 1].map(|i| all[i]["embedding"].as_array().unwrap().len()), [5, 1]);
}

#[test]
fn classes_of_texts() {
    let address = reader("small-neo-bert", None);
    let ask = |input: Json| post(address, "/classify", json!({"input": input}));
    let answer = ask(json!(["hello", "the end", ["hello", "the end"]])).json();
    assert_eq!((&answer["labels"], answer["data"].as_array().unwrap().len()), (&json!(["bad", "so so", "good"]), 3), "{answer}");
    for one in answer["data"].as_array().unwrap() {
        let probs = numbers(&one["probs"]);
        let best = answer["labels"].as_array().unwrap().iter().position(|l| *l == one["label"]).unwrap();
        assert!(one["num_classes"] == 3 && (probs.iter().sum::<f32>() - 1.0).abs() < 1e-5 && probs.iter().all(|&p| p <= probs[best]), "{one}");
    }
    assert_eq!(ask(json!("hello")).json()["data"][0]["label"], answer["data"][0]["label"]);
    for wrong in [json!(null), json!([]), json!([""]), json!([["a", 1]]), json!("a".repeat(513)), json!([["a".repeat(300), "a".repeat(300)]])] {
        assert_eq!(ask(wrong.clone()).status, 400, "{wrong}");
    }
    for path in ["/v1/embeddings", "/rerank", "/completion"] {
        assert_eq!(post(address, path, json!({"input": "a", "query": "a", "documents": ["b"], "prompt": "a"})).status, 501, "{path}");
    }
}

#[test]
fn scores_of_pairs() {
    let address = reader("small-bert", None);
    let documents = ["the end", "hello there", "42"];
    let answer = post(address, "/v1/rerank", json!({"query": "hello", "documents": documents})).json();
    let results = answer["results"].as_array().unwrap();
    let scores: Vec<f32> = results.iter().map(|r| r["relevance_score"].as_f64().unwrap() as f32).collect();
    assert!(results.len() == 3 && scores.is_sorted_by(|a, b| a >= b), "{answer}");
    let best = json!({"query": "hello", "documents": documents, "top_n": 1});
    let best = post(address, "/rerank", best).json();
    assert_eq!((best["results"].as_array().unwrap().len(), &best["results"][0]["index"]), (1, &results[0]["index"]));
    // As in Text Embeddings Inference.
    let theirs = post(address, "/rerank", json!({"query": "hello", "texts": documents, "return_text": true})).json();
    let first = results[0]["index"].as_u64().unwrap() as usize;
    assert_eq!((&theirs[0]["index"], &theirs[0]["text"]), (&json!(first), &json!(documents[first])));
    for wrong in [json!({"documents": ["a"]}), json!({"query": "a"}), json!({"query": "a", "documents": []}), json!({"query": "a", "documents": [1]})] {
        assert_eq!(post(address, "/rerank", wrong.clone()).status, 400, "{wrong}");
    }
    assert_eq!(post(address, "/v1/embeddings", json!({"input": "a"})).status, 501);
    assert_eq!(post(address, "/classify", json!({"input": "a"})).status, 501);
}
