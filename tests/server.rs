//! The server over real connections, with a small random model.

mod small;

use inferllm_rs::server::{Options, serve};
use inferllm_rs::{Sampler, Source, Template, Tokenizer, generate};
use serde_json::{Value as Json, json};
use small::{Dir, setup, write};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::mpsc::channel;
use std::time::{Duration, Instant};

const TEMPLATE: &str = "{% for m in messages %}<{{ m.role }}>{{ m.content }}{% endfor %}\
    {% if short %}s{% endif %}{% if add_generation_prompt %}<a>{% endif %}";

/// What the model writes after some text, alone.
type Want = Box<dyn Fn(&str, usize) -> String + Send>;

/// Starts a server that lasts as long as the program.
fn start(name: &'static str, parallel: usize, key: Option<&str>) -> (SocketAddr, Want) {
    let key = key.map(str::to_string);
    let (address, where_) = channel();
    std::thread::spawn(move || {
        let dir = Dir::new(name);
        write(&dir, 2);
        let source = Source::open(&dir.0, &setup()).unwrap();
        let (model, tokenizer) = (source.load().unwrap(), source.tokenizer().unwrap());
        drop(dir);
        let template = Template::new(TEMPLATE, Vec::new()).unwrap();
        let options = Options { name: "small".into(), parallel, context: 512, cache: None, key };
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        address.send(listener.local_addr().unwrap()).unwrap();
        serve(&listener, &model, &tokenizer, Some(&template), &options).unwrap();
    });
    let address = where_.recv().unwrap();
    let dir = Dir::new(&format!("{name}-alone"));
    write(&dir, 2);
    let source = Source::open(&dir.0, &setup()).unwrap();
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
        ("/v1/completions", json!({"prompt": "a", "echo": true})),
        ("/v1/completions", json!({"prompt": "a", "logit_bias": {"9999": 1}})),
        ("/v1/completions", json!({"prompt": "a", "logit_bias": {"5": 200}})),
        ("/v1/completions", json!({"prompt": "a", "presence_penalty": 3.0})),
        ("/v1/completions", json!({"prompt": "a", "frequency_penalty": -2.5})),
        ("/v1/completions", json!({"prompt": "a", "grammar": "root ::= missing"})),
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
            let tc_event = events
                .iter()
                .find(|e| e["choices"][0]["delta"]["tool_calls"].is_array())
                .unwrap_or_else(|| panic!("no tool_calls delta in {events:?}"));
            let call = &tc_event["choices"][0]["delta"]["tool_calls"][0];
            assert_eq!(call["function"]["name"], "get_weather");
            let args: Json = serde_json::from_str(call["function"]["arguments"].as_str().unwrap()).unwrap();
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
