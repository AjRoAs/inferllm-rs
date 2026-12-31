//! Models that do not fit together in a device. Apart from the other tests, because the limit is for the whole program.

mod small;

use inferllm_rs::Source;
use inferllm_rs::server::{Options, serve};
use serde_json::{Value as Json, json};
use small::{Dir, setup, write};
use std::io::{Read, Write};
use std::net::TcpListener;
use std::time::{Duration, Instant};

/// Although more are allowed, the one used longest ago leaves if the new one does not fit with it.
#[test]
fn a_model_makes_room_for_another() {
    let device = setup().device;
    if device.memory_usage().is_none() {
        eprintln!("{} has no limit of memory: nothing to test", device.name());
        return;
    }
    let (dir, made) = (Dir::new("room"), Dir::new("room-source"));
    write(&made, 2);
    for name in ["a.gguf", "b.gguf"] {
        Source::open(&made.0, &setup()).unwrap().save(dir.0.join(name)).unwrap();
    }
    let args = vec![format!("--device={}", device.id())];
    let options = Options { setup: args, models: Some(dir.0.clone()), models_max: 3, parallel: 1, context: Some(64), ..Options::default() };
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    std::thread::spawn(move || serve(&listener, &options, None).unwrap());
    let send = |method: &str, path: &str, body: &str| -> Json {
        let mut stream = std::net::TcpStream::connect(address).unwrap();
        let n = body.len();
        write!(stream, "{method} {path} HTTP/1.1\r\nHost: {address}\r\nConnection: close\r\nContent-Length: {n}\r\n\r\n{body}").unwrap();
        let mut answer = String::new();
        stream.read_to_string(&mut answer).unwrap();
        serde_json::from_str(answer.split_once("\r\n\r\n").unwrap().1).unwrap()
    };
    let loaded = |id: &str| -> Vec<Json> {
        assert_eq!(send("POST", "/models/load", &json!({"model": id}).to_string()), json!({"success": true}));
        let end = Instant::now() + Duration::from_secs(60);
        loop {
            let all = send("GET", "/models", "")["data"].as_array().unwrap().clone();
            if all.iter().all(|m| m["status"]["value"] != "loading") {
                assert!(all.iter().all(|m| m["status"]["failed"].is_null()), "{all:?}");
                return all.iter().filter(|m| m["status"]["value"] == "loaded").map(|m| m["id"].clone()).collect();
            }
            assert!(Instant::now() < end);
            std::thread::sleep(Duration::from_millis(10));
        }
    };
    device.release_memory().unwrap();
    let before = device.memory_usage().unwrap().used;
    assert_eq!(loaded("a.gguf"), ["a.gguf"]);
    let after = device.memory_usage().unwrap().used;
    assert!(device.limit_memory(Some(after + (after - before) / 2)));
    assert_eq!(loaded("b.gguf"), ["b.gguf"]);
    assert!(device.limit_memory(None));
    assert_eq!(loaded("a.gguf"), ["a.gguf", "b.gguf"]);
}
