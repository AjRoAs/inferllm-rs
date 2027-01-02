//! `inferllm-rs translate serve` and `list` as another program uses them.

use serde_json::{Value as Json, json};
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

struct Served {
    child: Child,
    jobs: ChildStdin,
    events: BufReader<ChildStdout>,
}

impl Served {
    fn start() -> Served {
        let mut command = Command::new(env!("CARGO_BIN_EXE_inferllm-rs"));
        let mut child = command
            .args(["translate", "serve"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let (jobs, events) = (
            child.stdin.take().unwrap(),
            BufReader::new(child.stdout.take().unwrap()),
        );
        let mut served = Served {
            child,
            jobs,
            events,
        };
        assert_eq!(served.next(), json!({"event": "ready", "device": "cpu"}));
        served
    }

    fn next(&mut self) -> Json {
        let mut line = String::new();
        self.events.read_line(&mut line).unwrap();
        serde_json::from_str(&line).unwrap_or_else(|e| panic!("{line:?}: {e}"))
    }

    /// The events of a job, up to the one of the memory.
    fn job(&mut self, line: &str) -> Vec<Json> {
        writeln!(self.jobs, "{line}").unwrap();
        let mut all = Vec::new();
        loop {
            let event = self.next();
            if event["event"] == "memory" {
                assert_eq!(event["devices"][0]["id"], "cpu");
                return all;
            }
            all.push(event);
        }
    }

    fn fails(&mut self, line: &str, id: Json, why: &str) {
        let events = self.job(line);
        let last = events.last().unwrap();
        assert_eq!(
            (&last["event"], &last["id"]),
            (&json!("error"), &id),
            "{last}"
        );
        assert!(last["message"].as_str().unwrap().contains(why), "{last}");
    }

    fn end(mut self) {
        drop(self.jobs);
        assert_eq!(self.events.read_line(&mut String::new()).unwrap(), 0);
        assert!(self.child.wait().unwrap().success());
    }
}

#[test]
fn translates_and_goes_on_after_an_error() {
    let data = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/crates/inferllm-translate/tests/data"
    );
    let job = |id: u32, model: &str, to: &str| {
        json!({"id": id, "model": format!("{data}/{model}"), "from": "es", "to": to, "text": "Hola.\nOtra red.",
            "glossary": ["red=grid"], "keep": ["Hola"]})
    };
    let named = |events: &[Json], name: &str| events.iter().filter(|e| e["event"] == name).count();
    let mut served = Served::start();
    let first = served.job(&job(1, "tiny-a", "en").to_string());
    assert_eq!(
        first[0],
        json!({"id": 1, "event": "loading", "part": "tiny-a"})
    );
    assert!(named(&first, "step") > 0);
    let result = &first.last().unwrap()["result"];
    let text = result["text"].as_str().unwrap();
    assert!(
        text.starts_with("Hola") && text.contains("grid") && result["warnings"] == json!([]),
        "{result}"
    );

    served.fails("hola", Json::Null, "JSON");
    let mut odd = job(2, "tiny-a", "en");
    odd["contexto"] = json!(1);
    served.fails(&odd.to_string(), json!(2), "contexto");
    let mut odd = job(3, "tiny-a", "en");
    odd["glossary"] = json!(["red"]);
    served.fails(&odd.to_string(), json!(3), "glossary");

    // The same model is not read again.
    let again = served.job(&job(4, "tiny-a", "en").to_string());
    assert_eq!(
        (named(&again, "loading"), &again.last().unwrap()["result"]),
        (0, result)
    );
    served.fails(
        &job(5, "no", "en").to_string(),
        json!(5),
        "no está el modelo",
    );
    served.fails(&job(6, "tiny-t5", "xx").to_string(), json!(6), "xx");
    served.end();
}

/// Other languages do not read the weights again.
#[test]
fn lists_and_changes_languages() {
    let dir = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/crates/inferllm-translate/tests/data"
    );
    let list = Command::new(env!("CARGO_BIN_EXE_inferllm-rs"))
        .args(["translate", "list", dir])
        .output()
        .unwrap();
    let list: Json = serde_json::from_slice(&list.stdout).unwrap();
    let models = list["models"].as_array().unwrap();
    assert_eq!(
        models
            .iter()
            .map(|m| m["name"].as_str().unwrap())
            .collect::<Vec<_>>(),
        ["tiny-a", "tiny-b", "tiny-t5"]
    );
    let to = &models[2]["fields"][2];
    let codes = to["options"].as_array().unwrap();
    assert!(to["name"] == "to" && codes.len() > 1, "{to}");
    let mut served = Served::start();
    for (i, code) in codes.iter().take(2).enumerate() {
        let job =
            json!({"id": i, "model": models[2]["path"], "from": "es", "to": code, "text": "Hola."});
        let events = served.job(&job.to_string());
        assert_eq!(events.last().unwrap()["event"], "done");
        assert_eq!(events[0]["event"] == "loading", i == 0);
    }
    served.end();
}
