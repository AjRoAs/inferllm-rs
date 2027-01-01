//! Architectures in JSON, for `--arch`: three of the built-in ones written again in tests/data/arch, and files made to
//! break it.

use forja::io::{Weights, gguf::Value};
use forja::{Device, Setup};
use inferllm_rs::{Source, load_architecture};
use serde_json::{Value as Json, json};
use std::path::PathBuf;

fn setup() -> Setup {
    let id = std::env::var("FORJA_TEST_DEVICE").unwrap_or_else(|_| "cpu".into());
    Setup::new(&Device::open(&id).unwrap())
}

fn data(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data").join(name)
}

fn temp(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("inferllm-external-{}-{name}", std::process::id()))
}

fn read(path: PathBuf) -> Json {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

/// The error of loading `text`.
fn load(text: &str) -> Result<String, String> {
    static COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let path = temp(&format!("{}.json", COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
    std::fs::write(&path, text).unwrap();
    let got = load_architecture(&path).map_err(|e| e.to_string());
    std::fs::remove_file(path).unwrap();
    got
}

/// The logits of a text all at once, and then those of its last token with a cache.
fn logits(source: &Source) -> Vec<u32> {
    let model = source.load().unwrap();
    let ids: Vec<u32> = (0..40).map(|i| i * 37 % 300).collect();
    let mut all = model.logits(&ids, 0, ids.len()).to_vec();
    let mut session = model.session(None);
    for part in ids.chunks(13) {
        all.extend(model.forward(part, &mut session).to_vec());
    }
    all.into_iter().map(f32::to_bits).collect()
}

/// A model in GGUF whose metadata is that of `arch`.
fn renamed(model: &str, arch: &str) -> (Source, PathBuf) {
    let path = temp(&format!("{arch}.gguf"));
    Source::open(data(model), &Setup::default()).unwrap().save(&path).unwrap();
    let mut source = Source::open(&path, &setup()).unwrap();
    let old = source.metadata["general.architecture"].as_str().unwrap().to_string();
    let rename = |key: String| match key.strip_prefix(&format!("{old}.")) {
        Some(key) => format!("{arch}.{key}"),
        None => key,
    };
    source.metadata = std::mem::take(&mut source.metadata).into_iter().map(|(k, v)| (rename(k), v)).collect();
    source.metadata.insert("general.architecture".into(), Value::String(arch.into()));
    (source, path)
}

#[test]
fn three_of_the_built_in_ones_give_the_same_bits() {
    for name in ["llama", "gemma2", "qwen35"] {
        let model = format!("small-{name}");
        let file = data("arch").join(format!("{name}.json"));
        let arch = load_architecture(&file).unwrap();
        assert_eq!(arch, format!("my-{name}"));
        assert!(load_architecture(&file).unwrap_err().to_string().contains("loaded already"));

        let (mut source, path) = renamed(&model, &arch);
        let got = logits(&source);
        let bits = logits(&Source::open(&path, &setup()).unwrap());
        assert!(got == bits, "{name} in GGUF");

        // What does not fit is an error before it is read, and not a panic.
        let mut fails = |key: &str, v: u32, why: &str| {
            let old = source.metadata.insert(format!("{arch}.{key}"), Value::U32(v)).unwrap();
            let got = source.config().map(|_| ()).unwrap_err().to_string();
            assert!(got.contains(why), "{key}: {got}");
            source.metadata.insert(format!("{arch}.{key}"), old);
        };
        fails("block_count", u32::MAX, "from 1 to 4096");
        fails("block_count", 0, "from 1 to 4096");
        fails("embedding_length", 64, "and not [");
        fails("attention.head_count", 64, "");
        fails("attention.key_length", 2, "");
        drop(source);
        std::fs::remove_file(path).unwrap();
    }
}

#[test]
fn directories_of_hugging_face_give_the_same_bits() {
    // That of Qwen3.5 takes from its base the tensors of the linear attention.
    let mut qwen35 = read(data("arch/qwen35.json"));
    for (key, value) in [("base", "qwen35"), ("name", "dir-qwen35")] {
        qwen35[key] = value.into();
    }
    qwen35["hugging_face"] = json!(["dir_qwen35"]);
    for name in ["llama", "gemma2", "qwen35"] {
        let mut arch = if name == "qwen35" { qwen35.clone() } else { read(data(&format!("arch/{name}.json"))) };
        arch["name"] = format!("dir-{name}").into();
        arch["hugging_face"] = json!([format!("dir_{name}")]);
        load(&arch.to_string()).unwrap();

        // The text alone.
        let (from, dir) = (data(&format!("small-{name}")), temp(name));
        std::fs::create_dir_all(&dir).unwrap();
        let weights = Weights::open(&from).unwrap();
        let ours = |n: &&str| !n.contains("visual") && !n.starts_with("mtp");
        let tensors = weights.names().filter(ours).map(|n| (n.replace(".language_model", ""), weights.tensor(n).unwrap()));
        forja::io::save(dir.join("model.safetensors"), &tensors.collect()).unwrap();
        std::fs::copy(from.join("tokenizer.json"), dir.join("tokenizer.json")).unwrap();
        let mut config = read(from.join("config.json"));
        if config["text_config"].is_object() {
            config = config["text_config"].take();
        }
        config["model_type"] = format!("dir_{name}").into();
        let write = |config: &Json| std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
        write(&config);
        let bits = logits(&Source::open(&from, &setup()).unwrap());
        assert!(logits(&Source::open(&dir, &setup()).unwrap()) == bits, "{name}");

        let mut fails = |key: &str, value: Json, why: &str| {
            let old = std::mem::replace(&mut config[key], value);
            write(&config);
            let got = Source::open(&dir, &setup()).map(|_| ()).unwrap_err().to_string();
            assert!(got.contains(why), "{key}: {got}");
            config[key] = old;
        };
        fails("rms_norm_eps", Json::Null, "without rms_norm_eps");
        fails("hidden_act", "tanh".into(), if name == "gemma2" { "" } else { "activation" });
        if name != "llama" {
            fails("layer_types", json!(["full_attention"]), "layer");
        }
        std::fs::remove_dir_all(dir).unwrap();
    }
}

#[test]
fn files_made_to_break_it() {
    let good = json!({"version": 1, "name": "broken", "base": "llama"});
    let with = |key: &str, value: Json| {
        let mut file = good.clone();
        file[key] = value;
        file.to_string()
    };
    let refused = [
        ("".into(), "EOF"),
        ("[]".into(), "not an object"),
        ("[".repeat(100_000), "more than 65536 bytes"),
        ("[".repeat(10_000), "recursion"),
        (json!({"name": "broken", "base": "llama"}).to_string(), "no version"),
        (json!({"version": 1, "base": "llama"}).to_string(), "no name"),
        (json!({"version": 1, "name": "broken"}).to_string(), "no base"),
        (with("version", 2.into()), "version 2"),
        (with("version", "1".into()), "version: not a whole number"),
        (with("name", "llama".into()), "built-in"),
        (with("name", "a b".into()), "name: not a name"),
        (with("name", "x".repeat(1000).into()), "name: not a name"),
        (with("base", "mamba".into()), "to start from"),
        (with("base", "gpt5".into()), "to start from"),
        (with("hugging_face", json!(["qwen2"])), "hugging_face[0]: \"qwen2\" is of a built-in"),
        (with("hugging_face", json!(["qwen3_5"])), "built-in"),
        (with("hugging_face", "mine".into()), "not a list"),
        (with("flow", "serial".into()), "unknown field \"flow\""),
        (with("layer", json!({"flow": "diagonal"})), "layer.flow: \"diagonal\" is not one of \"serial\""),
        (with("layer", json!({"norm": {"bias": true}})), "layer.norm: unknown field \"bias\""),
        (with("layer", json!({"feed": {"gated": 1}})), "layer.feed.gated: not true or false"),
        (with("layer", json!({"attention": {"window": {"default": 3}}})), "layer.attention.window: no key"),
        (with("layer", json!({"attention": {"scale": {"key": "a", "as": "eval"}}})), "layer.attention.scale.as"),
        (with("output", json!({"scale": "2"})), "output.scale: not a number"),
        (with("output", json!({"scale": 1e300})), "output.scale: not a number"),
        (with("layers", json!([{"every": 0, "at": 0}])), "layers[0]: needs"),
        (with("layers", json!([{"every": 4, "at": 4}])), "layers[0]: needs"),
        (with("layers", json!([{"from": 4, "to": 3}])), "layers[0]: needs"),
        (with("layers", json!([{"every": 2, "at": 1}, {"at": 1}])), "layers[1]: needs"),
        (with("layers", json!(vec![json!({"every": 2, "at": 1}); 65])), "up to 64 rules"),
        (with("tensors", json!({"mlp.fc1": "ffn_upp"})), "tensors.mlp.fc1: no tensor is called \"ffn_upp\""),
        (with("tensors", json!({"mlp.(.*)": "ffn_up"})), "tensors: not a name"),
        (with("root", "a|b".into()), "root: not a name"),
        (with("keys", json!({"a": 1})), "keys.a: not a name"),
    ];
    for (text, why) in refused {
        let got = load(&text).unwrap_err();
        assert!(got.contains(why), "{why:?} is not in {got}");
    }
    assert!(load_architecture("/there/is/no/file.json").is_err());

    // These load, and do not fit the model.
    for (name, change, why) in [
        ("no-key", json!({"output": {"scale": {"key": "logit_scale"}}}), "no-key.logit_scale is not in the model"),
        ("text", json!({"output": {"scale": {"key": "rope.scaling.type"}}}), "is not"),
        ("negative", json!({"input": {"scale": -1}}), "input.scale of negative is -1"),
        ("zero", json!({"output": {"scale": {"key": "zero", "default": 0, "as": "inverse"}}}), "output.scale"),
        ("half", json!({"layer": {"attention": {"window": 1.5}}}), "a window of 1.5"),
        ("marked", json!({"layers": [{"marked": "embedding_length"}]}), "is not a list"),
        ("linear", json!({"layer": {"attention": {"kind": "linear"}}}), "linear.ssm."),
    ] {
        let mut file = good.clone();
        file["name"] = name.into();
        file.as_object_mut().unwrap().extend(change.as_object().unwrap().clone());
        load(&file.to_string()).unwrap();
        let (source, path) = renamed("small-llama", name);
        let got = source.load().map(|_| ()).unwrap_err().to_string();
        assert!(got.contains(why), "{name}: {got}");
        drop(source);
        std::fs::remove_file(path).unwrap();
    }
    // The tensors tell it from the others: these have a norm, a gate and no bias that the file does not want.
    for (name, change) in [
        ("plain", json!({"layer": {"norm": {"kind": "plain"}}})),
        ("ungated", json!({"layer": {"feed": {"gated": false}}})),
        ("after", json!({"layer": {"norm": {"before": false}}})),
        ("parallel", json!({"layer": {"flow": "parallel"}})),
    ] {
        let mut file = good.clone();
        file["name"] = name.into();
        file["layer"] = change["layer"].clone();
        load(&file.to_string()).unwrap();
        let (source, path) = renamed("small-llama", name);
        assert!(source.load().is_err(), "{name}");
        drop(source);
        std::fs::remove_file(path).unwrap();
    }
}
