//! A small random model of Qwen2 written here, for tests that need no download.

use forja::io;
use forja::{Device, Rng, Setup, Tensor};
use inferllm_rs::Lora;
use serde_json::json;
use std::collections::BTreeMap;
use std::path::PathBuf;

pub struct Dir(pub PathBuf);

impl Dir {
    pub fn new(name: &str) -> Dir {
        let dir = std::env::temp_dir().join(format!("inferllm-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Dir(dir)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

pub fn setup() -> Setup {
    let id = std::env::var("FORJA_TEST_DEVICE").unwrap_or_else(|_| "cpu".into());
    Setup {
        device: Device::open(&id).unwrap(),
        ..Setup::default()
    }
}

/// GPT-2's characters for the bytes, whose places are their ids here.
pub fn vocabulary() -> Vec<String> {
    let plain = |b: &u32| (0x21..=0x7e).contains(b) || (0xa1..=0xac).contains(b) || *b >= 0xae;
    let mut next = 256;
    let one = |b: u32| {
        let c = if plain(&b) {
            b
        } else {
            next += 1;
            next - 1
        };
        char::from_u32(c).unwrap().to_string()
    };
    (0..256).map(one).collect()
}

/// A PEFT adapter of a matrix `[outputs, inputs]` of the last layer, for the model that is in `dir`.
#[allow(dead_code)]
pub fn adapter(dir: &Dir, layer: &str, [outputs, inputs]: [usize; 2], strength: f32) -> Lora {
    let path = dir.0.join(format!("adapter-{layer}"));
    std::fs::create_dir_all(&path).unwrap();
    let (mut rng, cpu) = (Rng::new(4), Device::cpu());
    let mut half = |n: &str, shape: &[usize]| {
        (format!("base_model.model.model.layers.1.{layer}.lora_{n}.weight"), Tensor::randn(shape, &mut rng, &cpu))
    };
    let tensors = [half("A", &[2, inputs]), half("B", &[outputs, 2])].into();
    io::save(path.join("adapter_model.safetensors"), &tensors).unwrap();
    let config = json!({"peft_type": "LORA", "r": 2, "lora_alpha": 2, "target_modules": [layer.rsplit('.').next()]});
    std::fs::write(path.join("adapter_config.json"), config.to_string()).unwrap();
    Lora { path, strength }
}

/// Two layers of Qwen2, whose heads share keys and values or not.
#[allow(dead_code)]
pub fn write(dir: &Dir, kv_heads: usize) {
    write_heads(dir, 4, kv_heads);
}

/// The same with `heads` that share its 64 values.
pub fn write_heads(dir: &Dir, heads: usize, kv_heads: usize) {
    let (mut rng, cpu) = (Rng::new(1), Device::cpu());
    let mut t = BTreeMap::new();
    let mut put = |name: String, shape: &[usize], scale: f32| {
        t.insert(name, &Tensor::randn(shape, &mut rng, &cpu) * scale);
    };
    put("model.embed_tokens.weight".into(), &[259, 64], 1.0);
    for l in 0..2 {
        let kv = 64 / heads * kv_heads;
        for (n, out, inputs) in [
            ("self_attn.q_proj", 64, 64),
            ("self_attn.k_proj", kv, 64),
            ("self_attn.v_proj", kv, 64),
            ("self_attn.o_proj", 64, 64),
            ("mlp.gate_proj", 128, 64),
            ("mlp.up_proj", 128, 64),
            ("mlp.down_proj", 64, 128),
        ] {
            put(format!("model.layers.{l}.{n}.weight"), &[out, inputs], 0.12);
            if n.starts_with("self") && !n.contains("o_proj") {
                put(format!("model.layers.{l}.{n}.bias"), &[out], 0.1);
            }
        }
    }
    // Inputs of very different sizes, as in real models.
    for n in [
        "layers.0.input_layernorm",
        "layers.0.post_attention_layernorm",
        "layers.1.input_layernorm",
        "layers.1.post_attention_layernorm",
        "norm",
    ] {
        let w = Tensor::randn(&[64], &mut rng, &cpu).exp();
        t.insert(format!("model.{n}.weight"), w);
    }
    io::save(dir.0.join("model.safetensors"), &t).unwrap();
    let config = json!({"model_type": "qwen2", "hidden_size": 64, "num_hidden_layers": 2,
        "num_attention_heads": heads, "num_key_value_heads": kv_heads, "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0, "intermediate_size": 128, "max_position_embeddings": 512, "eos_token_id": 258,
        "tie_word_embeddings": true});
    std::fs::write(dir.0.join("config.json"), config.to_string()).unwrap();
    let mut vocab: serde_json::Map<_, _> = vocabulary()
        .into_iter()
        .enumerate()
        .map(|(i, c)| (c, json!(i)))
        .collect();
    vocab.insert("he".into(), json!(256));
    vocab.insert("hel".into(), json!(257));
    let tokenizer = json!({
        "added_tokens": [{"id": 258, "content": "<|im_end|>", "special": true}],
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"}},
            {"type": "ByteLevel", "use_regex": false}]},
        // The two ways that files have of writing them.
        "model": {"type": "BPE", "vocab": vocab, "merges": ["h e", ["he", "l"]]},
    });
    std::fs::write(dir.0.join("tokenizer.json"), tokenizer.to_string()).unwrap();
}

