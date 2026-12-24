//! Greedy generation of real models against llama.cpp. The expected ids spell llama.cpp's text
//! (`llama-completion --temp 0 -dev none -fa off -ctk f32 -ctv f32`): scripts/compare_llama.py
//! found the same 128 tokens of text and the same prompt tokens. The models are large, so these
//! tests only run when asked:
//!
//! `INFERLLM_MODELS=DIR cargo test --release -- --ignored`
//!
//! DIR holds the `f32` copies that `cargo run --release --example widen` writes from the `Q8_0`
//! files of Qwen/Qwen3-0.6B-GGUF, Qwen/Qwen2.5-0.5B-Instruct-GGUF and
//! bartowski/Llama-3.2-1B-Instruct-GGUF. A missing model is a failure, not a skip.

use forja::Device;
use forja::io::Weights;
use inferllm_rs::{Model, Sampler, Tokenizer, generate};

fn run(file: &str, prompt: &str, want_prompt: &[u32], want: &[u32]) {
    let dir = std::env::var("INFERLLM_MODELS").expect("INFERLLM_MODELS is not set");
    let device =
        Device::open(&std::env::var("FORJA_TEST_DEVICE").unwrap_or_else(|_| "cpu".into())).unwrap();
    let w = Weights::open(format!("{dir}/{file}")).unwrap().to(&device);
    let tokenizer = Tokenizer::from_gguf(w.gguf().unwrap()).unwrap();
    let model = Model::load(&w).unwrap();
    let ids = tokenizer.encode(prompt, true);
    assert_eq!(ids, want_prompt, "{file}: prompt tokens");
    let mut session = model.session(None);
    let got = generate(
        &model,
        &mut session,
        &tokenizer,
        &mut Sampler::greedy(),
        &ids,
        want.len(),
        |_| {},
    );
    assert_eq!(got, want, "{file}: {:?}", tokenizer.decode(&got, false));
}

const PROMPT: &str = "The capital of France is";

#[test]
#[ignore = "needs INFERLLM_MODELS"]
fn qwen3_matches_llama_cpp() {
    run(
        "Qwen3-0.6B-F32.gguf",
        PROMPT,
        &[785, 6722, 315, 9625, 374],
        &[
            12095, 13, 576, 6722, 315, 9625, 374, 1083, 279, 6722, 315, 279, 5429, 315, 9625, 13,
            576, 6722, 315, 9625, 374, 1083, 279, 6722,
        ],
    );
}

#[test]
#[ignore = "needs INFERLLM_MODELS"]
fn qwen2_matches_llama_cpp() {
    run(
        "qwen2.5-0.5b-instruct-F32.gguf",
        PROMPT,
        &[785, 6722, 315, 9625, 374],
        &[
            12095, 13, 1084, 374, 279, 7772, 3283, 304, 4505, 323, 279, 2086, 7772, 304, 279, 1879,
            13, 1084, 374, 7407, 304, 279, 4126, 315,
        ],
    );
}

#[test]
#[ignore = "needs INFERLLM_MODELS"]
fn llama3_matches_llama_cpp() {
    run(
        "Llama-3.2-1B-Instruct-F32.gguf",
        PROMPT,
        &[128000, 791, 6864, 315, 9822, 374],
        &[
            12366, 13, 578, 469, 3168, 301, 22703, 374, 7559, 304, 12366, 13, 578, 9928, 49606,
            16730, 374, 1101, 7559, 304, 12366, 13, 578, 11495,
        ],
    );
}
