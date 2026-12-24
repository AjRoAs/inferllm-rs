//! Greedy generation of real models. The expected ids of the GGUF files spell llama.cpp's text
//! (`llama-completion --temp 0 -dev none -fa off -ctk f32 -ctv f32`): scripts/compare_llama.py
//! found the same 128 tokens of text and the same prompt tokens. Those of the directories of
//! Hugging Face are transformers' in `f32`, by scripts/compare_transformers.py. The models are
//! large, so these tests only run when asked:
//!
//! `INFERLLM_MODELS=DIR cargo test --release -- --ignored`
//!
//! DIR holds the `f32` copies that `cargo run --release --example widen` writes from the `Q8_0`
//! files of Qwen/Qwen3-0.6B-GGUF, Qwen/Qwen2.5-0.5B-Instruct-GGUF and
//! bartowski/Llama-3.2-1B-Instruct-GGUF, and the directories Qwen/Qwen3-0.6B,
//! unsloth/Llama-3.2-1B-Instruct, JunHowie/Qwen3-0.6B-GPTQ-Int4, AMead10/Llama-3.2-1B-Instruct-AWQ
//! and unsloth/Qwen3-0.6B-bnb-4bit, by the last part of their names. A missing model is a failure,
//! not a skip.

use forja::{DType, Device, Setup, io::Recipe};
use inferllm_rs::{Sampler, Source, generate};

fn run(file: &str, prompt: &str, want_prompt: &[u32], want: &[u32]) {
    let dir = std::env::var("INFERLLM_MODELS").expect("INFERLLM_MODELS is not set");
    let device =
        Device::open(&std::env::var("FORJA_TEST_DEVICE").unwrap_or_else(|_| "cpu".into())).unwrap();
    let mut setup = Setup::new(&device);
    setup.recipe = Recipe::new().float(DType::F32).unwrap();
    let source = Source::open(format!("{dir}/{file}"), &setup).unwrap();
    let tokenizer = source.tokenizer().unwrap();
    let model = source.load().unwrap();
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
const QWEN_PROMPT: [u32; 5] = [785, 6722, 315, 9625, 374];
const LLAMA_PROMPT: [u32; 6] = [128000, 791, 6864, 315, 9822, 374];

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

#[test]
#[ignore = "needs INFERLLM_MODELS"]
fn qwen3_matches_transformers() {
    run(
        "Qwen3-0.6B",
        PROMPT,
        &QWEN_PROMPT,
        &[
            12095, 13, 576, 6722, 315, 15344, 374, 21718, 13, 576, 6722, 315, 17689, 374, 24081,
            13, 576, 6722, 315, 5616, 374, 26549, 13, 576,
        ],
    );
}

#[test]
#[ignore = "needs INFERLLM_MODELS"]
fn llama3_matches_transformers() {
    run(
        "Llama-3.2-1B-Instruct",
        PROMPT,
        &LLAMA_PROMPT,
        &[
            12366, 13, 578, 469, 3168, 301, 22703, 374, 7559, 304, 12366, 13, 578, 9928, 49606,
            16730, 374, 1101, 7559, 304, 12366, 13, 578, 11495,
        ],
    );
}

#[test]
#[ignore = "needs INFERLLM_MODELS"]
fn gptq_matches_transformers() {
    run(
        "Qwen3-0.6B-GPTQ-Int4",
        PROMPT,
        &QWEN_PROMPT,
        &[
            12095, 13, 576, 6722, 315, 9625, 374, 1083, 279, 6722, 315, 279, 3283, 315, 24209,
            86355, 13, 15920, 315, 279, 2701, 12239, 374, 4396,
        ],
    );
}

#[test]
#[ignore = "needs INFERLLM_MODELS"]
fn awq_matches_transformers() {
    run(
        "Llama-3.2-1B-Instruct-AWQ",
        PROMPT,
        &LLAMA_PROMPT,
        &[
            12366, 627, 791, 6864, 315, 9822, 374, 12366, 627, 791, 6864, 315, 9822, 374, 12366,
            627, 791, 6864, 315, 9822, 374, 12366, 627, 791,
        ],
    );
}

#[test]
#[ignore = "needs INFERLLM_MODELS"]
fn bitsandbytes_matches_transformers() {
    run(
        "Qwen3-0.6B-bnb-4bit",
        PROMPT,
        &QWEN_PROMPT,
        &[
            30743, 4950, 362, 13, 12095, 425, 13, 55201, 356, 13, 87693, 422, 13, 83957, 198,
            16141, 510, 785, 6722, 315, 9625, 374, 3070, 59604,
        ],
    );
}
