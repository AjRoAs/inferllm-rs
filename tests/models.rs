//! Greedy generation of real models. The expected ids of the GGUF files spell llama.cpp's text
//! (`llama-completion --temp 0 -dev none -fa off -ctk f32 -ctv f32`): scripts/compare_llama.py
//! found the same 128 tokens of text and the same prompt tokens. Those of the directories of
//! Hugging Face are transformers' in `f32`, by scripts/compare_transformers.py. The models are
//! large, so these tests only run when asked:
//!
//! `INFERLLM_MODELS=DIR cargo test --release -- --ignored`
//!
//! DIR holds the `f32` copies that `cargo run --release --example widen` writes from the `Q8_0`
//! files of Qwen/Qwen3-0.6B-GGUF, Qwen/Qwen2.5-0.5B-Instruct-GGUF,
//! bartowski/Llama-3.2-1B-Instruct-GGUF, ggml-org/gemma-3-270m-it-GGUF and
//! TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF, and the directories Qwen/Qwen3-0.6B,
//! unsloth/Llama-3.2-1B-Instruct, JunHowie/Qwen3-0.6B-GPTQ-Int4, AMead10/Llama-3.2-1B-Instruct-AWQ
//! and unsloth/Qwen3-0.6B-bnb-4bit, by the last part of their names. A missing model is a failure,
//! not a skip.

use forja::{DType, Setup, io::Recipe};
use inferllm_rs::{Chat, Model, RopeScaling, Sampler, Source, Tokenizer, generate};

fn open(file: &str) -> Source {
    let dir = std::env::var("INFERLLM_MODELS").expect("INFERLLM_MODELS is not set");
    // What `--device` takes, also several: `8@cuda:0+cpu`.
    let device = std::env::var("FORJA_TEST_DEVICE").unwrap_or_else(|_| "cpu".into());
    let mut setup = Setup::from_args(&mut vec!["--device".into(), device]).unwrap();
    setup.recipe = Recipe::new().float(DType::F32).unwrap();
    let source = Source::open(format!("{dir}/{file}"), &setup).unwrap();
    source.place(&setup, 1024, None).unwrap()
}

fn greedy(model: &Model, tokenizer: &Tokenizer, ids: &[u32], max: usize) -> Vec<u32> {
    let mut session = model.session(None);
    let mut sampler = Sampler::greedy();
    generate(model, &mut session, tokenizer, &mut sampler, ids, max, |_| {})
}

fn run(file: &str, prompt: &str, want_prompt: &[u32], want: &[u32]) {
    let source = open(file);
    let tokenizer = source.tokenizer().unwrap();
    let model = source.load().unwrap();
    let ids = tokenizer.encode(prompt, true);
    assert_eq!(ids, want_prompt, "{file}: prompt tokens");
    let got = greedy(&model, &tokenizer, &ids, want.len());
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

/// Every answer of a conversation, which reads only what is new, is the one that a new session gives
/// to the whole text.
#[test]
#[ignore = "needs INFERLLM_MODELS"]
fn conversation_answers_as_from_the_start() {
    let source = open("gemma-3-270m-it-F32.gguf");
    let tokenizer = source.tokenizer().unwrap();
    let template = source.template().unwrap();
    let model = source.load().unwrap();
    let mut chat = Chat::new(&model, &tokenizer, &template, model.session(None));
    chat.push("system", "Answer in one line.");
    let mut sampler = Sampler::greedy();
    for (i, text) in [
        "Name three colors.",
        "Now three animals.",
        "And three cities.",
    ]
    .into_iter()
    .enumerate()
    {
        // The second answer is cut: its last token has not been through the model.
        let max = if i == 1 { 5 } else { 40 };
        let turn = chat.send(text, &mut sampler, max, |_| {}).unwrap();
        assert!(
            i == 0 || turn.read < turn.prompt / 2,
            "{} of {}",
            turn.read,
            turn.prompt
        );
        let before = serde_json::Value::from(chat.messages[..chat.messages.len() - 1].to_vec());
        let whole = template.render(&before, &chat.vars, true).unwrap();
        let ids = tokenizer.encode_chat(&whole);
        assert_eq!(ids.len(), turn.prompt);
        let want = greedy(&model, &tokenizer, &ids, max);
        assert_eq!(turn.text, tokenizer.decode(&want, false));
        assert!(!turn.text.is_empty());
    }
}

#[test]
#[ignore = "needs INFERLLM_MODELS"]
fn gemma3_matches_llama_cpp() {
    run(
        "gemma-3-270m-it-F32.gguf",
        PROMPT,
        &[2, 818, 5279, 529, 7001, 563],
        &[
            9079, 236761, 108, 818, 5279, 529, 7001, 563, 9079, 236761, 108, 818, 5279, 529, 7001,
            563, 9079, 236761, 108, 818, 3890, 563, 5213, 50429,
        ],
    );
}

/// LLaMA 2's tokenizer.
#[test]
#[ignore = "needs INFERLLM_MODELS"]
fn tinyllama_matches_llama_cpp() {
    run(
        "tinyllama-1.1b-chat-v1.0-F32.gguf",
        PROMPT,
        &[1, 450, 7483, 310, 3444, 338],
        &[
            3681, 29889, 13, 13, 29906, 29889, 350, 29889, 315, 29889, 450, 7483, 310, 7400, 338,
            13476, 10011, 29889, 13, 13, 29941, 29889, 319, 29889,
        ],
    );
}

/// `scripts/compare_llama.py --long 380` with YaRN by 4 from 4096 positions, in both programs.
#[test]
#[ignore = "needs INFERLLM_MODELS"]
fn yarn_matches_llama_cpp() {
    let code = |i: usize| (i * 7919 + 1234) % 9000 + 1000;
    let mut prompt = String::new();
    for i in 1..=380 {
        let (day, code) = (i * 37 % 365, code(i));
        prompt += &format!("Box {i} was packed on day {day} and its code is {code}.\n");
    }
    prompt.push('\n');
    for i in [380 / 7, 380 / 2, 375] {
        prompt += &format!("The code of box {i} is {}.\n", code(i));
    }
    prompt += &format!("The code of box {} is", 380 / 3);

    let source = open("Qwen3-0.6B-F32.gguf");
    let tokenizer = source.tokenizer().unwrap();
    let mut model = source.load().unwrap();
    let ids = tokenizer.encode(&prompt, true);
    assert_eq!(ids.len(), 8569);
    model.config.scale_rope(RopeScaling::Yarn {
        factor: 4.0,
        trained: Some(4096),
    });
    let want = [
        220, 19, 21, 19, 23, 624, 785, 2038, 315, 3745, 220, 16, 24, 23, 374, 220, 19, 16, 24, 21,
        624, 785, 2038, 315,
    ];
    assert_eq!(greedy(&model, &tokenizer, &ids, want.len()), want);
}
