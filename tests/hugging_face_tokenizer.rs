//! A tokenizer of Hugging Face against the `tokenizers` library.
//!
//! `TOKENIZER_DIR=DIR TOKENIZER_CASES=FILE.json cargo test --test hugging_face_tokenizer -- --ignored`,
//! where the file is a list of `{"text": ..., "ids": [...]}`.

use inferllm_rs::Tokenizer;

#[test]
#[ignore = "needs a tokenizer and its reference"]
fn ids_match() {
    let var = |name: &str| std::env::var(name).expect(name);
    let t = Tokenizer::from_hugging_face(var("TOKENIZER_DIR").as_ref()).unwrap();
    let cases = std::fs::read(var("TOKENIZER_CASES")).unwrap();
    let cases: Vec<serde_json::Value> = serde_json::from_slice(&cases).unwrap();
    assert!(!cases.is_empty());
    let mut wrong = 0;
    for case in &cases {
        let text = case["text"].as_str().unwrap();
        let ids = case["ids"].as_array().unwrap();
        let ids: Vec<u32> = ids.iter().map(|v| v.as_u64().unwrap() as u32).collect();
        let ours = t.encode_raw(text, true);
        if ours != ids {
            wrong += 1;
            println!("{text:?}\n  ours   {ours:?}\n  theirs {ids:?}");
        }
    }
    assert_eq!(wrong, 0, "of {}", cases.len());
}
