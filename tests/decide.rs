//! Decisions of inferllm-decide with a small random model: the same as reading each prompt alone.

mod small;

use inferllm_decide::Request;
use inferllm_rs::{Source, Template};
use serde_json::{Value as Json, json};
use small::{Dir, setup, write};

fn replace(dir: &Dir, file: &str, changes: &[(&str, &str)]) {
    let path = dir.0.join(file);
    let mut text = std::fs::read_to_string(&path).unwrap();
    for (from, to) in changes {
        assert!(text.contains(from), "{from}");
        text = text.replace(from, to);
    }
    std::fs::write(path, text).unwrap();
}

fn request() -> Json {
    json!({"state": "My order is late", "questions": {
        "route": {"type": "choice", "instructions": "Who?", "criteria": {"billing": null, "shipping": "late", "sales": null}},
        "angry": {"type": "noul", "instructions": "Angry?"},
        "urgency": {"type": "score", "instructions": "Urgent?", "criteria": ["no", "a bit", "yes"]}}})
}

#[test]
fn answers_of_a_model() {
    let dir = Dir::new("decide");
    write(&dir, 2);
    let (setup, template) = (setup(), Template::of("chatml", Vec::new()).unwrap());
    // Its vocabulary has no token for Yes.
    let source = Source::open(&dir.0, &setup).unwrap();
    let error = Request::new(&request()).unwrap().prompts(&source.tokenizer().unwrap(), &template).err().unwrap();
    assert!(error.to_string().contains("Yes"), "{error}");

    replace(&dir, "tokenizer.json", &[
        (r#","he":256,"hel":257"#, ""),
        (r#"["he","l"]"#, r#"["h","e"]"#),
        (r#""added_tokens":["#, r#""added_tokens":[{"id":256,"content":"Yes","special":false},{"id":257,"content":"No","special":false},"#),
    ]);
    replace(&dir, "tokenizer.json", &[(r#""merges":["h e",["h","e"]]"#, r#""merges":[]"#)]);
    let source = Source::open(&dir.0, &setup).unwrap();
    let tokenizer = source.tokenizer().unwrap();
    let prompts = Request::new(&request()).unwrap().prompts(&tokenizer, &template).unwrap();
    let mut model = source.load().unwrap();
    model.config.context = prompts.room() - 1;
    assert!(prompts.answers(&model, None).unwrap_err().to_string().contains("context"));
    model.config.context = prompts.room();
    let got = setup.run(|| prompts.answers(&model, None)).unwrap();

    // The logits of some tokens after a prompt that is read alone, from its start.
    let logits = |user: &str, labels: &[&str]| -> Vec<f64> {
        let system = "You are a decision function. You will be given a state and one question. Reply with the answer label only: \
            no words, no punctuation, no explanation.";
        let text = format!("<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\nState:\nMy order is late\n\nQuestion: {user}\
            <|im_end|>\n<|im_start|>assistant\n");
        let all = forja::no_grad(|| model.forward(&tokenizer.encode_chat(&text), &mut model.session(None)).to_vec());
        labels.iter().map(|l| all[tokenizer.encode_raw(l, false)[0] as usize] as f64).collect()
    };
    let soft = |x: &[f64]| -> Vec<f64> {
        let all: f64 = x.iter().map(|x| x.exp()).sum();
        x.iter().map(|x| x.exp() / all).collect()
    };
    let close = |got: &Json, want: f64| assert!((got.as_f64().unwrap() - want).abs() < 1e-4, "{got} {want}");

    let names = ["billing", "shipping: late", "sales"];
    let mut sums = [0.0; 3];
    for shift in 0..3 {
        let [a, b, c] = [0, 1, 2].map(|j| names[(j + shift) % 3]);
        let user = format!("Who?\nOptions:\nA. {a}\nB. {b}\nC. {c}\nAnswer with the letter only.");
        for (j, p) in soft(&logits(&user, &["A", "B", "C"])).into_iter().enumerate() {
            // AnyJev's least probability: the logits of a random model are far apart.
            sums[(j + shift) % 3] += p.max(1e-12).ln() / 3.0;
        }
    }
    let want = soft(&sums);
    for (name, p) in ["billing", "shipping", "sales"].into_iter().zip(&want) {
        close(&got["answers"]["route"]["probabilities"][name], *p);
    }
    let best = (0..3).max_by(|&a, &b| want[a].total_cmp(&want[b])).unwrap();
    assert_eq!(got["answers"]["route"]["choice"], ["billing", "shipping", "sales"][best]);

    let [a, b] = ["Yes or No", "No or Yes"].map(|order| soft(&logits(&format!("Angry?\nAnswer {order}."), &["Yes", "No"])));
    close(&got["answers"]["angry"]["noul"], soft(&[0, 1].map(|i| (a[i].max(1e-12).ln() + b[i].max(1e-12).ln()) / 2.0))[0]);

    let user = "Urgent?\nPick the level that applies (the levels are ordered):\n1. no\n2. a bit\n3. yes\nAnswer with the number only.";
    let p = soft(&logits(user, &["1", "2", "3"]));
    close(&got["answers"]["urgency"]["score"], p[1] + 2.0 * p[2]);
}
