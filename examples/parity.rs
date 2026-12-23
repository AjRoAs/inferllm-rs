//! `parity MODEL REFERENCE.jsonl [--device cpu] [--batch 8] [--limit N] [--out FILE] [--fast]
//! [--one-by-one]`
//!
//! Translates the sources of a file made by scripts/reference.py and compares source tokens,
//! generated tokens, score and text with the reference. `--one-by-one` waits for
//! each sentence before the next. `--out` writes one translation per line.

use std::path::Path;
use std::time::Instant;
use translate_rs::{Language, Precision, Translator};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let option = |name: &str| args.iter().position(|a| a == name).map(|i| args[i + 1].clone());
    let device = forja::Device::open(&option("--device").unwrap_or("cpu".into())).unwrap();
    let other = Language::Other;
    let precision = if args.iter().any(|a| a == "--fast") { Precision::Q8 } else { Precision::Full };
    let mut t = Translator::open(Path::new(&args[0]), other, other, &device, precision).unwrap();
    if let Some(n) = option("--batch") {
        t.batch = n.parse().unwrap();
    }
    let limit = option("--limit").map_or(usize::MAX, |n| n.parse().unwrap());
    let rows: Vec<serde_json::Value> = std::fs::read_to_string(&args[1])
        .unwrap()
        .lines()
        .take(limit)
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let ids = |v: &serde_json::Value| -> Vec<u32> { serde_json::from_value(v.clone()).unwrap() };

    let sources: Vec<Vec<u32>> = rows.iter().map(|r| t.encode(r["source"].as_str().unwrap())).collect();
    let warm = Instant::now();
    t.hypotheses(&sources[..sources.len().min(2)]).unwrap();
    let warm = warm.elapsed();
    let start = Instant::now();
    let all = if args.iter().any(|a| a == "--one-by-one") {
        sources.iter().flat_map(|s| t.hypotheses(std::slice::from_ref(s)).unwrap()).collect()
    } else {
        t.hypotheses(&sources).unwrap()
    };
    let spent = start.elapsed().as_secs_f64();

    let (mut same_input, mut same_tokens, mut same_text, mut worst) = (0, 0, 0, 0f64);
    let mut out = String::new();
    for ((row, source), hypotheses) in rows.iter().zip(&sources).zip(&all) {
        let best = &hypotheses[0];
        let text = t.decode(&best.tokens);
        let want = row["text"].as_str().unwrap();
        same_input += (*source == ids(&row["input"])) as usize;
        same_text += (text == want) as usize;
        if best.tokens == ids(&row["tokens"]) {
            same_tokens += 1;
            worst = worst.max((best.score as f64 - row["score"].as_f64().unwrap()).abs());
        } else {
            println!(
                "source: {}\n  here:      {:.6} {text}\n  reference: {:.6} {want}",
                row["source"], best.score, row["score"]
            );
            for h in &hypotheses[1..] {
                println!("     {:.6} {}", h.score, t.decode(&h.tokens));
            }
        }
        out.push_str(&text);
        out.push('\n');
    }
    if let Some(path) = option("--out") {
        std::fs::write(path, out).unwrap();
    }
    let tokens: usize = all.iter().map(|h| h[0].tokens.len()).sum();
    println!(
        "{}: {} sentences; same source tokens {same_input}, same translation tokens {same_tokens}, same text {same_text}; \
         largest score difference {worst:.1e}; {spent:.2} s ({:.1} sentences/s, {:.0} tokens/s; first two {:.2} s)",
        device.name(),
        rows.len(),
        rows.len() as f64 / spent,
        tokens as f64 / spent,
        warm.as_secs_f64(),
    );
}
