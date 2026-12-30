//! Where the time of a model goes, by kernel, reading a prompt and generating.
//!
//! `cargo run --release --example profile -- MODEL.gguf [--device cuda:0] [PROMPT] [TOKENS]`

use forja::Setup;
use forja::profile::Profile;
use inferllm_rs::source::Source;
use std::time::Instant;

fn main() -> forja::Result<()> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let setup = Setup::from_args(&mut args)?;
    let Some(path) = args.first() else {
        eprintln!("usage: profile MODEL.gguf [--device ID] [PROMPT] [TOKENS]");
        std::process::exit(2);
    };
    let number = |i: usize, other: usize| args.get(i).and_then(|n| n.parse().ok()).unwrap_or(other);
    let (prompt, tokens) = (number(1, 512), number(2, 16));
    let model = Source::open(path, &setup)?.place(&setup, prompt + tokens, None)?.load()?;
    let device = model.embed(&[0]).device().clone();
    let ids: Vec<u32> = (0..prompt as u32).map(|i| 1000 + i * 7 % 5000).collect();
    let read = || {
        let mut session = model.session(None);
        session.reserve(prompt);
        model.forward(&ids, &mut session).to_vec();
    };
    let write = || {
        let mut session = model.session(None);
        session.reserve(tokens);
        for id in 0..tokens as u32 {
            model.forward(&[1000 + id], &mut session).to_vec();
        }
    };
    setup.run(|| {
        forja::no_grad(|| {
            for (name, count, run) in [("prompt", 1, &read as &dyn Fn()), ("token", tokens, &write)] {
                // The kernels that are generated on the way are not part of what is measured.
                (0..3).for_each(|_| run());
                let start = Instant::now();
                run();
                let clean = start.elapsed().as_secs_f64() * 1e3 / count as f64;
                let (_, report) = Profile::new(&device).run(run)?;
                let [wall, busy] = [report.wall, report.busy].map(|s| s * 1e3 / count as f64);
                println!("{name}: {clean:.2} ms, and profiled {wall:.2} ms with {busy:.2} ms of kernels");
                for (kernel, launches, seconds) in report.by_kernel() {
                    let ms = seconds * 1e3 / count as f64;
                    println!("{ms:9.3} ms {:7.1} launches  {kernel}", launches as f64 / count as f64);
                }
            }
            Ok(())
        })
    })
}
