//! Writes a copy of a GGUF model with every quantized or half-precision tensor in `f32`.
//!
//! `cargo run --release --example widen -- IN.gguf OUT.gguf`
//!
//! With `f32` weights llama.cpp multiplies in `f32` too, without rounding the activations to 8
//! bits, so its results and forja's differ only by the order of additions: the way to compare
//! greedy text over long generations. The file is written by forja's GGUF writer, so llama.cpp
//! loading it also checks that writer.

use forja::DType;
use forja::io::{Recipe, Weights};

fn main() -> forja::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [input, output] = &args[..] else {
        eprintln!("usage: widen IN.gguf OUT.gguf");
        std::process::exit(2);
    };
    let weights = Weights::open(input)?.recipe(Recipe::new().rule(".", DType::F32)?);
    weights.save(output)?;
    eprintln!("{} tensors written to {output}", weights.names().count());
    Ok(())
}
