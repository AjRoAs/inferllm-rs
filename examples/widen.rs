//! Writes a copy of a GGUF model with every quantized or half-precision tensor in `f32`.
//!
//! `cargo run --release --example widen -- IN.gguf OUT.gguf`
//!
//! With `f32` weights llama.cpp multiplies in `f32` too, without rounding the activations to 8
//! bits, so its results and forja's differ only by the order of additions: the way to compare
//! greedy text over long generations. The file is written by forja's GGUF writer, so llama.cpp
//! loading it also checks that writer.

use forja::io::gguf::{self, Gguf, Value};
use forja::{DType, Device};

fn main() -> forja::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [input, output] = &args[..] else {
        eprintln!("usage: widen IN.gguf OUT.gguf");
        std::process::exit(2);
    };
    let g = Gguf::open(input)?;
    let cpu = Device::cpu();
    let mut tensors = std::collections::BTreeMap::new();
    for name in g.tensors.keys() {
        let t = g.tensor(name, &cpu)?;
        let t = if t.dtype() != DType::I32 {
            t.to_dtype(DType::F32)
        } else {
            t
        };
        tensors.insert(name.clone(), t);
    }
    let mut metadata = g.metadata.clone();
    // llama_ftype 0: every tensor in f32.
    metadata.insert("general.file_type".into(), Value::U32(0));
    gguf::save(output, &metadata, &tensors)?;
    eprintln!("{} tensors written to {output}", tensors.len());
    Ok(())
}
