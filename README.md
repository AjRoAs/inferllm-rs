# inferllm-rs

Generación de texto con modelos GGUF sobre [forja-rs](https://github.com/AjRoAs/forja-rs): el modelo, el tokenizador y el muestreo. forja-rs pone lo genérico (lectura de GGUF, tablas RoPE, caché KV, atención con GQA, productos con pesos cuantizados); aquí va solo lo que es propio de un modelo de lenguaje.

```sh
cargo run --release -- generate -m Qwen3-0.6B-Q8_0.gguf -p "The capital of France is" -n 64
cargo run --release -- generate -m model.gguf -p "..." --device cuda:0 --temp 0.7 --seed 3
cargo run --release -- generate -m model.gguf -p "..." --device cuda:0 --quant q4_k,output=q8_0
cargo run --release -- convert -m model.gguf -o model-q4.gguf --quant q4_k
cargo run --release -- tokenize -m model.gguf -p "<|im_start|>user\nhola<|im_end|>"
```

## Qué incluye

- **Modelos:** arquitecturas `qwen2`, `qwen3` y `llama` de GGUF. Biases en las proyecciones (Qwen2), RMSNorm por cabeza en `q` y `k` (Qwen3), GQA, embeddings atados. Pesos en cualquier tipo que forja lea: `f32`, `f16`, `bf16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q4_K`, `Q5_K`, `Q6_K`.
- **Opciones comunes de forja** (`forja::Setup`): `--device`, `--dtype f32|f16|bf16` y `--quant FORMATOS`, que cuantiza al cargar cualquier matriz, con reglas por nombre. `convert` guarda el resultado en GGUF; los formatos que GGUF no tiene (`mxfp8`, `nvfp4`, `nf4`) solo se usan al cargar.
- **Tokenizador:** BPE a nivel de byte (`tokenizer.ggml.model = gpt2`) con los pre-tokenizadores `qwen2` y `llama3`, tokens especiales y de usuario como llama.cpp.
- **Muestreo:** greedy (`--temp 0`, por defecto) o temperatura con top-k, top-p y min-p, en el orden de llama.cpp.
- **Caché:** `--cache f32` (por defecto) o `--cache f16`, que ocupa la mitad. Cada token se escribe en su sitio, sin copiar los anteriores. Solo las claves y los valores se redondean a `f16`; ggml, sin flash attention, redondea también `q` y las probabilidades.
- **Prompts largos:** pasan por las capas en partes de 512 tokens, como en llama.cpp.
- **Medir:** `inferllm-rs bench -m MODEL.gguf [-p 512] [-n 128] [--device cuda:0]` da tokens por segundo y memoria máxima, como `llama-bench`. `scripts/bench.py` los alterna con llama.cpp en cada ronda.

## Por qué es un crate aparte

forja no lleva productos (regla 1 de su hoja de ruta). El tokenizador y el formato de chat solo sirven para texto, y el muestreo trabaja con los logits en la CPU, sin nada que pida un backend. Si transcribe-rs u otro producto necesita el tokenizador o el muestreo, puede depender de este crate.

## Comparación con llama.cpp

```sh
python scripts/compare_llama.py LLAMA_DIR target/release/inferllm-rs MODEL.gguf [--llama-args "-fa off -ctk f32 -ctv f32"]
python scripts/logprob_agreement.py target/release/inferllm-rs MODEL.gguf http://localhost:PORT1 http://localhost:PORT2
```

`compare_llama.py` genera con greedy en los dos, prompt a prompt (`scripts/prompts.py`), y compara el texto y la tokenización del prompt. Si difieren, `inferllm-rs margin` dice en qué token y con qué diferencia de logits. `logprob_agreement.py` mide la diferencia de log-probabilidades de los 10 tokens más probables en cada posición contra uno o varios `llama-server`, y entre ellos como referencia.

Resultados: [docs/RESULTADOS.md](docs/RESULTADOS.md).

## Límites

- Solo `gpt2` (BPE de bytes). Faltan SentencePiece (`llama` en GGUF: LLaMA 2, Mistral, Gemma) y WordPiece.
- RoPE sin YaRN ni NTK; solo escalado lineal.
- Sin plantillas de chat: el prompt se escribe con sus marcas (`<|im_start|>...`).
- La configuración y el tokenizador solo se leen de GGUF, no de `config.json` y `tokenizer.json`.
- Un solo flujo; sin lotes de varias secuencias.
