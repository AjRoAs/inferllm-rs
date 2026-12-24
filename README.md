# inferllm-rs

Generación de texto con modelos GGUF y de Hugging Face sobre [forja-rs](https://github.com/AjRoAs/forja-rs): el modelo, el tokenizador y el muestreo. forja-rs pone lo genérico (lectura de pesos, tablas RoPE, caché KV, atención con GQA, productos con pesos cuantizados); aquí va solo lo que es propio de un modelo de lenguaje.

```sh
cargo run --release -- generate -m Qwen3-0.6B-Q8_0.gguf -p "The capital of France is" -n 64
cargo run --release -- generate -m Qwen3-0.6B-GPTQ-Int4/ -p "..."          # directorio de Hugging Face
cargo run --release -- generate -m model.gguf -p "..." --device cuda:0 --temp 0.7 --seed 3
cargo run --release -- generate -m model.gguf -p "..." --device cuda:0 --quant q4_k,output=q8_0
cargo run --release -- convert -m model.gguf -o model-q4.gguf --quant q4_k
cargo run --release -- convert -m Qwen3-0.6B/ -o qwen3.gguf                # de safetensors a GGUF
cargo run --release -- imatrix -m model-f32.gguf -f texto.txt -o model.imatrix.gguf --device cuda:0
cargo run --release -- convert -m model-f32.gguf -o model-q4.gguf --quant q4_k,token_embd=q8_0 --imatrix model.imatrix.gguf
cargo run --release -- gptq -m DIRECTORIO_HF -f texto.txt -o SALIDA_HF --device cuda:0
cargo run --release -- perplexity -m SALIDA_HF -f prueba.txt --device cuda:0
cargo run --release -- tokenize -m model.gguf -p "<|im_start|>user\nhola<|im_end|>"
```

## Qué incluye

- **Modelos:** arquitecturas `qwen2`, `qwen3` y `llama`. Biases en las proyecciones (Qwen2), RMSNorm por cabeza en `q` y `k` (Qwen3), GQA, embeddings atados. Pesos en cualquier tipo que forja lea: `f32`, `f16`, `bf16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q4_K`, `Q5_K`, `Q6_K`.
- **Directorios de Hugging Face** (`src/source.rs`): `config.json`, `tokenizer.json` y los pesos en safetensors o `pytorch_model.bin`, enteros o partidos. Pesos sin cuantizar o en GPTQ, AWQ, bitsandbytes de 4 bits, NVFP4 y MXFP8, que se usan sin abrirlos. Por dentro todo toma los nombres de GGUF, así que las reglas de `--quant` son las mismas (`output=q8_0`).
- **Perplejidad y matriz de importancia:** `perplexity` e `imatrix`, con los mismos fragmentos y el mismo cálculo que `llama-perplexity` y `llama-imatrix`. `--imatrix ARCHIVO` la usa al cuantizar, en cualquier orden.
- **Calibrar GPTQ y AWQ:** `gptq` y `awq` leen un directorio de Hugging Face y escriben otro que transformers carga. Por defecto, 4 bits en grupos de 128 y 128 fragmentos de 512 tokens.
- **Opciones comunes de forja** (`forja::Setup`): `--device`, `--dtype f32|f16|bf16`, `--imatrix` y `--quant FORMATOS`, que cuantiza al cargar cualquier matriz, con reglas por nombre. `convert` guarda el resultado en GGUF, también desde un directorio de Hugging Face; los formatos que GGUF no tiene (`mxfp8`, `nvfp4`, `nf4`) solo se usan al cargar.
- **Tokenizador:** BPE a nivel de byte (`tokenizer.ggml.model = gpt2`, o `tokenizer.json`) con los pre-tokenizadores `qwen2` y `llama3`, tokens especiales y de usuario como llama.cpp.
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

`compare_formats.py` compara dos archivos del mismo modelo, y `compare_transformers.py`, un directorio de Hugging Face con transformers.

Resultados: [docs/RESULTADOS.md](docs/RESULTADOS.md).

## Límites

- Solo `gpt2` (BPE de bytes). Faltan SentencePiece (`llama` en GGUF: LLaMA 2, Mistral, Gemma) y WordPiece.
- RoPE sin YaRN ni NTK; solo escalado lineal.
- Sin plantillas de chat: el prompt se escribe con sus marcas (`<|im_start|>...`).
- De Hugging Face, lo que no se reconoce es un error al abrir, no un texto malo: otros tipos de modelo o de RoPE, ventanas de atención, otro pre-tokenizador, bitsandbytes de 8 bits o tensores de más.
- De los modelos que cuantizan también las activaciones o la caché (NVFP4, MXFP8) solo se usan los pesos: lo demás sigue en `f32`.
- El texto no se normaliza a NFC, como en llama.cpp. El `tokenizer.json` de Qwen lo pide, así que un acento escrito como carácter aparte da otros tokens que en transformers.
- Si `model.safetensors.index.json` nombra un tensor que el archivo no tiene (pasa en shuyuej/Llama-3.2-1B-Instruct-GPTQ), abre el archivo directamente: `-m DIR/model.safetensors`.
- Calibrar guarda en la memoria del dispositivo los estados de todo el texto, y con AWQ también las entradas de cada matriz de la capa.
- `gptq` y `awq` dejan sin cuantizar la tabla de embeddings y la matriz de salida, y solo parten de un directorio de Hugging Face.
- Un solo flujo; sin lotes de varias secuencias.
