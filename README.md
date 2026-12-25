# inferllm-rs

Generación de texto con modelos GGUF y de Hugging Face sobre [forja-rs](https://github.com/AjRoAs/forja-rs): el modelo, el tokenizador, las plantillas de chat y el muestreo. forja-rs pone lo genérico (lectura de pesos, tablas RoPE, caché KV, atención con GQA, productos con pesos cuantizados); aquí va solo lo que es propio de un modelo de lenguaje.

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
cargo run --release -- chat -m gemma-3-1b-it-Q8_0.gguf --system "Responde en una frase."   # una línea, un mensaje
cargo run --release -- chat -m Qwen3-0.6B-Q8_0.gguf -p "Hola" --vars '{"enable_thinking": false}'
cargo run --release -- serve -m Qwen3-0.6B-Q8_0.gguf --device cuda:0 --parallel 16 -c 4096   # http://127.0.0.1:8080/v1
cargo run --release -- template -m model.gguf --messages mensajes.json      # solo el texto de la plantilla
cargo run --release -- generate -m model.gguf -f largo.txt --rope-scaling yarn --rope-scale 4 --rope-orig-ctx 4096
```

## Qué incluye

- **Modelos:** arquitecturas `llama` (LLaMA y Mistral), `mistral3` (Ministral 3), `qwen2`, `qwen3`, `qwen35` (Qwen3.5, con atención lineal en tres de cada cuatro capas), `hunyuan-dense` (Hy-MT2), `gemma`, `gemma2` y `gemma3`. Biases en las proyecciones (Qwen2), RMSNorm por cabeza en `q` y `k` (Qwen3, Gemma 3), RMSNorm después de cada bloque, ventana deslizante y tope de puntuaciones (Gemma 2 y 3), GQA, embeddings atados. Pesos en cualquier tipo que forja lea: `f32`, `f16`, `bf16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q4_K`, `Q5_K`, `Q6_K`.
- **Directorios de Hugging Face** (`src/source.rs`): `config.json`, `tokenizer.json` y los pesos en safetensors o `pytorch_model.bin`, enteros o partidos. Pesos sin cuantizar o en GPTQ, AWQ, bitsandbytes de 4 bits, NVFP4 y MXFP8, que se usan sin abrirlos. Por dentro todo toma los nombres de GGUF, así que las reglas de `--quant` son las mismas (`output=q8_0`).
- **Perplejidad y matriz de importancia:** `perplexity` e `imatrix`, con los mismos fragmentos y el mismo cálculo que `llama-perplexity` y `llama-imatrix`. `--imatrix ARCHIVO` la usa al cuantizar, en cualquier orden.
- **Calibrar GPTQ y AWQ:** `gptq` y `awq` leen un directorio de Hugging Face y escriben otro que transformers carga. Por defecto, 4 bits en grupos de 128 y 128 fragmentos de 512 tokens.
- **Opciones comunes de forja** (`forja::Setup`): `--device`, `--dtype f32|f16|bf16`, `--imatrix` y `--quant FORMATOS`, que cuantiza al cargar cualquier matriz, con reglas por nombre. `convert` guarda el resultado en GGUF, también desde un directorio de Hugging Face; los formatos que GGUF no tiene (`mxfp8`, `nvfp4`, `nf4`) solo se usan al cargar.
- **Repartir el modelo:** `--device cuda:0+cpu` deja en la CPU las capas que no caben en la GPU, `--device 20@cuda:0+cpu` fija cuántas van a la GPU (`-ngl 21` en llama.cpp) y `--device auto` lo decide midiendo. Funciona con cualquier combinación de dispositivos, en todas las órdenes salvo `convert`, y da el mismo texto que un solo dispositivo ([resultados](docs/RESULTADOS.md#modelo-repartido-entre-dispositivos)). En `chat`, `-c N` guarda sitio para una conversación de N tokens.
- **Tokenizador:** BPE a nivel de byte (`tokenizer.ggml.model = gpt2`, o `tokenizer.json`) con los pre-tokenizadores `qwen2`, `qwen35`, `llama3`, `hunyuan-dense` y, en GGUF, `tekken`. SentencePiece (`tokenizer.ggml.model = llama`: LLaMA 2, Mistral, Gemma), solo desde GGUF. Tokens especiales y de usuario como llama.cpp.
- **Plantillas de chat** (`src/jinja.rs`, `src/template.rs`): la de `tokenizer.chat_template`, con el resultado de `apply_chat_template` de transformers. Admite herramientas, razonamiento y contenido por partes.
- **Conversación** (`chat`): cada mensaje lee solo lo nuevo; el resto sigue en la caché.
- **Varios textos a la vez** (`src/batch.rs`): secuencias de distinta longitud que entran y salen entre un paso y el siguiente, cada una con su caché. Un prompt largo se lee por partes y no para a los demás. Un prompt que empieza como algo ya leído sigue desde ahí. Si falta memoria en el dispositivo, los textos se turnan. Cada uno sale igual que solo ([resultados](docs/RESULTADOS.md#varias-peticiones-a-la-vez)).
- **Servidor** (`serve`, `src/server.rs`): `/v1/chat/completions` y `/v1/completions`, enteros o en streaming, `/v1/models` y `/health`. Admite `n`, varios prompts, `stop`, `seed`, `temperature`, `top_p`, `top_k`, `min_p`, `stream_options` y `chat_template_kwargs`. `--parallel N` textos a la vez (4), de `-c` tokens cada uno (8192); el resto espera. Solo escucha en `127.0.0.1` salvo con `--host`, y rechaza las peticiones de páginas web de otros sitios. `--api-key`, o `INFERLLM_API_KEY`, pide una clave.
- **Contextos largos:** RoPE lineal, YaRN y NTK dinámico. YaRN y lineal salen del archivo; `--rope-scaling none|linear|yarn|ntk --rope-scale N [--rope-orig-ctx N]` los cambia. Con `ntk`, el estiramiento se fija al empezar, para las posiciones de `-c` (por defecto, el prompt más `-n`).
- **Muestreo:** greedy (`--temp 0`, por defecto) o temperatura con top-k, top-p y min-p, en el orden de llama.cpp.
- **Caché:** `--cache f32` (por defecto) o `--cache f16`, que ocupa la mitad. Cada token se escribe en su sitio, sin copiar los anteriores. Solo las claves y los valores se redondean a `f16`; ggml, sin flash attention, redondea también `q` y las probabilidades.
- **Prompts largos:** pasan por las capas en partes de 512 tokens, como en llama.cpp.
- **Medir:** `inferllm-rs bench -m MODEL.gguf [-p 512] [-n 128] [--device cuda:0]` da tokens por segundo y memoria máxima, como `llama-bench`. `scripts/bench.py` los alterna con llama.cpp en cada ronda.

## La plantilla no es de fiar

Viene dentro del archivo del modelo, así que el intérprete de Jinja es propio y cerrado:

- **Sin salida al exterior:** solo ve las variables que recibe. No hay `include`, `import` ni `extends`, ni atributos de Python como `__class__`.
- **Con presupuesto:** cada paso, valor y trozo de texto gasta de un total. Un bucle sin fin o una cadena que se duplica acaban en error, no en un programa colgado o sin memoria.
- **Con profundidad máxima** en expresiones, llamadas y valores.

Lo comprueba el test `hostile_templates_fail`, con unas 60 plantillas hechas para romperlo.

## Por qué es un crate aparte

forja no lleva productos (regla 1 de su hoja de ruta). El tokenizador y el formato de chat solo sirven para texto, y el muestreo trabaja con los logits en la CPU, sin nada que pida un backend. Si transcribe-rs u otro producto necesita el tokenizador o el muestreo, puede depender de este crate.

## Comparación con llama.cpp

```sh
python scripts/compare_llama.py LLAMA_DIR target/release/inferllm-rs MODEL.gguf [--llama-args "-fa off -ctk f32 -ctv f32"]
python scripts/logprob_agreement.py target/release/inferllm-rs MODEL.gguf http://localhost:PORT1 http://localhost:PORT2
python scripts/compare_tokens.py LLAMA_DIR target/release/inferllm-rs MODEL.gguf ...
python scripts/compare_templates.py target/release/inferllm-rs PLANTILLA.jinja|MODEL.gguf ...
python scripts/quant_loss.py target/release/inferllm-rs F32.gguf --device cuda:0 -- q8=Q8_0.gguf q4k=F32.gguf,--quant,q4_k
```

`compare_llama.py` genera con greedy en los dos, prompt a prompt (`scripts/prompts.py`), y compara el texto y la tokenización del prompt. Si difieren, `inferllm-rs margin` dice en qué token y con qué diferencia de logits. `logprob_agreement.py` mide la diferencia de log-probabilidades de los 10 tokens más probables en cada posición contra uno o varios `llama-server`, y entre ellos como referencia.

`compare_formats.py` compara dos archivos del mismo modelo, y `compare_transformers.py`, un directorio de Hugging Face con transformers.

Resultados: [docs/RESULTADOS.md](docs/RESULTADOS.md).

## Límites

- **Tokenizadores que faltan:** WordPiece, Unigram y otros pre-tokenizadores de BPE.
- **Desde directorios de Hugging Face** faltan Mistral, Gemma, SentencePiece, tekken y YaRN: por ahora, solo con su GGUF.
- **Sin mezcla de expertos** (Mixtral) ni imágenes (Gemma 3, Ministral 3, Qwen3.5): solo texto.
- **Qwen3.5 no puede volver atrás:** su atención lineal guarda un resumen, no cada posición. `Session::truncate` a un punto anterior olvida todo, y `chat` vuelve a leer la conversación. Sus capas que adivinan varios tokens (`mtp`) no se usan, y GPTQ y AWQ no lo admiten.
- **Gemma 2 y 3 27B** tienen otra escala de atención, puesta según llama.cpp, pero no se han probado.
- **NTK** solo está comprobado contra las frecuencias de transformers: llama.cpp no lo tiene.
- **Jinja:** faltan `include`, `call`, herencia y bucles recursivos. `| safe` no escapa el texto que se le suma, como sí hace Jinja2.
- De Hugging Face, lo que no se reconoce es un error al abrir, no un texto malo: otros tipos de modelo o de RoPE, ventanas de atención, otro pre-tokenizador, bitsandbytes de 8 bits o tensores de más.
- De los modelos que cuantizan también las activaciones o la caché (NVFP4, MXFP8) solo se usan los pesos: lo demás sigue en `f32`.
- El texto no se normaliza a NFC, como en llama.cpp. El `tokenizer.json` de Qwen lo pide, así que un acento escrito como carácter aparte da otros tokens que en transformers.
- Si `model.safetensors.index.json` nombra un tensor que el archivo no tiene (pasa en shuyuej/Llama-3.2-1B-Instruct-GPTQ), abre el archivo directamente: `-m DIR/model.safetensors`.
- Calibrar guarda en la memoria del dispositivo los estados de todo el texto, y con AWQ también las entradas de cada matriz de la capa.
- `gptq` y `awq` dejan sin cuantizar la tabla de embeddings y la matriz de salida, y solo parten de un directorio de Hugging Face.
- **Varios textos a la vez en CUDA** generan entre 1,00 y 1,34 veces lo que llama.cpp en los cuatro modelos medidos, de 0,5B a 8B, y con pesos cuantizados en la CPU un texto puede salir distinto que solo ([medidas](docs/RESULTADOS.md#varias-peticiones-a-la-vez)).
- **El servidor** rechaza con un error lo que cambiaría la respuesta y no hace: herramientas, `response_format`, `logprobs`, `logit_bias`, penalizaciones, `echo`, `suffix`, imágenes y sonido. Los campos que no conoce los ignora sin avisar. No cifra (sin HTTPS) y solo compara una clave.
- Un cliente que cierra su mitad de escritura de la conexión cuenta como uno que se va, y su texto se cancela.
- La caché se reutiliza desde el principio del prompt; un trozo común en medio se vuelve a leer. No se guarda en disco.
- Con Qwen3.5, cuya atención lineal no puede volver atrás, solo sirve si el prompt nuevo sigue a todo lo ya leído. Además, sus textos simultáneos se calculan uno a uno en cada capa de atención, sin la ventaja del lote. Probado con un modelo pequeño de pesos al azar, no con uno real.
