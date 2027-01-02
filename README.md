# inferllm-rs

<img src="assets/logo.svg" alt="logo de inferllm: un escudo con unas tenazas que bajan un cerebro al rojo hasta el yunque; sus pliegues forman una A" width="420">

Generación de texto con modelos GGUF y de Hugging Face sobre [forja-rs](https://github.com/AjRoAs/forja-rs): el modelo, el tokenizador, las plantillas de chat y el muestreo. forja-rs pone lo genérico (lectura de pesos, tablas RoPE, caché KV, atención con GQA, productos con pesos cuantizados); aquí va solo lo que es propio de un modelo de lenguaje.

`forja-rs` es una dependencia por ruta: hay que clonarla junto a este repositorio.

```sh
cargo run --release -- generate -m Qwen3-0.6B-Q8_0.gguf -p "The capital of France is" -n 64
cargo run --release -- chat -hf Qwen/Qwen3-0.6B-GGUF:Q8_0                 # lo descarga la primera vez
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
cargo run --release -- serve --models-dir ~/models --device cuda:0         # página web en http://127.0.0.1:8080
cargo run --release -- template -m model.gguf --messages mensajes.json      # solo el texto de la plantilla
cargo run --release -- generate -m model.gguf -f largo.txt --rope-scaling yarn --rope-scale 4 --rope-orig-ctx 4096
cargo run --release -- server -m model.gguf -ngl 99 -c 8192                 # como llama-server
cargo run --release -- decide -m Qwen3-0.6B-Q8_0.gguf -f pregunta.json       # probabilidad de cada respuesta
cargo run --release -- translate --from es --to en "Hola, mundo."           # traduce sin conexión
```

Todas las opciones: [docs/CLI.md](docs/CLI.md). La API del servidor: [docs/API.md](docs/API.md). Tabla frente a llama.cpp, con las familias de modelos: [docs/COMPARATIVA.md](docs/COMPARATIVA.md). Lo que falta y en qué orden: [docs/PLAN.md](docs/PLAN.md).

## Qué incluye

- **Modelos:** arquitecturas `llama` (LLaMA y Mistral), `mistral3` (Ministral 3), `qwen2`, `qwen3`, `qwen35` (Qwen3.5, con atención lineal en tres de cada cuatro capas) y `qwen35moe` (el mismo con expertos, como Qwen3.5-35B-A3B), `qwen3next` (Qwen3-Next), `qwen4exp` (Qwen4, con expertos como Qwen4-35B-A3B y sin ellos), `hunyuan-dense` (Hy-MT2), `gemma`, `gemma2`, `gemma3`, `gemma4` (E2B, E4B, 26B con expertos y 31B), Mixtral (`llama` con expertos), `qwen2moe` y `qwen3moe`, `mamba`, `mamba2`, `rwkv7` (solo desde GGUF), los híbridos `granitehybrid` (Granite 4 H), `falcon-h1` y `jamba`, `lfm2` (LFM2 y LFM2.5 de Liquid AI, también el texto de los de imagen) y `lfm2moe` (los mismos con expertos, como LFM2-8B-A1B), `lfm3` (LFM3, también el texto de los de imagen), y `dory2` (Nemotron Labs Dory 2.0, que repite sus capas centrales; `--loops N` dice cuántas veces). También `arcee`, `cohere2`, `command-r`, `ernie4_5`, `exaone4`, `glm4`, `gptneox`, `granite`, `nemotron`, `olmo`, `olmo2` (y OLMo 3), `phi2`, `phi3`, `seed_oss`, `smollm3`, `stablelm` y `starcoder2`. Y con expertos: `deepseek2` (DeepSeek V2, V3 y R1, con atención latente), `glm4moe`, `dots1`, `olmoe`, `granitemoe`, `ernie4_5-moe`, `cohere2moe`, `gpt-oss` (con sus pesos MXFP4, desde GGUF), `mistral4` (Mistral Small 4, desde GGUF), `hunyuan-moe` (Hunyuan-A13B), `hy_v3` (Hy3), `minimax-m2` (MiniMax M2, desde GGUF), `mellum` (Mellum 2), `exaone-moe` (K-EXAONE), `flint` y `granite_swa` (Granite Swash, también sin expertos). Y las que leen un texto entero y dan su vector o una puntuación: `bert` (con RoBERTa y XLM-RoBERTa), `nomic-bert`, `modern-bert`, `eurobert`, `jina-bert-v2`, `jina-bert-v3`, `neo-bert`, `nomic-bert-moe` (Nomic Embed v2), `t5encoder` y `gemma-embedding`. Y `t5` (FLAN-T5), que lee un texto entero y escribe otro ([límites](docs/ARQUITECTURAS.md#t5)). Y las que escriben por difusión: `dream`, `llada`, `llada-moe` y `rnd1`. Biases en las proyecciones (Qwen2), RMSNorm por cabeza en `q` y `k` (Qwen3, Gemma 3), RMSNorm después de cada bloque, ventana deslizante y tope de puntuaciones (Gemma 2 y 3), GQA, embeddings atados. Pesos en cualquier tipo que forja lea: `f32`, `f16`, `bf16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, de `Q2_K` a `Q6_K`, los `IQ`, `TQ1_0`, `TQ2_0` y `MXFP4`.
- **Otras arquitecturas, sin recompilar:** `--arch ARCHIVO.json` combina las piezas que hay ([formato](docs/ARQUITECTURAS.md#arquitectura-externa-sin-tocar-el-código)).
- **Directorios de Hugging Face** (`crates/inferllm-model/src/source.rs`): `config.json`, `tokenizer.json` y los pesos en safetensors o `pytorch_model.bin`, enteros o partidos. Pesos sin cuantizar o en GPTQ, AWQ, bitsandbytes de 4 bits, NVFP4 y MXFP8, que se usan sin abrirlos. Por dentro todo toma los nombres de GGUF, así que las reglas de `--quant` son las mismas (`output=q8_0`).
- **Perplejidad y matriz de importancia:** `perplexity` e `imatrix`, con los mismos fragmentos y el mismo cálculo que `llama-perplexity` y `llama-imatrix`. `--imatrix ARCHIVO` la usa al cuantizar, en cualquier orden.
- **Calibrar GPTQ y AWQ:** `gptq` y `awq` leen un directorio de Hugging Face y escriben otro que transformers carga. Por defecto, 4 bits en grupos de 128 y 128 fragmentos de 512 tokens.
- **Opciones comunes de forja** (`forja::Setup`): `--device`, `--dtype f32|f16|bf16`, `--imatrix` y `--quant FORMATOS`, que cuantiza al cargar cualquier matriz, con reglas por nombre. `convert` guarda el resultado en GGUF, también desde un directorio de Hugging Face; los formatos que GGUF no tiene (`mxfp8`, `nvfp4`, `nf4`) solo se usan al cargar.
- **Adaptadores LoRA:** `--lora ARCHIVO` y `--lora-scaled ARCHIVO:FUERZA`, en GGUF o de PEFT, aparte de los pesos y también sobre cuantizados. `convert` los funde. En el servidor, cada petición puede elegir cuáles y con qué fuerza, y con `--lora-dir` se cargan y se quitan en marcha ([detalles](docs/CLI.md#adaptadores-lora)).
- **Repartir el modelo:** `--device cuda:0+cpu` deja en la CPU las capas que no caben en la GPU, `--device 20@cuda:0+cpu` fija cuántas van a la GPU (`-ngl 21` en llama.cpp) y `--device auto` lo decide midiendo. Funciona con cualquier combinación de dispositivos, en todas las órdenes salvo `convert`, y da el mismo texto que un solo dispositivo ([resultados](docs/RESULTADOS.md#modelo-repartido-entre-dispositivos)). En `chat`, `-c N` guarda sitio para una conversación de N tokens.
- **Expertos en la RAM:** si un modelo de expertos no cabe en la GPU, `cuda:0+cpu` saca primero los expertos de las capas justas y deja en la GPU todo lo demás. `--cpu-moe` y `--n-cpu-moe N` lo fijan a mano. Con `--moe-copies` la GPU tiene además copias de los expertos de la RAM que más se usan ([detalles](docs/CLI.md)); está apagado porque no se ha medido en una GPU. Mismo resultado con Vulkan por software; en una GPU de verdad no se ha medido si van más rápido.
- **Prompts con un modelo repartido:** con `cuda:0+cpu`, la GPU lee los prompts también por las capas que están en la RAM o en el disco: cada una se copia, calcula hasta 512 tokens de una vez y se suelta. De los expertos, solo los que reciben 32 tokens o más; los demás los calcula la CPU a la vez. Si mientras tanto se escriben otros textos en la misma tanda, sus capas de la RAM las calcula la CPU, también a la vez. `--no-op-offload` lo quita. Probado con Vulkan por software; sin medir en una GPU real
- **Modelos que no caben en la RAM:** en CPU, las capas que caben se quedan en memoria y las demás se leen del archivo en cada paso, por adelantado. Avisa de cuántas son. Funciona solo, también con `cuda:0+cpu`, si los pesos no se cambian de formato al cargar. Manda la velocidad del disco ([medidas](docs/RESULTADOS.md#un-modelo-que-no-cabe-en-la-ram)). Los modelos de expertos se dejan al sistema.
- **Expertos que no caben en la RAM:** los más usados se quedan en memoria y los demás se leen del archivo al usarlos. El sitio se vuelve a medir en cada paso. Con un modelo pequeño y poca RAM genera de 3 a 6 veces más rápido que dejándoselo al sistema.
- **Tokenizador** (`crates/inferllm-base/src/tokenizer.rs`), desde GGUF o `tokenizer.json`, con los tokens especiales y de usuario como llama.cpp:
  - **BPE a nivel de byte** (`tokenizer.ggml.model = gpt2`), con 79 de los pre-tokenizadores de llama.cpp: los de Qwen, LLaMA 3, Mistral, DeepSeek, GPT-2, GPT-4o, GLM, Falcon, SmolLM, StarCoder, MiniMax M2, EXAONE, Bloom... [Cómo se comprobó cada uno](docs/PLAN.md#fase-2-tokenizadores-y-plantillas). Donde llama.cpp y el `tokenizer.json` original no coinciden (`falcon`, `falcon3`, `falcon-h1`, `gigachat`), se sigue al original.
  - **SentencePiece** (`llama`): LLaMA 2, Mistral y Gemma, con las puntuaciones de `tokenizer.model` si está. **El de Gemma 4** (`gemma4`) es BPE sobre caracteres.
  - **Unigram** (`t5`): T5 y XLM-RoBERTa. **WordPiece** (`bert`): BERT. **BPE por palabras** (`whitespace`): Jina v2 en chino. **RWKV** (`rwkv`): RWKV 7, solo desde GGUF.
- **Plantillas de chat** (`crates/inferllm-template/src/jinja.rs`, `crates/inferllm-template/src/lib.rs`): la de `tokenizer.chat_template`, con el resultado de `apply_chat_template` de transformers. Admite herramientas, razonamiento y contenido por partes.
- **Conversación** (`chat`): cada mensaje lee solo lo nuevo; el resto sigue en la caché.
- **Varios textos a la vez** (`crates/inferllm-generate/src/batch.rs`): secuencias de distinta longitud que entran y salen entre un paso y el siguiente, cada una con su caché. Un prompt largo se lee por partes y no para a los demás. Un prompt que empieza como algo ya leído sigue desde ahí, y lo que pierde su hueco espera en la RAM (`--cache-ram`). Si falta memoria en el dispositivo, los textos se turnan, y [falla solo el que no cabe](docs/API.md#cuando-se-acaba-la-memoria-del-dispositivo). Cada uno sale igual que solo ([resultados](docs/RESULTADOS.md#varias-peticiones-a-la-vez)).
- **Servidor** (`serve`, `crates/inferllm-server/src/lib.rs`): `/v1/chat/completions` y `/v1/completions`, enteros o en streaming, `/v1/models` y `/health`. Admite `n`, varios prompts, `stop`, `seed`, `temperature`, `top_p`, `top_k`, `min_p`, penalizaciones, `logit_bias`, `logprobs`, `response_format`, gramáticas GBNF, [listas de opciones y expresiones regulares](docs/API.md#listas-de-opciones-y-expresiones-regulares), herramientas, `stream_options` y `chat_template_kwargs`. `--draft` añade un modelo pequeño que adelanta tokens, y `--spec-type ngram-simple` los adelanta sin él. `--parallel N` textos a la vez (4), de `-c` tokens cada uno (8192); el resto espera. Solo escucha en `127.0.0.1` salvo con `--host`, y rechaza las peticiones de páginas web de otros sitios. `--api-key`, o `INFERLLM_API_KEY`, pide una clave.
- **API Responses de OpenAI** (`crates/inferllm-server/src/responses.rs`): `/v1/responses`, entero o en streaming, y `/v1/responses/input_tokens`, sin guardar conversaciones ([campos](docs/API.md#conversación-forma-de-responses)). Probada con su cliente oficial de Python.
- **Embeddings, rerank y clasificación** (`crates/inferllm-model/src/model/embed.rs`, `crates/inferllm-server/src/embed.rs`): `/v1/embeddings`, `/v1/rerank` y `/classify`, y las órdenes `embed`, `rerank` y `classify`. Con los [mismos vectores que transformers](docs/RESULTADOS.md#embeddings-y-rerank) en BERT, ModernBERT, Nomic Embed, Sentence-T5 y Qwen3-Embedding, y que el código o el ONNX de sus autores en NeoBERT, Nomic Embed v2 y Jina v2 ([campos](docs/API.md#vectores-de-textos)).
- **Decisiones** (`crates/inferllm-decide`): la orden `decide` responde preguntas sobre un estado con la probabilidad de cada opción, en el JSON de Jev y [sin escribir texto](docs/CLI.md#decidir).
- **Difusión de texto** (`crates/inferllm-generate/src/diffusion.rs`): Dream, LLaDA y LLaDA-MoE en `generate`, `chat` y `serve`, que llama.cpp solo tiene en un programa de ejemplo ([límites](docs/ARQUITECTURAS.md#difusión-de-texto)).
- **Métricas** (`crates/inferllm-server/src/metrics.rs`): `/metrics`, para Prometheus y con los nombres de llama.cpp ([cuáles](docs/API.md#métricas)).
- **API de Anthropic** (`crates/inferllm-server/src/anthropic.rs`): `/v1/messages`, entero o en streaming, y `/v1/messages/count_tokens`, con herramientas, razonamiento y esquemas JSON ([campos](docs/API.md#conversación-forma-de-anthropic)). Probada con su cliente oficial de Python.
- **Página web y gestor de modelos** (`crates/inferllm-server/src/page/`, `crates/inferllm-server/src/manage.rs`): en `/`, una conversación con el modelo cargado. Con `--models-dir CARPETA`, también carga (varios a la vez con `--models-max`, y el que nombre cada petición con `--models-autoload`), cambia, borra y trae modelos GGUF de Hugging Face, desde la página o la [API](docs/API.md#modelos). El buscador compara las cuantizaciones y dice cuáles caben en cada dispositivo. También baja adaptadores LoRA, que se usan al arrancar con `--lora`. Uno en memoria a la vez. Descarga con el `curl` del sistema.
- **API de llama.cpp** (`crates/inferllm-server/src/llama.rs`): `/completion` (y `/completions`), `/infill`, `/tokenize`, `/detokenize`, `/apply-template`, `/props`, `/slots` y `/v1/chat/completions/input_tokens`, con los nombres, los valores por defecto y las respuestas de `llama-server`, y sus otros nombres para las rutas de OpenAI (`/chat/completions`, `/models`, `/v1/health`). La clave también vale en `X-Api-Key`. Sigue el código de llama.cpp, no su README, donde no coinciden. `n_predict`, `repeat_penalty`, `repeat_last_n`, `samplers` y `json_schema` valen también en las rutas de OpenAI.
- **Línea de comandos de llama.cpp** (`src/args.rs`): las órdenes `completion`, `cli` y `server` toman las opciones y los valores por defecto de `llama-completion`, `llama-cli` y `llama-server` ([diferencias](docs/CLI.md#pasar-de-llamacpp)). Una opción que no se conoce o que la orden no usa es un error.
- **Contextos largos:** RoPE lineal, YaRN y NTK dinámico. YaRN y lineal salen del archivo; `--rope-scaling none|linear|yarn|ntk --rope-scale N [--rope-orig-ctx N]` los cambia. Con `ntk`, el estiramiento se fija al empezar, para las posiciones de `-c` (por defecto, el prompt más `-n`).
- **Muestreo:** greedy (`--temp 0`, por defecto) o temperatura con los pasos de llama.cpp, en su orden o en otro: top-k, top-p, min-p, `typical_p`, `top_n_sigma`, XTC, DRY, temperatura dinámica y mirostat ([opciones](docs/API.md#opciones-comunes-de-generar)). Las probabilidades se comparan con las suyas (`scripts/gen_samplers.py`). Penalizaciones, `--logit-bias`, gramáticas GBNF y esquemas JSON, también en `generate` y `chat`.
- **Caché:** `--cache f32` (por defecto), `f16`, que ocupa la mitad, o `q8_0`, 3,8 veces menos. En CPU las dos pequeñas son además más rápidas con textos largos ([medidas](docs/RESULTADOS.md#caché-en-8-bits)); en GPU no se han medido. `q8_0` pide cabezas de un múltiplo de 64 valores: si no, es un error. Cada token se escribe en su sitio, sin copiar los anteriores. Solo las claves y los valores se redondean; ggml, sin flash attention, redondea también `q` y las probabilidades.
- **Prompts largos:** pasan por las capas en partes de 512 tokens, como en llama.cpp, o menos si hacen esperar a otros textos más de un cuarto de segundo.
- **Medir:** `inferllm-rs bench -m MODEL.gguf [-p 512] [-n 128] [--device cuda:0]` da tokens por segundo y memoria máxima, como `llama-bench`. `scripts/bench.py` los alterna con llama.cpp en cada ronda.

## La plantilla no es de fiar

Viene dentro del archivo del modelo, así que el intérprete de Jinja es propio y cerrado:

- **Sin salida al exterior:** solo ve las variables que recibe. No hay `include`, `import` ni `extends`, ni atributos de Python como `__class__`.
- **Con presupuesto:** cada paso, valor y trozo de texto gasta de un total. Un bucle sin fin o una cadena que se duplica acaban en error, no en un programa colgado o sin memoria.
- **Con profundidad máxima** en expresiones, llamadas y valores.

Lo comprueba el test `hostile_templates_fail`, con unas 60 plantillas hechas para romperlo.

## Los crates

| Crate | Qué lleva |
|---|---|
| `crates/inferllm-base` | Lo que comparten los demás: tokenizador, metadatos del modelo y el texto que sale de los tokens |
| `crates/inferllm-template` | Plantillas de chat y su intérprete de Jinja |
| `crates/inferllm-grammar` | Gramáticas: GBNF, esquemas JSON y expresiones regulares |
| `crates/inferllm-sampling` | Muestreo y límite al razonamiento |
| `crates/inferllm-model` | La red: arquitecturas, lectura de pesos, adaptadores, embeddings, cuantización, perplejidad e imatrix |
| `crates/inferllm-generate` | Escribir con un modelo: lotes, especulación, conversación, difusión y caché en disco |
| `crates/inferllm-core` | El motor entero, los seis de arriba con un solo nombre y sin código propio. Lo usan `speak-rs` y `view-rs` |
| `crates/inferllm-server` | El servidor HTTP, el gestor de modelos y la página web |
| `crates/inferllm-translate` | [Traducción sin conexión](crates/inferllm-translate/README.md): OPUS-MT, MADLAD-400, Hy-MT2 e Index-Translate, con glosario, números y documento |
| `crates/inferllm-decide` | Decisiones al estilo de Jev con cualquier modelo que escriba en orden: la probabilidad de cada respuesta, sin escribir texto |
| `crates/spm` | SentencePiece (unigram y BPE), sin dependencias. Lo usan el tokenizador y la traducción |
| `inferllm-rs`, en la raíz | La línea de comandos. Reexporta el motor entero y el servidor |

Cada uno depende solo de los que tiene debajo:

```text
inferllm-rs        →  server, translate, decide, core
server, translate, decide  →  core
core               →  generate, model, sampling, grammar, template, base
generate           →  model, sampling, grammar, template, base
model              →  template, base
sampling, grammar, template  →  base
base, translate    →  spm
```

La cuantización y la perplejidad van con la red, y no aparte, porque leen sus capas por dentro.

Otro proyecto que solo necesite el motor:

```toml
inferllm-core = { path = "../inferllm-rs/crates/inferllm-core" }
```

No está en forja porque forja no lleva productos (regla 1 de su hoja de ruta): el tokenizador y el formato de chat solo sirven para texto, y el muestreo trabaja con los logits en la CPU.

## Comparación con llama.cpp

```sh
python scripts/compare_llama.py LLAMA_DIR target/release/inferllm-rs MODEL.gguf [--llama-args "-fa off -ctk f32 -ctv f32"]
python scripts/logprob_agreement.py target/release/inferllm-rs MODEL.gguf http://localhost:PORT1 http://localhost:PORT2
python scripts/compare_tokens.py LLAMA_DIR target/release/inferllm-rs MODEL.gguf ...
python scripts/compare_templates.py target/release/inferllm-rs PLANTILLA.jinja|MODEL.gguf ...
python scripts/quant_loss.py target/release/inferllm-rs F32.gguf --device cuda:0 -- q8=Q8_0.gguf q4k=F32.gguf,--quant,q4_k
```

`compare_llama.py` genera con greedy en los dos, prompt a prompt (`scripts/prompts.py`), y compara el texto y la tokenización del prompt. Si difieren, `inferllm-rs margin` dice en qué token y con qué diferencia de logits. `logprob_agreement.py` mide la diferencia de log-probabilidades de los 10 tokens más probables en cada posición contra uno o varios `llama-server`, y entre ellos como referencia.

`compare_anyjev.py` compara `decide` con AnyJev. `compare_formats.py` compara dos archivos del mismo modelo, y `compare_transformers.py`, un directorio de Hugging Face con transformers.

Resultados: [docs/RESULTADOS.md](docs/RESULTADOS.md).

## Límites

- **Mixtral, Qwen2-MoE y Qwen3-MoE** solo se han comprobado con modelos pequeños en CPU, y Mixtral también en CUDA. Los dos de Qwen con expertos solo en algunas capas (`decoder_sparse_step`, `mlp_only_layers`) son un error.
- **Tokenizadores que faltan:** PLaMo 2 y 3, y [algunos pre-tokenizadores de BPE](docs/PLAN.md#fase-2-tokenizadores-y-plantillas). Un GGUF antiguo que no dice su pre-tokenizador (`tokenizer.ggml.pre`) es un error.
- **Sin imágenes ni sonido** (Gemma 3 y 4, Ministral 3, Qwen3.5, Qwen4): solo texto.
- **Qwen3.5-35B-A3B y Qwen3-Next-80B-A3B** están probados solo con sus 5 primeras capas, que no escriben texto con sentido: enteros no caben en la máquina de pruebas. Qwen3.5-4B, entero en CPU. Ninguno en una GPU real ([medidas](docs/RESULTADOS.md#qwen35-qwen35-y-qwen35moe)).
- **Qwen3.5 y Qwen3-Next no pueden volver atrás a cualquier posición:** su atención lineal guarda un resumen, no cada una. Vuelve a los puntos que guardó `Session::keep`, y `chat` y el servidor guardan uno al final de cada mensaje del usuario, y el servidor otro al final del sistema y las herramientas ([cuáles y cuánto ocupan](docs/API.md#caché-de-los-modelos-recurrentes)). Sus capas que adivinan varios tokens (`mtp`) no se usan, y GPTQ y AWQ no lo admiten.
- **Qwen4:** probado entero Qwen4-35B-A3B en `Q4_K_M`, en CPU y con una RTX 5060 Ti más CPU ([medidas](docs/RESULTADOS.md#qwen4-qwen4exp)). El denso, solo con un modelo pequeño, y el directorio publicado de 35B-A3B, sin abrir. Vuelve atrás como Qwen3.5, y no usa `mtp`. Leer cuesta el cuadrado del texto: la atención calcula todas las puntuaciones y esconde las no elegidas. `perplexity` lee cada trozo de una vez, y con `--device cuda:0+cpu` y trozos de 4096 se queda sin memoria en la GPU: pon menos bloques en ella (`12@cuda:0+cpu`).
- **Dory 2.0, Mamba 1 y 2, RWKV 7, Granite 4 H, Falcon-H1, Jamba, LFM2 y LFM3,** igual, y `gptq` y `awq` no los admiten. Dory no se reparte entre dispositivos y solo funciona con una caché por vuelta (`recurrent_kv_cache_mode = per_loop`).
- **De las 30 arquitecturas añadidas en enero de 2027** solo doce se han probado con [un modelo publicado](docs/RESULTADOS.md#modelos-publicados-de-las-arquitecturas-nuevas). Los de las demás no se abren si su pre-tokenizador no es de los de arriba ([qué falta en cada una](docs/ARQUITECTURAS.md#lista)). GPTQ y AWQ no se calibran en las que tienen expertos, atención latente o estado recurrente, LayerNorm, FFN sin compuerta, `qkv` en una matriz o normas solo después de cada bloque.
- **Mistral Small 4, Hunyuan-A13B, Hy3, MiniMax M2, Mellum 2, K-EXAONE, Flint y Granite Swash** solo se han comprobado con modelos pequeños de pesos al azar, y su tokenizador con el publicado. Los directorios publicados de Mistral Small 4 y MiniMax M2, en FP8, son un error: usa un GGUF. Las capas `mtp` no se usan, y el servidor no separa lo que piensa Hy3 ni lee sus llamadas a herramientas ([detalles](docs/ARQUITECTURAS.md#expertos-añadidos-el-2-1-2027)).
- **Gemma 2 y 3 27B** tienen otra escala de atención, puesta según llama.cpp, pero no se han probado.
- **Gemma 4:** probado entero solo E2B, y en CPU; de 26B y 31B, [las primeras capas](docs/RESULTADOS.md#gemma-4). E4B, no. GPTQ y AWQ no lo admiten.
- **LFM2:** probados enteros, en CPU, los de 350M, 1.2B y 8B-A1B; de 230M, 2.6B y 24B-A2B, solo que su `config.json` no pide nada nuevo. Los que leen en los dos sentidos (ColBERT, Embedding y Encoder de LFM2.5) y los de decisión (`d1`) son un error, y LFM2.5-VL-3B desde su directorio también, por su pre-tokenizador. [Medidas](docs/RESULTADOS.md#lfm2-lfm2-y-lfm2moe).
- **LFM3:** probado entero, en CPU, el de 1.7B. Los de imagen, solo con un modelo pequeño y sin imágenes; los de audio y Omni, sin probar ([medidas](docs/RESULTADOS.md#lfm3-lfm3)).
- **Gramáticas GBNF con recursión por la izquierda** (`root ::= root "a" | "b"`): son un error, como en llama.cpp. Escríbelas con una repetición: `root ::= "b" "a"*`.
- **Tokens de control en las gramáticas GBNF**: los caracteres (`.`, `[^a]`) no los admiten, y en llama.cpp sí. Para pedir uno, escríbelo como token: [`<|im_start|>`](docs/API.md#tokens-en-las-gramáticas).
- **Gramáticas muy ambiguas:** las lecturas que siguen igual se guardan juntas. Si aun así son demasiadas, es un error.
- **Anidamiento en las gramáticas:** 128 reglas abiertas a la vez. A esa profundidad solo se permite cerrar.
- **NTK** solo está comprobado contra las frecuencias de transformers: llama.cpp no lo tiene.
- **Jinja:** `include`, `import` y la herencia son un error, porque un modelo trae una sola plantilla; tampoco están `with`, `raw` ni `do`. `| safe` no escapa el texto que se le suma, como sí hace Jinja2.
- Lo que no se reconoce es un error al cargar, no un texto malo. De Hugging Face: otros tipos de modelo o de RoPE, ventanas de atención, otro pre-tokenizador, bitsandbytes de 8 bits o tensores de más. De GGUF: otra arquitectura, otro pre-tokenizador o un tensor que el modelo no usa. Una clave de GGUF que no se conozca se ignora sin avisar.
- De los modelos que cuantizan también las activaciones o la caché (NVFP4, MXFP8) solo se usan los pesos: lo demás sigue en `f32`.
- **Acentos escritos como carácter aparte (NFC):** se unen a su letra si el modelo lo pide (`tokenizer.json`, o `tokenizer.ggml.normalizer.nfc` en GGUF), como en transformers. Un GGUF que no lo dice sigue al original de su pre-tokenizador: Qwen y los GGUF de Mamba, sí. llama.cpp no lo hace con BPE, así que ahí da otros tokens. `exaone` y `minerva-7b` piden NFKC, que también pasa letras anchas y ligaduras a normales. Otras normalizaciones, como quitar mayúsculas en un BPE, son un error.
- Si `model.safetensors.index.json` nombra un tensor que el archivo no tiene (pasa en shuyuej/Llama-3.2-1B-Instruct-GPTQ), abre el archivo directamente: `-m DIR/model.safetensors`.
- Calibrar guarda en la memoria del dispositivo los estados de todo el texto, y con AWQ también las entradas de cada matriz de la capa.
- `gptq` y `awq` dejan sin cuantizar la tabla de embeddings y la matriz de salida, y solo parten de un directorio de Hugging Face.
- **Varios textos a la vez en CUDA** generan entre 1,00 y 1,34 veces lo que llama.cpp en los cuatro modelos medidos, de 0,5B a 8B, y con pesos cuantizados en la CPU un texto puede salir distinto que solo ([medidas](docs/RESULTADOS.md#varias-peticiones-a-la-vez)).
- **Embeddings:** no se abren los GGUF publicados de los rerankers v1 de Jina: no traen todas sus matrices (usa su directorio). EmbeddingGemma, solo probado desde GGUF. Los GGUF de Nomic Embed v2 (los publicados) no traen el sesgo de sus expertos y dan [otros vectores](docs/ARQUITECTURAS.md#nomic-v2) que su directorio. Los modelos publicados solo se han probado en CPU.
- **De la API de llama.cpp faltan** guardar slots y cambiar `/props`: responden 501 o 405. Son un error si se activan: `adaptive_target` y los disparadores de `grammar_lazy` que son expresiones regulares. Un texto que corta las repeticiones de DRY y empieza por un carácter de varios tokens corta también ahí; en llama.cpp no. Se ignoran `cache_prompt`, `id_slot`, `n_keep`, `n_cache_reuse`, `return_progress` y `sse_ping_interval`; `id_slot` es siempre -1 en las respuestas, y `/slots` no da los parámetros de cada texto. La misma semilla no da el mismo texto que en llama.cpp: el generador es otro.
- **De la línea de comandos de llama.cpp faltan** el modo interactivo de `completion` y las opciones de lo que falta en la API. Son un error, también en sus variables `LLAMA_ARG_*`.
- **Decisiones (`decide`):** hechas con modelos normales, con el método sin entrenar de [AnyJev](https://github.com/nokia-applied-research/AnyJev). Dan [sus mismas probabilidades](docs/RESULTADOS.md#decisiones), comprobado solo con Qwen3-0.6B en CPU. Ese modelo decide mal: la calidad es la del modelo, y las probabilidades no están calibradas. Falta su corrección con las respuestas a otros estados. Los modelos hechos solo para decidir (Lev, OpenJev, LFM2-D1...) no se abren, y el servidor no tiene `/v1/systemone`.
- **El gestor de modelos y `-hf`** no comprueban el hash de lo que descargan. Los repositorios que piden permiso necesitan `HF_TOKEN`. La página no guarda las conversaciones.
- **El servidor** rechaza con un error lo que cambiaría la respuesta y no hace: imágenes y sonido. Los campos que no conoce los ignora sin avisar. No cifra (sin HTTPS) y solo compara una clave.
- Un cliente que cierra su mitad de escritura de la conexión cuenta como uno que se va, y su texto se cancela.
- La caché se reutiliza desde el principio del prompt; un trozo común en medio se vuelve a leer. [`n_cache_reuse`](docs/API.md#trozos-del-medio-del-prompt) lo evita, y puede cambiar la respuesta. Con `serve --cache-disk` sigue ahí tras reiniciar.
- Con los modelos recurrentes (los de arriba) solo se sigue desde un punto guardado o desde el final de lo leído. Además, los textos simultáneos de Qwen3.5, Qwen3-Next y Qwen4 se calculan uno a uno en cada capa de atención, sin la ventaja del lote. Probado con un modelo pequeño de pesos al azar, no con uno real.
