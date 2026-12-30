# Plan: todas las arquitecturas y las características de los demás motores

Nada de esto está hecho salvo lo que se dice. Lo que hay hoy está en el [README](../README.md); la lista de arquitecturas y cómo se añade una, en [ARQUITECTURAS.md](ARQUITECTURAS.md).

**Meta.** Todas las arquitecturas de texto de llama.cpp y las de vLLM que a este le falten, y las características de llama.cpp, vLLM y Strata que figuran abajo. Se miró el 30-12-2026: llama.cpp `4697453`, vLLM `d3785b2`, Strata `03bfd7f` (0.2.47). Las tres listas crecen cada semana: la meta es que añadir una arquitectura cueste un archivo, no perseguir un número.

## Reglas del plan

1. **Primero las piezas, luego las arquitecturas.** Una por una son unas 180; por piezas son 8 oleadas.
2. **Cada arquitectura tiene un nivel, y se publica:** `real` (un modelo publicado, comparado con llama.cpp o transformers), `pequeño` (pesos al azar, comparado con la referencia) o nada. Sin comparación no hay soporte.
3. **Un error, no un texto malo.** Un tensor, una clave o un pre-tokenizador que no se conozca hace fallar la carga.
4. **Los núcleos van en forja**, con su comparación. Aquí solo se usan.
5. **Las dependencias nuevas se preguntan** antes de añadirlas.

## Orden

| Fase | Qué | Depende de | Hecha cuando |
|---|---|---|---|
| 0 | Arreglar `qwen2moe` y `qwen3moe` en GGUF | — | Los dos tienen modelo pequeño y dan los logits de la referencia |
| 0b | Separar el motor y absorber `translate-rs` | — | Los tests de aquí y los de `speak-rs`, `view-rs` y `translate-rs` pasan sin cambiar una tolerancia |
| 1 | Un archivo por arquitectura | 0, 0b | Las de hoy pasan sus tests sin cambiar una tolerancia, y no son más lentas |
| 1b | Arquitectura externa con `--arch ARCHIVO.json` | 1 | `llama`, `gemma2` y `qwen35` escritas en JSON dan los mismos logits, bit a bit, que las de serie |
| 2 | Tokenizadores y plantillas | — | Cada `pre` conocido da los tokens de la referencia |
| 3 | Oleadas 1, 2 y 3: denso, LayerNorm y MoE | 1, 2 | Cada una, en `pequeño` como mínimo |
| 4 | Servidor: lo que falta | — | Cada ruta tiene test contra la respuesta de la referencia |
| 5 | LoRA | 1 | Mismos logits que PEFT y llama.cpp |
| 6 | Oleada 4: encoders; embeddings y rerank | 1, 2 | Mismos vectores que transformers |
| 7 | Oleadas 5, 6 y 7: MLA, recurrentes, por capa y en bucle | 3 | Como la 3 |
| 8 | Decodificación especulativa completa | 3, 4 | Con temperatura 0, el mismo texto que sin ella |
| 9 | Imagen, audio y vídeo | 1, 4 | Mismos embeddings que la referencia, y el mismo texto greedy |
| 10 | Memoria y varios dispositivos | 3 | Mismo texto que en uno solo, y medido |
| 11 | Oleada 8: atención dispersa, hiperconexiones, engram | 7 | Como la 3 |

Las fases 2 y 4 no dependen de la 1. La 3 y la 4 son las que más modelos y más clientes abren.

## Fase 0: el fallo de MoE

`kind()` en `src/model.rs` no conoce `qwen2moe` ni `qwen3moe`: un GGUF con esos nombres se rechaza, y solo funcionan desde el directorio de Hugging Face, sin test propio. Además, sin `expert_weights_norm` se normaliza; llama.cpp no lo hace en `qwen2moe`. Hay que fijar el valor de cada arquitectura según la referencia, no uno para todas.

## Fase 0b: separar el motor y absorber translate-rs

| Crate | Qué lleva | Quién lo usa |
|---|---|---|
| `crates/inferllm-core` | Modelo, pesos, tokenizador, plantillas, muestreo, gramáticas, lotes, especulación y cuantización: 12.600 líneas | Todos |
| `crates/spm` | SentencePiece, Unigram y BPE, sin dependencias. Viene de `translate-rs` | `inferllm-translate`; en la fase 2, también `inferllm-core` |
| `crates/inferllm-translate` | Lo demás de `translate-rs`: Marian, T5, búsqueda por haces, documento, glosario y números: 3.200 líneas | `inferllm-rs` |
| `inferllm-rs` (la raíz) | `server`, `http`, `main`, `args`, `bench`: 4.500 líneas | Nadie: es el programa |

Se probó el 30-12-2026 en una copia: compila todo, también `speak-rs` y `view-rs`, y pasan los 113 tests del workspace en CPU. No se probó en GPU, ni con modelos reales, ni la velocidad. Solo hizo falta esto:

- `model::kind` pasa a ser pública: es lo único interno del motor que usa el servidor.
- `assets/dory.ptx` se muda con el motor, y cambian la ruta de `jinja.json` en `src/template/tests.rs` y la de `tests/data` en `tests/tiny.rs` de translate. Al mover el PTX hay que cambiar también `scripts/build_ptx.py`.
- `httparse` se queda en la raíz; `jiff` y `unicode-properties` se van con el motor. No entra ningún crate externo nuevo salvo `regex-lite` y `rayon`, que forja ya usa.
- `speak-rs` y `view-rs` cambian una línea de `Cargo.toml` y nada de código: `inferllm-rs = { package = "inferllm-core", path = "../inferllm-rs/crates/inferllm-core" }`.

**Orden:**

1. Commit de lo que está a medias: mover archivos con cambios sin guardar es pedir perderlos.
2. Mover el motor, y cambiar esa línea en `speak-rs` y `view-rs` a la vez.
3. Traer `translate-rs` con su historia (`git subtree`) y sus scripts, docs y datos de prueba.
4. `inferllm-rs translate`, con las opciones de hoy. `TRANSLATE_RS_MODELS` y la carpeta de modelos no cambian.
5. Archivar el repo `translate-rs`, solo cuando lo anterior esté comprobado.

**Lo que se gana con translate-rs dentro:** los lotes de Index-Translate y Hy-MT2 (`batch` ya existe aquí), una ruta de traducción en el servidor y el Unigram que pide la fase 2. Son trabajo aparte, después de mover. Marian y T5 siguen con su propio transformer hasta que la oleada 4 traiga la atención cruzada.

## Fase 1: un archivo por arquitectura

El diseño está en [ARQUITECTURAS.md](ARQUITECTURAS.md#diseño). Pasos, cada uno con los tests en verde:

1. Descriptor y registro, con `qwen2moe` y `qwen3moe` como primeros usuarios.
2. Pasar las de hoy, de una en una, y borrar sus `if arch ==`.
3. Generador único de modelos pequeños y un test que recorre el registro: una arquitectura sin modelo pequeño lo hace fallar.
4. Error si el archivo trae tensores que nadie leyó, también en GGUF.

**Lo que no se puede romper:**

- `speak-rs`, `view-rs` e `inferllm-translate` dependen del motor: usan `Config::from_hugging_face`, `Model::with_config`, `gguf_names`, `advance`, `advance_at`, `output`, `Session`, `Sampler`, `Source`, `Template` y `Tokenizer`, y los tests de `inferllm-translate` leen `tests/data`. Se compilan los tres antes de dar la fase por hecha.
- El camino rápido, `attention_of` y `Weight::swiglu` en una pasada. Se mide con `--release` antes y después.
- Dory sigue con su grafo propio en `src/dory.rs`. El registro solo lo nombra.

## Fase 1b: arquitectura externa

`--arch ARCHIVO.json` define una arquitectura sin recompilar, combinando las piezas que haya. El formato y sus límites están en [ARQUITECTURAS.md](ARQUITECTURAS.md#arquitectura-externa-sin-tocar-el-código).

1. Leer el archivo y construir el mismo `Plan` que los descriptores de Rust, con `base`, claves y reglas por capa.
2. Comprobar las formas de los tensores contra el plan antes de reservar memoria.
3. La opción en todas las órdenes que cargan un modelo, y su sitio en `docs/CLI.md`.
4. Tests: las tres de serie escritas en JSON, y archivos hechos para romperlo, como los de las plantillas.
5. El script que la compara con la referencia.

El `pre` del tokenizador tiene que ser uno conocido: es cosa de la fase 2. Las piezas de las fases 7 y 11 se podrán usar desde el archivo según se escriban.

## Fase 2: tokenizadores y plantillas

Bloquea más modelos que el grafo: con un `tokenizer.ggml.pre` desconocido no se puede abrir el archivo.

- **Pre-tokenizadores de BPE:** llama.cpp conoce 104 nombres, repartidos en 66 casos; aquí hay 5 divisiones. Se hace una tabla de nombre a expresión, no una función por modelo.
- **Tipos de vocabulario que faltan:** WordPiece (BERT), Unigram (T5), RWKV y PLaMo 2 y 3.
- **NFC** donde `tokenizer.json` lo pide.
- **Plantillas:** `include`, `call`, herencia y bucles recursivos de Jinja, dentro de los límites de `src/jinja.rs`.
- **Llamadas a herramientas y razonamiento por familia:** llama.cpp tiene lectores propios para unas 20 familias (gpt-oss, DeepSeek, Kimi, Gemma 4, MiniMax, Ministral 3...). Cada uno va en el archivo de su arquitectura si solo lo usa ella.

## Fase 4: servidor

| Falta | Lo tienen | Notas |
|---|---|---|
| Draft en `serve` (hoy solo en `generate`) | llama.cpp, vLLM | Con el lote continuo; la fase 8 añade los demás métodos |
| `/v1/responses` | los tres | Sobre la misma conversación que `/v1/chat/completions` |
| `/v1/messages` y `count_tokens` | los tres | API de Anthropic |
| `/metrics` | los tres | Formato de Prometheus, nombres de llama.cpp |
| Guardar y recuperar huecos en disco | llama.cpp, Strata | El archivo es entrada no fiable: versión, huella del modelo y tamaños comprobados |
| Reutilizar un trozo del medio del prompt | llama.cpp (`n_cache_reuse`) | No sirve con estados recurrentes |
| Muestreo: DRY, XTC, `typical_p`, `top_n_sigma`, mirostat, temperatura dinámica, orden de `samplers`, `min_keep` | llama.cpp | Hoy son un error |
| `t_max_predict_ms`, `n_indent`, `post_sampling_probs`, `grammar_lazy`, `echo`, `suffix` | llama.cpp | Hoy son un error |
| Expresiones regulares y listas de opciones como formato de salida | vLLM | Se traducen a la gramática que ya hay |
| Varios modelos cargados, con descarga del menos usado | llama.cpp | Hoy hay uno |
| `-hf`, variables `LLAMA_ARG_*`, plantillas por nombre, `--reverse-prompt` | llama.cpp | |
| Beam search, embeddings como prompt | vLLM | Al final: poco uso |
| Embeddings, rerank y clasificación | llama.cpp, vLLM | Fase 6 |
| `/v1/audio/*`, `/v1/realtime`, `/tts`, `/v1/images/generations` | según el motor | Fase 9 |

## Fase 5: LoRA

1. Hecho en forja: leer adaptadores en GGUF y de PEFT, fundirlos o dejarlos aparte del peso.
2. Hecho aquí: `--lora`, `--lora-scaled` y `/lora-adapters`, con los nombres de llama.cpp.
3. Hecho: una fuerza distinta para cada adaptador en cada petición. Falta hacerlo en una sola pasada, cargar adaptadores en marcha y elegirlos con `model`, como vLLM.
4. aLoRA, y los adaptadores internos de `graniteswitch`.

Sobre GPTQ y AWQ, fundir es un error; sin fundir, sí se puede.

## Fase 8: decodificación especulativa

Por orden: MTP (pesos que el modelo ya trae y hoy se descartan), n-gramas (sin otro modelo), EAGLE-3, DFlash, DSpark y LiLiCorr. Los tres últimos necesitan su propia arquitectura de draft. Con estados recurrentes hace falta poder volver atrás: guardar una copia del estado antes de cada propuesta.

## Fase 9: imagen, audio y vídeo

`advance_at` ya acepta embeddings con posiciones de tres ejes, y `view-rs` lo usa. Parte del trabajo existe en otros repos:

| | Ya hay | Falta |
|---|---|---|
| Imagen de entrada | Los OCR de `view-rs` | Las torres de los modelos de chat: SigLIP, Pixtral, Qwen-VL, InternVL, Gemma 3 y 4... |
| Audio de entrada | — | Los codificadores de los modelos de chat con audio, y enchufarlos. `transcribe-rs` tiene 25 familias, pero sigue independiente |
| Vídeo | — | Elegir fotogramas. llama.cpp llama a `ffmpeg` |
| Voz de salida | Kokoro y Qwen3-TTS en `speak-rs` | La ruta del servidor y las demás familias |
| Imagen de salida | SD-Turbo y DiT en `imagine-rs`, de perfil fijo | Un modelo actual |

**Las dependencias.** Con el motor separado (fase 0b), `speak-rs` y `view-rs` dependen de `inferllm-core` y no de `inferllm-rs`, así que el servidor de aquí puede enlazarlos sin círculo, cada uno tras una feature de Cargo. Sin features sigue siendo solo de texto. `transcribe-rs` se queda independiente: ni se absorbe ni se enlaza.

Las imágenes y el audio son entrada no fiable: límite de bytes, de píxeles y de duración antes de decodificar, y nada de descargar la URL de una petición sin que se active a propósito.

## Fase 10: memoria y varios dispositivos

| Qué | Lo tienen | Notas |
|---|---|---|
| Expertos en la GPU sin leer los índices en la CPU | llama.cpp, vLLM | En forja. Primero medir: hoy se calculan de uno en uno |
| Expertos en RAM y el resto en la GPU | llama.cpp, Strata | Sin esto, un MoE grande no cabe en una máquina normal |
| Expertos en SSD | Strata | Después del anterior |
| Caché KV en 8 y 4 bits | llama.cpp, vLLM | |
| Descargar la caché KV a RAM y disco | Strata, vLLM | Comparte formato con los huecos guardados |
| Repartir cada matriz entre GPU | llama.cpp, vLLM | `forja::collective` ya tiene las sumas y los repartos |
| Paralelismo de datos y de expertos, varias máquinas | vLLM | `forja-remote` es la base. Lo último |

## Qué falta en forja

| Pieza | Fase | Estado en forja |
|---|---|---|
| `route` con sigmoide, sesgo y las variantes raras | 3 | Pendiente, apuntado |
| Leer, fundir y aplicar LoRA | 5 | Hecho |
| Redimensionar como Pillow; mel y fbank | 9 | Pendiente, apuntado; hay código en `view-rs` y `transcribe-rs` |
| Atención MLA con su caché | 7 | No está |
| Mamba 2 | 7 | No está; Mamba 1 sí |
| RWKV 7 | 7 | No está; RWKV 6 sí |
| Atención dispersa (DSA) y su índice | 11 | No está |
| Caché KV cuantizada | 10 | Sin comprobar |

LayerNorm, ALiBi, atención cruzada, `gelu` exacta, ReLU, convoluciones y la regla delta ya están.

## Lo que no se podrá comprobar aquí

- **Modelos reales grandes.** Esta máquina tiene 8 GB de VRAM y 31 GB de RAM: DeepSeek, Kimi, GLM-5, MiniMax, Hy4 y casi todos los de la oleada 8 se quedan en `pequeño`. Un modelo pequeño encuentra errores del grafo, no los de precisión con contextos largos ni los de un archivo real mal convertido.
- **Varias GPU y Metal:** no hay hardware.
- **Las arquitecturas que no están en transformers** se comparan solo con llama.cpp, y entonces se heredan sus errores.

## Fuera del plan

- Aplicación de escritorio, servidor MCP y rutas de SageMaker. No son inferencia.
- El planificador de paquetes de Strata: es para su catálogo.
- HTTPS: un proxy lo hace mejor.
- GPT-J en GGUF: llama.cpp tiene el nombre pero no el grafo. vLLM sí lo admite, desde Hugging Face.

## Por decidir

| Decisión | Por defecto |
|---|---|
| Dónde vive el servidor con imagen y audio | Aquí, con features, tras la fase 0b |
| Mover a forja el código de imagen de `view-rs` | Sí, a `forja-vision`. El de `transcribe-rs` no se toca |
| Formato del archivo externo | JSON, que ya se lee; TOML añade una dependencia |
| Qué oleada va antes | 3 (MoE) nada más acabar la 1; la 2 son sobre todo modelos viejos |
| Máquina con más memoria para el nivel `real` | Sin ella, se publica `pequeño` y se dice |
