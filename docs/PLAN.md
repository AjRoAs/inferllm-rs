# Plan: todas las arquitecturas y las características de los demás motores

Nada de esto está hecho salvo lo que se dice. Lo que hay hoy está en el [README](../README.md); la lista de arquitecturas y cómo se añade una, en [ARQUITECTURAS.md](ARQUITECTURAS.md).

**Meta.** Todas las arquitecturas de texto de llama.cpp y las de vLLM que a este le falten, y las características de llama.cpp, vLLM y Strata que figuran abajo. Se miró el 30-12-2026: llama.cpp `4697453`, vLLM `d3785b2`, Strata `03bfd7f` (0.2.47). Las tres listas crecen cada semana: la meta es que añadir una arquitectura cueste un archivo, no perseguir un número.

También se leyó, sin ejecutarlo, [inferrax](https://github.com/erfanzar/inferrax) `cf96bb0` (Rust y Metal, solo para Apple Silicon). No es una meta ni una referencia de corrección: de ahí salen ideas de caché y de planificación, y fallos que no hay que repetir. Sus cifras son suyas, sin comprobar.

Igual se leyeron, sin ejecutarlos, los que dicen ser más rápidos: [RustingStrata](https://github.com/RustingStudio/RustingStrata) `7badb0a`, [bloomery](https://github.com/midagedev/bloomery) `a1a3355`, paddock `b724736` y TokenSpeed `0072a64` (de este, solo el README). También partes de ExLlamaV3 `a7c9ade`, SGLang `6d1222c`, y versiones más nuevas de llama.cpp (`627e27c`) y vLLM (`26546a7`). Lo aprendido está en las fases 4, 4b, 8 y 10. RustingStrata tiene licencia propia: ideas sí, código no.

## Reglas del plan

1. **Primero las piezas, luego las arquitecturas.** Una por una son unas 180; por piezas son 8 oleadas.
2. **Cada arquitectura tiene un nivel, y se publica:** `real` (un modelo publicado, comparado con llama.cpp o transformers), `pequeño` (pesos al azar, comparado con la referencia) o nada. Sin comparación no hay soporte.
3. **Un error, no un texto malo.** Un tensor, una clave o un pre-tokenizador que no se conozca hace fallar la carga.
4. **Los núcleos van en forja**, con su comparación. Aquí solo se usan.
5. **Las dependencias nuevas se preguntan** antes de añadirlas.

## Orden

| Fase | Qué | Depende de | Hecha cuando |
|---|---|---|---|
| 0 | Hecha: `qwen2moe` y `qwen3moe` en GGUF ([resultado](RESULTADOS.md#qwen2-moe-y-qwen3-moe)) | — | Los dos tienen modelo pequeño y dan los logits de la referencia |
| 0b | Hecha: separar el motor y absorber `translate-rs` | — | Los tests de aquí y los de `speak-rs`, `view-rs` y `translate-rs` pasan sin cambiar una tolerancia |
| 1 | Hecha: un archivo por arquitectura ([resultado](RESULTADOS.md#un-archivo-por-arquitectura)) | 0, 0b | Las de hoy pasan sus tests sin cambiar una tolerancia, y no son más lentas |
| 1b | Hecha: arquitectura externa con `--arch ARCHIVO.json` | 1 | `llama`, `gemma2` y `qwen35` escritas en JSON dan los mismos logits, bit a bit, que las de serie |
| 2 | Tokenizadores y plantillas | — | Cada `pre` conocido da los tokens de la referencia |
| 3 | Empezada, 17 densas y 7 de expertos nuevas ([cuáles](ARQUITECTURAS.md#lista)). Oleadas 1, 2 y 3: denso, LayerNorm y MoE | 1, 2 | Cada una, en `pequeño` como mínimo |
| 4 | Servidor: lo que falta | — | Cada ruta tiene test contra la respuesta de la referencia |
| 4b | Velocidad: lanzar el paso de una vez y repartir los prompts | — | Mismos logits, y medido contra lo de hoy en Windows |
| 5 | LoRA | 1 | Mismos logits que PEFT y llama.cpp |
| 6 | Hecha en parte: embeddings, rerank y clasificación en varias clases, con `bert`, `neo-bert`, `nomic-bert`, `nomic-bert-moe`, `modern-bert`, `eurobert`, `jina-bert-v2`, `jina-bert-v3`, `t5encoder`, `t5` y `gemma-embedding`, y difusión de texto con `dream`, `llada`, `llada-moe` y `rnd1`. Falta `llama-embed` | 1, 2 | Mismos vectores que transformers |
| 7 | Empezada: `gemma4`, `qwen35moe`, `qwen3next`, `deepseek2` con MLA, `mamba2`, `rwkv7`, `granitehybrid`, `falcon-h1`, `jamba`, `lfm2`, `lfm2moe` y `lfm3`. Oleadas 5, 6 y 7: MLA, recurrentes, por capa y en bucle | 3 | Como la 3 |
| 8 | Decodificación especulativa completa | 3, 4 | Con temperatura 0, el mismo texto que sin ella, también con prompts de más de 512 tokens |
| 9 | Imagen, audio y vídeo | 1, 4 | Mismos embeddings que la referencia, y el mismo texto greedy |
| 10 | Memoria y varios dispositivos | 3 | Mismo texto que en uno solo, y medido |
| 11 | Empezada: `qwen4exp`. Oleada 8: atención dispersa, hiperconexiones, engram | 7 | Como la 3 |

Las fases 2 y 4 no dependen de la 1. La 3 y la 4 son las que más modelos y más clientes abren.

## Fase 0b: separar el motor y absorber translate-rs

| Crate | Qué lleva | Quién lo usa |
|---|---|---|
| `crates/inferllm-core` | Modelo, pesos, tokenizador, plantillas, muestreo, gramáticas, lotes, especulación y cuantización: 12.600 líneas | Todos |
| `crates/spm` | SentencePiece, Unigram y BPE, sin dependencias. Viene de `translate-rs` | `inferllm-translate`; en la fase 2, también `inferllm-core` |
| `crates/inferllm-translate` | Lo demás de `translate-rs`: Marian, T5, búsqueda por haces, documento, glosario y números: 3.200 líneas | `inferllm-rs` |
| `inferllm-rs` (la raíz) | `server`, `http`, `main`, `args`, `bench`: 4.500 líneas | Nadie: es el programa |

**Hecho (30-12-2026):** `inferllm-core`, que `speak-rs` y `view-rs` usan sin el servidor, y `translate-rs` entero, con su historia: es la orden `inferllm-rs translate`. `TRANSLATE_RS_MODELS` y la carpeta de modelos no cambian.

**Después (2-1-2027):** el motor se partió en `inferllm-base`, `-template`, `-grammar`, `-sampling`, `-model` y `-generate`, y el servidor salió de la raíz a `inferllm-server` ([qué lleva cada uno](../README.md#los-crates)). `inferllm-core` los reexporta con los nombres de siempre, así que `speak-rs` y `view-rs` no cambian.

El repo `translate-rs` se borró el 2-1-2027, después de traer aquí `translate serve` y `translate list`. Sus tareas pendientes están en [TAREAS.md](../crates/inferllm-translate/docs/TAREAS.md).

**Lo que se gana con translate-rs dentro:** los lotes de Index-Translate y Hy-MT2 (`batch` ya existe aquí), una ruta de traducción en el servidor y el Unigram que pide la fase 2. Son trabajo aparte, después de mover. Marian y T5 siguen con su propio transformer hasta que la oleada 4 traiga la atención cruzada.

## Fase 1: un archivo por arquitectura

**Hecha (31-12-2026).** El diseño está en [ARQUITECTURAS.md](ARQUITECTURAS.md#diseño), y lo medido, en [RESULTADOS.md](RESULTADOS.md#un-archivo-por-arquitectura). Fueron estos pasos:

1. Descriptor y registro.
2. Pasar las de hoy, de una en una, y borrar sus `if arch ==`.
3. Generador único de modelos pequeños y un test que recorre el registro: una arquitectura sin modelo pequeño lo hace fallar.
4. Error si el archivo trae tensores que nadie leyó, también en GGUF.

**Lo que no se puede romper** al seguir:

- `speak-rs`, `view-rs` e `inferllm-translate` dependen del motor: usan `Config::from_hugging_face`, `Model::with_config`, `gguf_names`, `advance`, `advance_at`, `output`, `Session`, `Sampler`, `Source`, `Template` y `Tokenizer`, y los tests de `inferllm-translate` leen `tests/data`. Hay que compilar los tres.
- El camino rápido, `attention_of` y `Weight::swiglu` en una pasada. Se mide con `--release` antes y después.
- Dory sigue con su grafo propio en `crates/inferllm-model/src/dory.rs`. El registro solo lo nombra.

## Fase 1b: arquitectura externa

**Hecha (1-1-2027).** `--arch ARCHIVO.json` define una arquitectura sin recompilar, combinando las piezas que haya. El formato y sus límites están en [ARQUITECTURAS.md](ARQUITECTURAS.md#arquitectura-externa-sin-tocar-el-código).

1. Leer el archivo y construir el mismo `Arch` y el mismo `Config` que los descriptores de Rust, con `base`, claves y reglas por capa.
2. Comprobar las formas de los tensores contra el `Config` antes de leerlos.
3. La opción en todas las órdenes que cargan un modelo, y su sitio en `docs/CLI.md`.
4. Tests: las tres de serie escritas en JSON, y archivos hechos para romperlo, como los de las plantillas (`tests/external.rs`).
5. El script que la compara con la referencia: `scripts/compare_transformers.py --arch`.

El `pre` del tokenizador tiene que ser uno conocido: es cosa de la fase 2. Las piezas de las fases 7 y 11 se podrán usar desde el archivo según se escriban.

## Fase 2: tokenizadores y plantillas

Bloquea más modelos que el grafo: con un `tokenizer.ggml.pre` desconocido no se puede abrir el archivo.

- **Pre-tokenizadores de BPE:** llama.cpp conoce 104 nombres, repartidos en 66 casos. Aquí hay 79, en la tabla `steps` de `crates/inferllm-base/src/tokenizer.rs`.
  - **Comprobados con su `tokenizer.json`:** todos menos los del punto siguiente.
  - **Solo con la expresión regular de llama.cpp:** `default`, `command-r`, `dbrx`, `chatglm-bpe`, `llama4`, `jina-v5-nano`, `jina-es`, `jina-de` y `tiny_aya` (el mismo que `cohere2moe`, que sí está comprobado). Su `tokenizer.json` pide permiso o no existe.
  - **Faltan, porque necesitan una división propia y ninguna arquitectura admitida los usa:** `afmoe`, `chameleon`, `exaone-moe`, `flint`, `jais-2`, `k2-horizon`, `kimi-k2`, `laguna`, `nemotron-3.5-embed`, `soprano`, `spark2_5`, `superbpe`, `tekken-num3`, `youtu` y `zonos3`. Y los de BPE sobre UTF-8 (`mmbert`, `sarvam-moe`, `domyn-small`, `granite-embed-multi-311m`), que en GGUF son otro tipo de vocabulario. Cada uno, con su arquitectura.
  - **`jina-v1-en`** pide pasar a minúsculas y cortar por palabras. llama.cpp no lo hace.
- **Tipos de vocabulario:** hechos el BPE sobre caracteres de Gemma 4, WordPiece (BERT), Unigram (T5), BPE por palabras (`whitespace`, de Jina v2 en chino) y RWKV. Faltan PLaMo 2 y 3. Con BERT se sigue a `tokenizers`, no a llama.cpp, que quita también las vocales del hindi o del coreano. Con Unigram, a SentencePiece y llama.cpp: `tokenizers` da otros tokens con U+0085 y con algunas letras hechas de varios caracteres. Los caracteres de las últimas versiones de Unicode pueden cortarse distinto que en `tokenizers`, que tiene tablas viejas.
- **Plantillas:** hecho, con `call` y los bucles recursivos. `include`, `import` y la herencia nombran otro archivo, y un modelo trae una sola plantilla: son un error.
- **Llamadas a herramientas y razonamiento por familia** (`crates/inferllm-server/src/formats.rs`): hechas Qwen3-Coder, Qwen3.5 y LFM3, GLM 4.6 y 4.7, DeepSeek R1, V3.1 y V3.2, Kimi K2, MiniMax M2, Mistral Small 3.2, Ministral 3, Gemma 4, LLaMA 3, gpt-oss, Cohere (North Mini Code y Command R7B) y LFM2, contra sus plantillas oficiales. llama.cpp lee algunas más.

## Fase 4: servidor

| Falta | Lo tienen | Notas |
|---|---|---|
| Beam search, embeddings como prompt | vLLM | Al final: poco uso |
| Embeddings y rerank | llama.cpp, vLLM | Hecho |
| Clasificación en varias clases | vLLM | Hecho |
| `/v1/audio/*`, `/v1/realtime`, `/tts`, `/v1/images/generations` | según el motor | Fase 9 |

## Fase 4b: velocidad

**De dónde sale la ventaja de los que dicen ser más rápidos** (cifras suyas, sin repetir):

| Motor | Qué afirma | Nos sirve |
|---|---|---|
| RustingStrata | Con una RTX 3060 de 12 GB, de 1,2 a 1,7 veces llama.cpp en los MoE de Qwen que no caben (12 a 40 GB). En GigaChat 4 pierde: 32 contra 37 tokens/s | Fase 10. En el único denso de su tabla, que cabe entero, pierde: 77 contra 98 |
| bloomery | Unas filas por delante y otras por detrás, según él mismo | Fase 10, y su lista de ideas que fallaron |
| paddock | Gana a llama.cpp, vLLM y SGLang en RTX PRO 6000 y B200 | Es nuestro caso, un modelo entero en la GPU, pero su README no da cifras. Sirve cómo lo hace: grafos de CUDA y kernels por formato |
| TokenSpeed | Récords en GB300 y MI355X | No: centro de datos |

En lo leído, ninguno da cifras que demuestren ventaja con un modelo denso que cabe entero. Ahí lo que queda por ganar es esto, por orden:

1. **Lanzar el paso entero de una vez** (grafos de CUDA; los usan Strata, RustingStrata, bloomery, paddock y llama.cpp). Va en forja, `t_b9bfa84e`. Medido en esta máquina, 970 kernels, que son los de un token de Dory:

   | Grupos de 256 hilos por kernel | Uno a uno | En un grafo |
   |---:|---:|---:|
   | 1 | 13,6 ms | 0,6 ms |
   | 1024 | 14,3 ms | 1,9 ms |
   | 4096 | 15,3 ms | 6,0 ms |

   - Es una prueba con un kernel mínimo: 14 µs por lanzamiento en Windows. En Dory son como mucho unos 13 de sus 33 ms por token. Se gana solo lo que la GPU espera a la CPU, así que **lo primero es medir ese hueco** con el modelo real.
   - Un grafo fija punteros y tamaños: la caché no puede moverse, y la posición tiene que leerse de la memoria de la GPU. Al crecer la caché se graba otra vez; paddock apunta unos 6 ms por grabación.
2. **El trozo de prompt de cada paso.** Hecho: con otros textos escribiendo, lo que quepa en 250 ms (o en dos pasos de los que solo escriben, si es más), según lo que tardó el último trozo. Con un solo texto siguen siendo 512. En la CPU, con dos modelos pequeños y la máquina compartida, los mayores apenas ganan; falta medirlo en una GPU (bloomery mide 1,35 veces con 4096 frente a 512). vLLM también quita su tope si solo hay una petición.
3. **Preparar el paso siguiente mientras corre el actual** (`async_scheduling` de vLLM). Solo si, tras el punto 1, la GPU sigue esperando entre pasos.

Leer prompts en CUDA sigue limitado por los bytes por activación, no por esto: `--dtype tf32` ya está, falta medirlo en los demás modelos.

**Cómo medir:** los mismos tokens en los dos motores, sin caché de prompts, una petición de calentamiento, y el rival con sus mejores opciones. Lo que se pruebe y no gane se apunta en `RESULTADOS.md`, con la condición para volver a probarlo.

## Fase 5: LoRA

1. Hecho en forja: leer adaptadores en GGUF y de PEFT, fundirlos o dejarlos aparte del peso.
2. Hecho aquí: `--lora`, `--lora-scaled` y `/lora-adapters`, con los nombres de llama.cpp.
3. Hecho: una fuerza distinta para cada adaptador en cada petición. Van en una sola pasada, salvo con expertos: cada uno recibe filas salteadas, y hay que llevarle la fuerza de cada una.
4. Hecho: cargar y quitar adaptadores en marcha y elegirlos con `model`, como vLLM (`--lora-dir`).
5. aLoRA, y los adaptadores internos de `graniteswitch`.

Sobre GPTQ y AWQ, fundir es un error; sin fundir, sí se puede.

## Fase 8: decodificación especulativa

Por orden: MTP (pesos que el modelo ya trae y hoy se descartan), EAGLE-3, DFlash, DSpark y LiLiCorr. Los tres últimos necesitan su propia arquitectura de draft. Con estados recurrentes hace falta poder volver atrás: guardar una copia del estado antes de cada propuesta, con los mismos [puntos de control](API.md#caché-de-los-modelos-recurrentes) del servidor.

- **Hecho en `serve` y `generate`:** modelo borrador dentro del lote continuo, con cualquier muestreo y gramática. Probado con prompts de hasta 1290 tokens. Falta medirlo con modelos reales. En inferrax, un usuario midió 2 aciertos de 32 con draft y 19 de 24 sin él, con unos 22.700 tokens ([issue 44](https://github.com/erfanzar/inferrax/issues/44)).
- **Hecho: n-gramas** (`--spec-type ngram-simple`), con la misma decisión de cuántos proponer. Los modelos recurrentes lo rechazan: volver atrás pide releer los aciertos en cada fallo. Falta medirlo con textos reales.
- **Cuántos tokens proponer:** los que den más tokens esperados por milisegundo, con el tiempo medido de cada tamaño de paso y la aceptación de cada posición. Cero es una respuesta válida. Hecho, con una misma cantidad para todos los textos de un paso; falta medirlo con modelos reales en una GPU. vLLM reparte ese presupuesto entre todas las peticiones, y ExLlamaV3 corrige la confianza del draft con la aceptación observada.
- **El mismo texto hay que comprobarlo por backend y por número de filas.** Verificar varias filas a la vez puede usar otro kernel y redondear distinto: Strata lo ha visto cambiar según la tarjeta.
- **Lo que ya falló a otros:** n-gramas en CPU, 1,19 aceptados por paso cuando hacían falta 1,39 (bloomery); dos propuestas fijas, más lentas que ninguna en RustingStrata y que parar por probabilidad en bloomery; un draft que quita sitio a los expertos.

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
| Expertos en RAM y el resto en la GPU | llama.cpp, Strata, inferrax | Hecho: los justos para que quepa lo demás, o `--n-cpu-moe`, y con `--moe-copies`, copias en la GPU de los más usados, apagado hasta medirlo. Falta medirlo en una GPU, y ver si entonces conviene sacar los expertos de más capas: con los justos sobra poco sitio para copias |
| Capas densas en SSD | llama.cpp (por el mapeo) | Hecho en CPU (`forja::io::Pager`), y con `cuda:0+cpu` van del SSD a la GPU al leer prompts. Los expertos van de uno en uno, y solo los que reciben 32 tokens o más. También las de Mamba y atención lineal, cuyo estado vuelve a la RAM. Falta medirlo en una GPU. Al escribir, token a token, las calcula la CPU: el PCIe suele ir más lento que la RAM |
| Expertos en SSD | Strata, inferrax | Hecho en CPU (`forja::io::Residents`): los más usados se quedan en la RAM y los demás se leen al usarlos. De 3 a 4 veces más rápido que antes si faltan 100 MiB de 490 ([medidas](RESULTADOS.md#expertos-que-no-caben-en-la-ram)). Falta medirlo con un modelo de muchos GiB |
| Caché KV en 8 y 4 bits | llama.cpp, vLLM | 8 bits hecho (`--cache q8_0`), con kernels de CPU y GPU. Falta probarlo y medirlo en una GPU real. En 4 bits las claves [rompen Qwen3](RESULTADOS.md#caché-en-4-bits-descartada); solo valdría para los valores, con un 24 % menos de memoria |
| Descargar la caché KV a RAM y disco | Strata, vLLM | Las conversaciones que nadie usa ya van a los dos (`--cache-ram`, `--cache-disk`); falta la de un texto que se está escribiendo |
| Repartir cada matriz entre GPU | llama.cpp, vLLM | `forja::collective` ya tiene las sumas y los repartos |
| Paralelismo de datos y de expertos, varias máquinas | vLLM | `forja-remote` es la base. Lo último |

**Expertos fuera de la GPU** (hecho, sin medir: `Copies` en `model.rs`, con la cuenta de `forja::io::Uses`): una caché con tope, que protege a los que se reutilizan. Los que usa el paso en curso no se pueden desalojar, y la lectura anticipada se detiene si no cabe: en inferrax los pisaba y daba logits malos sin error ([issue 55](https://github.com/erfanzar/inferrax/issues/55)). El test compara los logits con una caché menor que los expertos de una capa. Antes de diseñarla hay que medir PCIe: inferrax trabaja con memoria unificada.

- **El experto que falta se calcula en la CPU**, a la vez que la GPU, en vez de copiarlo: así lo hacen Strata, RustingStrata, bloomery y ktransformers.
- **Los residentes se eligen por uso reciente**, y se cambian solo entre pasos y con margen, para que no vayan y vengan. bloomery dice pasar de 29 a 44 tokens/s con esto en DeepSeek V4.1. Aquí entre dos pasadas van como mucho 64 MiB, y un experto echa a otro si recibe 32 tokens recientes más. Los tests los dejan fijos.
- **La caché KV y los expertos se reparten la misma VRAM**: el reparto se decide junto. La caché va primero: su sitio se aparta al cargar, la memoria libre se mide en cada pasada, y si se acaba, las copias se quedan en la mitad. Con pesos en bloques de 4 bits, la CPU y la GPU no redondean igual, así que con copias el texto puede cambiar como cambia entre las dos: con Qwen3-0.6B-MoE `Q4_K_M` y Vulkan por software, en 66 tokens, la perplejidad es 174,8 con todos los expertos en la CPU y 177,5 con copias (error de 86).
- **En SSD, dejar la caché de páginas al sistema.** A bloomery le fue peor con `mlock`, con `O_DIRECT` y con más lectura anticipada.

## Qué falta en forja

| Pieza | Fase | Estado en forja |
|---|---|---|
| `route` con sigmoide, sesgo y las variantes raras | 3 | Hecho: `nn::SigmoidRouter`, con sesgo, grupos y escala; `nn::Moe` lo usa |
| Leer, fundir y aplicar LoRA | 5 | Hecho |
| Redimensionar como Pillow; mel y fbank | 9 | Pendiente, apuntado; hay código en `view-rs` y `transcribe-rs` |
| Atención MLA con su caché | 7 | Hecho: `nn::LatentAttention`; la caché es una `KvCache` con los latentes |
| Mamba 2 | 7 | Hecho: `nn::Mamba2` |
| RWKV 7 | 7 | Hecho: `nn::Rwkv7Block` y `Tensor::wkv7`, posición a posición y sin kernel propio |
| Atención dispersa (DSA) y su índice | 11 | No está |
| Caché KV cuantizada | 10 | `q8_0` sí; en GPU, sin medir |
| Lanzar de una vez un tramo grabado (`cuGraph`) | 4b | `Graph::capture` ya graba; falta esto (`t_b9bfa84e`) |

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
