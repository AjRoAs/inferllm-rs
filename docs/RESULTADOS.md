# inferllm-rs frente a llama.cpp

Diciembre de 2026. llama.cpp b13548 (binarios Vulkan y CUDA), CPU de la máquina de desarrollo (20 hilos), greedy, 128 tokens por prompt, los 12 prompts de `scripts/prompts.py` (inglés, español, japonés, código, números, espacios, marcas de chat, emojis).

Modelos: Qwen3-0.6B, Qwen2.5-0.5B-Instruct y Llama 3.2 1B Instruct, en `Q8_0` (los GGUF oficiales) y en `f32` (los mismos pesos pasados a `f32` con `examples/widen.rs`, que escribe con el escritor GGUF de forja; llama.cpp los carga).

## Texto greedy

| Pesos | Caché y atención de llama.cpp | inferllm-rs | Textos idénticos |
|---|---|---|---|
| `f32` | `f32`, flash attention off | `--cache f32` | **36 de 36** |
| `f32` | `f16`, flash attention off | `--cache f16` | 35 de 36 |
| `f32` | por defecto (`f16`, flash attention auto) | `--cache f16` | 35 de 36 |
| `Q8_0` | `f32`, flash attention off | `--cache f32` | 14 de 36 |

La tokenización del prompt coincide con `llama-tokenize` en los 36 casos de cada fila.

**Por qué `Q8_0` se separa.** Con pesos cuantizados, ggml y forja redondean también las activaciones a 8 bits antes de cada producto. Una diferencia de un ulp antes de redondear cambia un código, y eso basta para cambiar el token cuando dos candidatos están empatados. `inferllm-rs margin` mide la diferencia de logits en el primer token distinto: en los 22 casos va de 0,002 a 0,21, con un rango de logits de 22 a 40. Son empates, no errores. La única diferencia con caché `f16`, la misma en las dos filas, es un empate aún más fino (0,0002).

## Log-probabilidades con `Q8_0`

Medidas antes de la atención en una pasada y no repetidas después.

`scripts/logprob_agreement.py`: en cada posición del texto greedy de llama.cpp (32 tokens por prompt), diferencia de log-probabilidad de los 10 tokens más probables. `llama0`: llama-server con caché `f32` y flash attention off; `llama1`: llama-server por defecto; `exacto`: el mismo grafo en float64 con los pesos descuantizados (`scripts/reference_f64.py`).

| Modelo | Par | Mismo token más probable | Media \|d\| | p99 \|d\| |
|---|---|---|---|---|
| Qwen3-0.6B | forja – llama0 | 98,2 % | 0,078 | 0,36 |
| | llama0 – llama1 | 99,0 % | 0,079 | 0,39 |
| | forja – exacto | 98,5 % | 0,077 | 0,33 |
| | llama0 – exacto | 98,7 % | 0,078 | 0,35 |
| Qwen2.5-0.5B | forja – llama0 | 97,5 % | 0,074 | 0,43 |
| | llama0 – llama1 | 97,3 % | 0,073 | 0,37 |
| | forja – exacto | 97,6 % | 0,074 | 0,36 |
| | llama0 – exacto | 97,8 % | 0,074 | 0,35 |
| Llama 3.2 1B | forja – llama0 | 99,2 % | 0,055 | 0,25 |
| | llama0 – llama1 | 99,2 % | 0,056 | 0,27 |
| | forja – exacto | 99,2 % | 0,046 | 0,23 |
| | llama0 – exacto | 99,5 % | 0,049 | 0,24 |

forja está tan cerca de llama.cpp como llama.cpp de sí mismo con otra caché, y tan cerca del cálculo exacto como llama.cpp.

Antes de esta comparación, forja guardaba en `f32` la escala de cada bloque de 32 activaciones, y ggml en `f16`: los productos `Q8_0` diferían de ggml en 1,5e-3. Corregido en forja (`cpu_packed.rs`): ahora 3e-7.

## Directorios de Hugging Face

24 de diciembre de 2026. Los mismos 12 prompts, en `f32`. Las referencias son archivos publicados.

**Safetensors frente a GGUF** (`scripts/compare_formats.py`, 128 tokens). Los GGUF son los `BF16` de unsloth, hechos con el conversor de llama.cpp a partir de los mismos pesos.

| Modelo | CPU | CUDA |
|---|---|---|
| Qwen/Qwen3-0.6B | **12 de 12** | **12 de 12** |
| unsloth/Llama-3.2-1B-Instruct | **12 de 12** | **12 de 12** |

`inferllm-rs convert` hace de estos dos directorios los mismos tensores que el conversor de llama.cpp, byte a byte (310 y 147), con el mismo vocabulario y las mismas fusiones, y llama.cpp genera con ellos.

Qwen2.5-0.5B no sirve para esta prueba: su GGUF `fp16` oficial no lleva los pesos de los safetensors (las normas de la capa 0 difieren un 46 %), y solo 1 de 12 textos coincide. Para `qwen2` vale la tabla siguiente.

**Frente a transformers** 5.27 (`scripts/compare_transformers.py`, 64 tokens, los dos en CUDA). Diferencia: la de log-probabilidad de los 10 tokens más probables en cada posición.

| Modelo | Pesos | Textos idénticos | Diferencia media | Máxima |
|---|---|---|---|---|
| JunHowie/Qwen3-0.6B-GPTQ-Int4 | GPTQ, 4 bits | 12 de 12 | 1,1e-5 | 1,1e-4 |
| Qwen/Qwen3-0.6B-GPTQ-Int8 | GPTQ, 8 bits | 12 de 12 | 1,1e-5 | 1,4e-4 |
| Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4 | GPTQ, 4 bits | 12 de 12 | 1,0e-5 | 1,3e-4 |
| AMead10/Llama-3.2-1B-Instruct-AWQ | AWQ | 12 de 12 | 3,1e-3 | 5,7e-2 |
| Qwen/Qwen2.5-0.5B-Instruct-AWQ | AWQ | 12 de 12 | 5,2e-3 | 8,1e-2 |
| unsloth/Qwen3-0.6B-bnb-4bit | bitsandbytes, NF4 | 12 de 12 | 1,1e-5 | 1,4e-4 |
| unsloth/Llama-3.2-1B-Instruct-bnb-4bit | bitsandbytes, NF4 | 12 de 12 | 1,2e-5 | 1,0e-4 |
| Qwen/Qwen3-0.6B | sin cuantizar | 12 de 12 | 1,2e-5 | 9,5e-5 |
| unsloth/Llama-3.2-1B-Instruct | sin cuantizar | 12 de 12 | 1,2e-5 | 7,8e-5 |
| Qwen/Qwen2.5-0.5B-Instruct | sin cuantizar | 12 de 12 | 1,1e-5 | 1,5e-4 |

- **La referencia calcula en `f32`.** Con los `bf16` que piden los archivos de bitsandbytes, transformers da logits a saltos de 0,06 a 0,12 y solo coinciden 5 y 6 textos de 12.
- **AWQ difiere más por gptqmodel**, que redondea los pesos al abrirlos. Con los mismos códigos abiertos sin redondear, en un texto de prueba la diferencia media baja de 1,7e-3 a 3,6e-6.
- **Dispositivos.** Qwen3-0.6B sin cuantizar, su GPTQ, su NF4 y el AWQ de Llama 3.2 dan los mismos 24 tokens en CPU, CUDA, Vulkan y OpenCL (RTX 5060 Ti), HIP (Radeon 880M) y XDNA.
- **Sin comparar con transformers:** mgoin/Qwen3-0.6B-NVFP4 y vllm/Qwen3-0.6B-MXFP8 dan texto correcto en CUDA, pero transformers cuantiza además las activaciones.

### Mistral, Gemma y YaRN desde su directorio

`scripts/compare_transformers.py` contra transformers 5.27, los dos en `f32`. Prompts cortos: los 12 de `scripts/prompts.py`.

| Modelo | Dispositivo | Tokens | Textos iguales | Diferencia media | Máxima |
|---|---|---|---|---|---|
| TinyMistral 248M | CUDA | 64 | **12 de 12** | 4,6e-6 | 3,6e-5 |
| TinyLlama 1.1B | CUDA | 64 | **12 de 12** | 5,5e-6 | 5,7e-5 |
| Gemma 1 2B | CUDA | 64 | **12 de 12** | 6,4e-6 | 7,3e-5 |
| Gemma 2 2B | CUDA | 64 | **12 de 12** | 5,2e-6 | 3,6e-5 |
| Gemma 3 270M | CUDA | 64 | **12 de 12** | 1,5e-5 | 2,7e-4 |
| Gemma 3 1B | CUDA | 64 | **12 de 12** | 1,6e-5 | 3,5e-4 |
| Ministral 3 3B (YaRN) | CPU | 24 | **12 de 12** | 4,8e-6 | 8,2e-5 |
| TinyMistral 248M, prompt de 8954 | CUDA | 32 | **1 de 1** | 1,3e-4 | 2,7e-3 |
| Gemma 3 270M, prompt de 8953 | CUDA | 32 | **1 de 1** | 2,2e-3 | 2,3e-2 |
| Ministral 3 3B (YaRN), prompt de 8570 | CPU | 16 | **1 de 1** | 2,3e-4 | 5,4e-3 |

Sin comprobar: Mistral 7B, que en `f32` ocupa 29 GB, y un texto con NTK dinámico.

## Mistral, Gemma y contextos largos

24 de diciembre de 2026. Greedy con pesos y caché en `f32` en los dos programas; llama.cpp en CPU, con flash attention desactivada. Los pesos son los `Q8_0` publicados, pasados a `f32` con `examples/widen.rs`.

### Prompts cortos

Los 12 prompts de `scripts/prompts.py`, 64 tokens por prompt.

| Modelo | Tokenizador | inferllm-rs en | Textos idénticos |
|---|---|---|---|
| Ministral 3 3B Instruct | BPE, `tekken` | CPU | **12 de 12** |
| Gemma 3 270M | SentencePiece | CPU, CUDA, Vulkan (RTX 5060 Ti y Radeon 880M) | **12 de 12** en cada uno |
| Gemma 3 1B | SentencePiece | CPU | **12 de 12** |
| Gemma 2 2B | SentencePiece | CUDA (9 prompts) y CPU (los otros 3) | 11 de 12, y un empate |
| Gemma 1 2B | SentencePiece | CPU y CUDA | **12 de 12** en cada uno |
| TinyLlama 1.1B (vocabulario de LLaMA 2) | SentencePiece | CPU y Vulkan (RTX 5060 Ti) | **12 de 12** en cada uno |

**El empate de Gemma 2.** En el prompt de la paella, los dos candidatos distan 0,0012 en un rango de logits de 38,4. La diferencia viene de llama.cpp en CPU, que lee GELU de una tabla redondeada a `f16`. llama.cpp por Vulkan usa la fórmula y da el texto de inferllm-rs, que es el mismo en CPU y en CUDA.

### Prompts largos

48 tokens después de cada prompt. Son listas de datos con preguntas al final (`compare_llama.py --long`) y un documento en español. Los modelos son pequeños y a menudo contestan mal: lo que se compara es que se equivoquen igual.

| Modelo | RoPE | Tokens del prompt | inferllm-rs en | Texto |
|---|---|---|---|---|
| Ministral 3 3B | YaRN x16 sobre 16.384, el del archivo | 8570 | CPU | idéntico |
| Qwen3-0.6B | YaRN x4 sobre 4096, a mano | 8569 y 9613 | CUDA | idéntico en los dos |
| TinyLlama 1.1B | YaRN x8 sobre 2048, a mano | 9334 y 11352 | CUDA | idéntico en los dos |
| Gemma 3 270M | ventana de 512, sin escalado | 1405 y 8953 | CUDA | idéntico en los dos |
| Gemma 3 1B | ventana de 512, sin escalado | 1405 y 8953 | CUDA | idéntico en los dos |
| Gemma 2 2B | ventana de 4096, sin escalado | 5871 | CUDA | idéntico |

NTK no está en llama.cpp: sus frecuencias coinciden con las de transformers 5.27 (`tests/llm.rs` de forja), pero no se ha comparado texto.

### Tokenizadores

`scripts/compare_tokens.py` contra `llama-tokenize`: 65 textos por modelo (los 12 prompts, espacios y bytes raros, marcas de chat, varios alfabetos y mezclas al azar). **585 de 585 iguales**, unos 61.000 tokens, en TinyLlama, Mistral 7B v0.3, Ministral 3 3B, Gemma 1 2B, Gemma 2 2B, Gemma 3 270M y 1B, Qwen3-0.6B y Llama 3.2 1B.

### Plantillas de chat

`scripts/compare_templates.py` contra `apply_chat_template` de transformers 5.27: las 87 plantillas que trae llama.cpp y las de 7 modelos GGUF, con 12 conversaciones cada una (herramientas, razonamiento, contenido por partes, orden incorrecto...).

| Resultado | Casos |
|---|---|
| Mismo texto | 917 |
| Los dos rechazan la conversación | 205 |
| Distinto | 6 |

- **3 casos de `llama-cpp-deepseek-r1`:** transformers falla (`tojson` no acepta un generador) e inferllm-rs escribe la lista de herramientas.
- **3 casos de `meetkai-functionary-medium-v3.1`:** la plantilla usa `| safe`, y Jinja2 convierte entonces `<` y `"` en entidades HTML. inferllm-rs deja el texto como está.

### Lo que cuesta cuantizar

`scripts/quant_loss.py` en CUDA: log-probabilidades de `--quant q4_k` frente a las de `f32`, en las posiciones del texto greedy de `f32`. «Diferencia» es la de los 10 tokens más probables; «pérdida», la log-probabilidad que pierde el token que elige `f32`.

| Modelo | Posiciones | Mismo token más probable | Diferencia media | p99 | Pérdida (nats por token) |
|---|---|---|---|---|---|
| Gemma 3 1B | 779 | 90,6 % | 0,76 | 4,0 | 0,088 |
| TinyLlama 1.1B | 682 | 89,3 % | 0,53 | 3,4 | 0,082 |

La referencia sale del `Q8_0` publicado, así que esto mide lo que se pierde de `Q8_0` a `Q4_K`, no desde los pesos originales. Por lo mismo, `Q8_0` da en CUDA exactamente las cifras de `f32`: son los mismos pesos.

### Sin comprobar

- **Mistral 7B v0.3** solo con `Q8_0`: tokenizador y un texto con sentido. En `f32` ocupa 29 GB, más del límite de memoria de estas pruebas (20 GB).
- **Gemma 2 y 3 27B**, que tienen otra escala de atención.
- **Velocidad:** no se midió contra llama.cpp. La máquina estuvo ocupada por otros programas (carga de 15 a 60) todo el tiempo.

## Velocidad y memoria

**En CUDA, estas tablas son anteriores a los kernels del 25 de diciembre:** para generar vale la [tabla de abajo](#sin-servidor), y para leer prompts y cargar, [esta otra](#leer-prompts-y-cargar-en-cuda).

23 de diciembre de 2026, contra llama.cpp b13548, alternando los dos programas en cada ronda (`scripts/bench.py`, 5 rondas). Cada cifra es la mediana; la proporción es la mediana de las proporciones de cada ronda, con la peor y la mejor entre paréntesis. inferllm-rs usa caché `f32`; llama.cpp, sus opciones por defecto (caché `f16`, flash attention).

**Con cuántos hilos.** Otros programas ocuparon entre 11 y 15 de los 20 hilos de la máquina todo el tiempo, así que cada programa usó 4. Con los hilos por defecto y la máquina casi libre (carga 5-7) solo hay una pasada, de una compilación anterior del mismo día: está al final.

### Generar 128 tokens (tokens por segundo)

| Modelo | Dispositivo | inferllm-rs | llama.cpp | Proporción |
|---|---|---|---|---|
| Qwen3-0.6B `Q8_0` | CUDA (RTX 5060 Ti) | 278 | 423 | **0,65** (0,60-0,67) |
| Qwen3-0.6B `Q4_K_M` | CUDA | 274 | 411 | **0,67** (0,60-0,69) |
| Qwen3-4B `Q4_K_M` | CUDA | 66 | 127 | **0,52** (0,52-0,52) |
| Qwen3-0.6B `Q8_0` | CPU | 43 | 43 | **0,90** (0,73-1,23) |
| Qwen3-0.6B `Q4_K_M` | CPU | 64 | 73 | **0,81** (0,74-1,27) |
| Qwen3-4B `Q4_K_M` | CPU | 11 | 12 | **0,88** (0,76-1,02) |

### Leer un prompt de 512 tokens (tokens por segundo)

| Modelo | Dispositivo | inferllm-rs | llama.cpp | Proporción |
|---|---|---|---|---|
| Qwen3-0.6B `Q8_0` | CUDA | 8860 | 25650 | **0,35** (0,32-0,43) |
| Qwen3-0.6B `Q4_K_M` | CUDA | 8839 | 25622 | **0,34** (0,34-0,38) |
| Qwen3-4B `Q4_K_M` | CUDA | 1202 | 6333 | **0,19** (0,18-0,21) |
| Qwen3-0.6B `Q8_0` | CPU | 270 | 128 | **2,15** (1,57-2,72) |
| Qwen3-0.6B `Q4_K_M` | CPU | 342 | 257 | **1,30** (1,26-1,46) |
| Qwen3-4B `Q4_K_M` | CPU | 60 | 39 | **1,44** (1,34-1,62) |

### Memoria máxima (MiB)

La de CPU es la residente, con las páginas del archivo que llama.cpp proyecta en memoria. La de vídeo es la que da `nvidia-smi` para el proceso.

| Modelo | CPU: inferllm-rs | CPU: llama.cpp | CUDA, vídeo: inferllm-rs | CUDA, vídeo: llama.cpp |
|---|---|---|---|---|
| Qwen3-0.6B `Q8_0` | 838 | 934 | 1194 | 1112 |
| Qwen3-0.6B `Q4_K_M` | 609 | 908 | 822 | 880 |
| Qwen3-4B `Q4_K_M` | 2779 | 4446 | 3484 | 2908 |

### Leer prompts y cargar en CUDA

26 de diciembre de 2026, RTX 5060 Ti, con los demás programas en pausa.

| Modelo | Leer 512 tokens, tokens/s: el 25 por la mañana | Antes de las teselas | Con teselas | Ahora | llama.cpp | Proporción | Techo siendo exactos |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B `Q8_0` | 8952 | 15307 | 27934 | 30273 | 32027 | **0,95** | 1,13 |
| Qwen3-4B `Q4_K_M` | 1264 | 2652 | 4255 | 4556 | 6857 | **0,66** | 0,79 |
| Qwen3-8B `Q8_0` | 784 | 1551 | 2490 | 2691 | 4111 | **0,65** | 0,76 |

`bench -p 512 -n 0 -r 5 --cache f16` contra `llama-bench`, mediana de 3 rondas alternadas (las dos primeras columnas son de medidas anteriores). El techo es un cálculo: los productos a la velocidad de una prueba mínima y el resto como está ([detalle](../../forja-rs/docs/TECHO-PROMPTS-CUDA.md)).

**Los dos bancos hacen el mismo trabajo:** lotes de 512, caché en `f16` y logits solo de la última posición. En el final de la última capa, llama.cpp solo calcula esa posición; desde esta medida, inferllm-rs también. Una diferencia va en contra de inferllm-rs: crea la caché dentro del tiempo medido y `llama-bench` antes de empezar.

 Leer prompts sigue siendo lo más lento frente a llama.cpp. Los textos no cambian: 20 de 20 iguales byte a byte a los de antes, en cuatro modelos y con prompts de unos 5 a 900 tokens.

#### Menos bits por activación

llama.cpp redondea las activaciones a 8 bits; forja usa unos 23, en tres bytes. Esto es lo que cambiaría con menos, **medido en un prototipo**. La opción de dos bytes está ahora en forja, apagada: es `--dtype tf32`, y con estos tres modelos no se ha vuelto a medir:

| Modelo | Bytes | Tokens/s | Frente a llama.cpp | Perplejidad |
|---|---:|---:|---:|---:|
| Qwen3-0.6B `Q8_0` | 3 (hoy) | 26361 | 0,83 | 22,1691 |
| | 2 | 31201 | 0,98 | 22,1685 |
| | 1 | 33282 | 1,04 | 22,6523 |
| | llama.cpp | 31951 | 1 | 22,1552 |
| Qwen3-4B `Q4_K_M` | 3 (hoy) | 4206 | 0,61 | 14,4917 |
| | 2 | 4795 | 0,70 | 14,4920 |
| | 1 | 5528 | 0,81 | 14,7474 |
| | llama.cpp | 6845 | 1 | 14,5163 |
| Qwen3-8B `Q8_0` | 3 (hoy) | 2348 | 0,57 | 9,1278 |
| | 2 | 2868 | 0,70 | 9,1281 |
| | 1 | 3027 | 0,74 | 9,1903 |
| | llama.cpp | 4095 | 1 | 9,1284 |

- **Perplejidad:** WikiText-2 (test), los primeros 100 fragmentos de 512 tokens en el 0,6B y 40 en los otros. Sirve para comparar filas entre sí: el error de cada cifra (0,3 a 0,5) es mucho mayor que las diferencias.
- **Un byte pierde más aquí que en llama.cpp.** El prototipo usa una escala por fila entera y llama.cpp una por bloque.
- **Solo el 0,6B llega a 1,** con uno o dos bytes. En los otros no llega ninguna opción: parte del tiempo no son productos.
- **Velocidad:** una tanda de 5 repeticiones por fila, anterior a la última mejora de los productos (la tabla de arriba): el prototipo no la incluye. La perplejidad se midió antes de afinar la atención, que no cambia la precisión de los productos.

| Modelo | Arrancar, cargar y dar un token, s: antes | Ahora | llama.cpp | Memoria de vídeo, MiB: antes | Ahora | llama.cpp |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-4B `Q4_K_M` | 1,51 | 0,71 | 1,07 | 2542 | 2544 | 2902 |
| Qwen3-8B `Q8_0` | 6,26 | 1,60 | 2,20 | 8624 | 7992 | 8194 |

La mejor de 4 rondas alternadas en el 4B y de 2 en el 8B, con el archivo ya en la memoria del sistema; leerlo del disco no se ha medido. llama.cpp reserva la caché para 512 posiciones e inferllm-rs la va ampliando. Los pesos van del archivo a la GPU sin copias intermedias, y la tabla de embeddings se queda en la RAM si la salida tiene matriz propia, como en el 8B (631 MiB).

### Otras medidas de Qwen3-0.6B `Q8_0`

| | inferllm-rs | llama.cpp | Proporción |
|---|---|---|---|
| CPU, generar, hilos por defecto, carga 5-7 | 72 | 81 | 0,89 |
| CPU, leer el prompt, hilos por defecto, carga 5-7 | 879 | 663 | 1,33 |
| CUDA, generar, carga 5-7 | 281 | 439 | 0,64 |
| CPU, generar, `scripts/speed.sh`, 4 hilos, 9 rondas con 6-8 núcleos ocupados por otros | 53 | 69 | 0,82 (0,71-0,98) |
| CPU, lo mismo, 5 rondas sin esperar | 50 | 64 | 0,79 (0,53-0,92) |
| CUDA, generar, `scripts/speed.sh`, 5 rondas | 253 | 406 | 0,63 (0,58-0,69) |

### Qué cambió

Antes de esta fase, inferllm-rs iba a 0,33 veces la velocidad de llama.cpp en CPU y a 0,23 en CUDA: cada token copiaba la caché entera y cada capa eran unas 70 operaciones pequeñas. Ahora la caché se escribe en su sitio, la atención, RMSNorm, RoPE y SwiGLU van en una pasada, y los productos de CPU usan hilos que no se duermen entre bucle y bucle ([detalle](../../forja-rs/docs/BACKENDS.md#operaciones-en-una-pasada)).

**Lo que queda.** Leer el prompt en CUDA va de 1,06 a 1,5 veces más lento que llama.cpp ([PENDIENTE.md](../../forja-rs/docs/PENDIENTE.md)). HIP, Vulkan y OpenCL no se han comparado con llama.cpp.

## Varias peticiones a la vez

24 de diciembre de 2026, RTX 5060 Ti, Radeon 880M y CPU.

### El mismo texto que solo

`scripts/compare_server.py`: 16 prompts de distinta longitud enviados a la vez a `serve` con 6 sitios, la mitad en streaming y cuatro con el mismo principio, contra `generate` con cada uno por separado. Greedy, pesos y caché `f32`.

| Modelo | CPU | CUDA (RTX) | Vulkan (RTX) | HIP (Radeon) | Vulkan (Radeon) |
|---|---|---|---|---|---|
| Qwen3-0.6B | 16 de 16 | 16 de 16 | 16 de 16 | 16 de 16 | 16 de 16 |
| Gemma 3 270M | 16 de 16 | 16 de 16 | 16 de 16 | 16 de 16 | 16 de 16 |
| Qwen2.5-0.5B | | 16 de 16 | 16 de 16 | | |

En casi todas las tandas, entre 863 y 1811 tokens salieron de la caché de otro texto; depende del orden en que llegan y de los sitios libres.

**Con pesos cuantizados, en la CPU el texto puede cambiar.** Gemma 3 270M `Q8_0` da 8 de 16 iguales y Qwen3-0.6B `Q4_K_M`, 9 de 16; en HIP, 16 de 16 los dos. No es por ir acompañado: los logits de un texto en un lote son los mismos, bit a bit, que solo. Es por partir su lectura, cosa que el servidor hace para repartir el paso o seguir desde la caché. Leer los mismos tokens de golpe o en trozos, sin más textos, mueve los logits entre 0,3 y 0,8 con pesos cuantizados en la CPU, que redondea las activaciones a 8 bits, y 0,00002 con `f32`.

### Velocidad contra `llama-server`

`scripts/bench_server.py`, 5 rondas alternadas, prompts nuevos de 100 tokens, streaming y caché `f16` en los dos. 128 tokens por petición; en CPU, 64 y 4 hilos en cada programa. **Otros programas ocupaban entre 14 y 20 de los 20 hilos todo el tiempo.** Los dos servidores esperaban a la CPU, así que estas cifras dicen lo que se ve en una máquina ocupada, no lo que da la GPU.

| Modelo | Dispositivo | Peticiones | Tokens/s, todas: inferllm-rs / `llama-server` | Proporción | Primer token, ms |
|---|---|---:|---|---|---|
| Qwen3-0.6B `Q8_0` | CUDA | 1 | 89 / 80 | 0,89 (0,27-2,45) | 36 / 108 |
| | | 4 | 204 / 225 | 0,91 (0,72-4,69) | 98 / 424 |
| | | 16 | 254 / 261 | 0,89 (0,64-1,86) | 341 / 1434 |
| Qwen2.5-0.5B `Q8_0` | CUDA | 1 | 118 / 147 | 0,76 (0,64-0,87) | 43 / 62 |
| | | 4 | 237 / 207 | 1,03 (0,72-1,89) | 88 / 276 |
| | | 16 | 335 / 311 | 1,11 (0,70-1,53) | 235 / 505 |
| Qwen3-0.6B `Q8_0` | Vulkan (RTX) | 1 | 36 / 112 | **0,34** (0,32-0,46) | 150 / 221 |
| | | 4 | 59 / 188 | **0,30** (0,27-0,57) | 354 / 218 |
| | | 16 | 63 / 127 | **0,60** (0,43-1,01) | 1351 / 2825 |
| Qwen3-0.6B `Q8_0` | CPU | 1 | 15 / 11 | 1,46 (0,60-4,04) | 1395 / 1616 |
| | | 4 | 43 / 29 | **1,62** (1,34-1,86) | 1648 / 3405 |
| | | 16 | 26 / 13 | 1,95 (0,86-2,89) | 9656 / 31470 |

### Sin servidor

`scripts/bench_batch.py`: `inferllm-rs bench --parallel` contra `llama-batched-bench`, 128 tokens por texto, caché `f16`. CUDA en la RTX 5060 Ti, con los demás programas en pausa, el 25 de diciembre de 2026. Rondas alternadas: 5 en el 4B y 3 en los demás. «Antes» es la proporción de la versión anterior, medida igual (con el 8B y 16 textos, sin pausar a los demás):

| Modelo | Textos | inferllm-rs, tokens/s | llama.cpp, tokens/s | Proporción | Antes |
|---|---:|---:|---:|---|---:|
| Qwen2.5-0.5B `Q8_0` | 1 | 592,9 | 540,8 | **1,10** (1,10-1,10) | 1,05 |
|  | 4 | 2028 | 1718 | **1,18** (1,18-1,18) | 1,19 |
|  | 16 | 4515 | 3563 | **1,27** (1,26-1,27) | 1,03 |
| Qwen3-0.6B `Q8_0` | 1 | 485,7 | 449,9 | **1,08** (1,08-1,08) | 1,03 |
|  | 4 | 1705 | 1387 | **1,23** (1,22-1,23) | 1,24 |
|  | 16 | 3805 | 2844 | **1,34** (1,34-1,37) | 1,08 |
| Qwen3-4B `Q4_K_M` | 1 | 133,9 | 129,9 | **1,03** (1,03-1,03) | 0,56 |
|  | 4 | 503,1 | 496,7 | **1,01** (1,01-1,02) | – |
|  | 16 | 1497 | 1458 | **1,03** (1,03-1,03) | 0,36 |
| Qwen3-8B `Q8_0` | 1 | 50,6 | 50,14 | **1,01** (1,01-1,01) | 0,63 |
|  | 4 | 193,6 | 188,2 | **1,03** (1,03-1,03) | – |
|  | 16 | 661,9 | 661,8 | **1,00** (0,99-1,00) | 0,6 |

- **Qué cambió en los modelos grandes:** los productos con pesos empaquetados, que son casi todo el paso. Con un texto leen los pesos casi a la velocidad de la memoria. Con varios usan los tensor cores con enteros, sin pasar las activaciones a media precisión ([detalle](../../forja-rs/docs/BACKENDS.md#operaciones-en-una-pasada)).
- **Los textos no cambian:** 16 de 16 iguales byte a byte a los de la versión anterior, de uno en uno (Qwen3 de 0,6B en `Q8_0` y `Q4_K_M`, 4B y 8B, 128 tokens). Y 16 de 16 iguales juntos que solos, con `scripts/compare_server.py`, en Qwen3-0.6B `Q8_0` y Qwen3-4B `Q4_K_M`.
- **Qué cambió antes en los pequeños:** un paso de Qwen2.5 son 203 lanzamientos, y antes 532 con un texto y 628 con varios. Además, los logits se copian a la CPU mientras se calculan ([detalle](../../forja-rs/docs/BACKENDS.md#operaciones-en-una-pasada)). Los textos no cambian: 16 de 16 con `scripts/compare_server.py` en los dos modelos, con `f32` y con `Q8_0`.
- **El banco también cambió:** lee los primeros tokens en un solo paso, como `Batch`, y reserva la caché para los 128 tokens, como llama.cpp. Sin eso, con 16 textos salían 0,98 y 1,03. El servidor reserva hasta 512 posiciones por texto; los más largos se mueven al crecer.
- **Con la CPU llena** no se ha repetido la medida. Antes de este cambio daba entre 0,37 y 0,90 con 16 textos, porque cada lanzamiento necesita la CPU.
- **En HIP (Radeon 880M),** la versión anterior daba 319 tokens/s con Qwen2.5-0.5B y 16 textos, y unos 80 con uno. No se ha repetido con esta. No se ha comparado con llama.cpp.
- **La tabla de los servidores, arriba, es anterior a este cambio.**
- **En CPU gana inferllm-rs** con 4 peticiones en todas las rondas. Con 1 y con 16 las rondas se contradicen.
- **Falta** medir modelos enteros en otros formatos además de `Q8_0` y `Q4_K_M`, y repetir la tabla de los servidores.

## Modelo repartido entre dispositivos

24 de diciembre de 2026, RTX 5060 Ti (16 GB), Radeon 880M, XDNA 2 y CPU.

**Un modelo que no cabe en la GPU.** Qwen3-8B en `f32` ocupa 32,8 GB (el `Q8_0` pasado a `f32` con `llama-quantize`). Con `--device cuda:0+cpu`, 17 capas y la salida van a la RTX y 19 capas a la CPU. Con el prompt `The history of the Roman Empire can be divided into`, los 64 tokens greedy son **los mismos, byte a byte**, que con todo en la CPU.

**Modelos pequeños,** `f32`, 48 tokens de un prompt, comparados con la CPU sola:

| Modelo | `--device` con el mismo texto |
|---|---|
| Qwen3-0.6B | `cuda:0`, `cuda:0+cpu`, `8@cuda:0+cpu`, `8@cuda:0+4@gpu:1+cpu`, `6@xdna+cuda:0`, `auto` |
| Llama 3.2 1B | `cuda:0`, `cuda:0+cpu`, `8@cuda:0+cpu`, `8@cuda:0+4@gpu:1+cpu` |

Las pruebas de `tests/models.rs` contra llama.cpp y transformers (con GPTQ, AWQ y bitsandbytes) también pasan con `FORJA_TEST_DEVICE=8@cuda:0+cpu`; las de Mistral, Gemma y YaRN no se han ejecutado repartidas. Con `Q8_0` el texto puede cambiar al mover capas: la CPU redondea las activaciones a 8 bits y las GPU no, y los empates se resuelven distinto, como se explica arriba.

**Velocidad con el mismo reparto que llama.cpp,** en tokens/s y con la proporción de cada ronda entre paréntesis. 6 hilos en los dos, `scripts/bench.py --devices N@cuda:0+cpu`. Otros procesos ocupaban entre 14 y 19 de los 20 hilos, así que solo sirven las proporciones, y con mucho margen:

| Modelo | Capas en la GPU | Rondas | Leer 128 tokens: inferllm-rs / llama.cpp | Generar: inferllm-rs / llama.cpp |
|---|---|---:|---|---|
| Qwen3-8B `f32`, 32,8 GB | 12 de 36 | 2 | 9,4 / 34 y 15 / 40 (0,27 y 0,37) | 0,85 / 2,1 y 1,2 / 2,7 (0,40 y 0,44) |
| Qwen3-8B `Q8_0` | 18 de 36 | 3 | 32 / 82 (0,23 a 0,42) | 3,7 / 1,8 (1,37 a 2,05) |
| Llama 3.2 1B `f32` | 8 de 16 | 3 | 60 / 157 (0,27 a 0,43) | 7,5 / 2,5 (1,21 a 2,99) |
| Llama 3.2 1B `f32`, repetido | 8 de 16 | 3 | 63 / 154 (0,31 a 0,41) | 8,4 / 7,3 (0,51 a 2,89) |

- **Leer el prompt es 2,5 a 4 veces más lento.** No es por repartir: con todo en la CPU la proporción es la misma (0,38). llama.cpp además sube a la GPU los pesos de las capas de la CPU cuando el prompt es largo; sin eso (`-nopo 1`) sigue ganando en Llama 3.2 1B (0,34). Desde el 1 de enero de 2027 inferllm-rs también lo hace; la tabla es anterior y no se ha repetido.
- **Generar:** en el modelo de 8B en `f32`, inferllm-rs va a menos de la mitad. En los otros dos las rondas se contradicen, y no se puede decir quién gana.
- **Repartir frente a la CPU sola,** Qwen3-8B `f32` con 17 capas en la GPU y todos los hilos, una medida: 1,8 tokens/s contra 0,8.

**`--device auto`** frente al mejor dispositivo solo, generando 64 tokens, por rondas alternadas (mediana de las proporciones; en las dos filas de 6 rondas, con una segunda copia del dispositivo como control):

| Modelo | Dispositivos | Elige | `auto` / mejor | Control |
|---|---|---|---:|---:|
| Qwen3-0.6B `Q8_0`, 5 rondas | RTX, Radeon, CPU | RTX (282 tokens/s; Radeon 61, CPU 32) | 0,99 | |
| Qwen3-0.6B `f32`, 6 rondas | RTX, Radeon, CPU | RTX | 0,99 | 1,00 |
| Qwen3-0.6B `Q8_0`, 6 rondas | sin la RTX | CPU (60-63; Radeon 50) | 1,03 | |

Una tanda anterior de 5 rondas con el `f32`, sin control, dio 0,80 eligiendo también la RTX: otro proceso entrenaba en la misma GPU.

## Cuantización: perplejidad

WikiText-2 (test) entero, 584 fragmentos de 512 tokens, contando la segunda mitad de cada uno como `llama-perplexity`. La calibración usa los primeros 128 fragmentos de 512 tokens del conjunto de entrenamiento. Menos es mejor. El programa que mide es inferllm-rs en CUDA.

**La medida coincide.** Qwen2.5-0.5B-Instruct en `f32`, 40 fragmentos: 13,7565 en inferllm-rs, 13,7566 en llama.cpp y 13,7565 en transformers.

### Matriz de importancia

Qwen3-0.6B, con todas las matrices en el mismo formato y los embeddings en `Q8_0`. En `f32`: 21,95 ± 0,19.

| Formato | Sin matriz | llama.cpp con la suya | inferllm-rs con la suya |
|---|---|---|---|
| `Q2_K` | 36708,26 | 65,50 | 64,73 |
| `Q3_K` | 37,00 | 29,70 | 29,71 |
| `Q4_K` | 24,98 | 23,04 | 23,06 |
| `Q5_K` | 22,64 | 22,25 | 22,25 |
| `Q6_K` | 22,13 | 22,26 | 22,27 |
| `Q4_0` | 25,27 | 24,22 | 24,22 |
| `Q4_1` | 25,89 | 22,55 | 22,55 |
| `Q5_0` | 22,88 | 22,07 | 22,07 |
| `Q5_1` | 22,61 | 22,31 | 22,31 |
| `IQ4_NL` | 24,51 | 23,93 | 23,93 |
| `IQ4_XS` | 24,21 | 24,04 | 24,05 |
| `IQ3_S` | 195,03 | 28,94 | 28,91 |

- **Mismos bytes:** con la misma matriz, los 310 tensores de cada archivo son idénticos a los de `llama-quantize`, en todos los formatos de la tabla. Sin matriz, con el modelo entero, solo se comprobó `Q2_K`; los demás, con los tensores de prueba de forja.
- **Misma matriz:** las dos difieren como mucho en 5 partes por 10.000 del valor mayor de cada capa.
- **`Q2_K` sin matriz destroza este modelo**, también en llama.cpp: su archivo es idéntico y con 10 fragmentos da 42.368.
- **En `Q6_K` la matriz no ayuda aquí:** 22,26 o 22,27 con ella, según el programa, y 22,13 sin ella. La diferencia es menor que el error de cada medida, ± 0,19.

### GPTQ y AWQ

Qwen2.5-0.5B-Instruct, 4 bits, grupos de 128; GPTQ simétrico con amortiguación 0,05 y AWQ con ceros. En `f32`: 15,18 ± 0,11.

| Modelo | Leído por inferllm-rs | Leído por transformers 5.27 |
|---|---|---|
| GPTQ de inferllm-rs | 16,63 | 16,63 |
| GPTQ de GPTQModel 7.15 | 16,58 | 16,59 (con el cargador de GPTQModel, en `bf16`) |
| AWQ de inferllm-rs | 17,65 | 17,65 |
| AWQ de AutoAWQ 0.2.9 | 17,60 | 17,59 |

- **A la par:** inferllm-rs queda un 0,3 % por detrás en los dos, con un error de ± 0,13 en cada medida.
- **transformers carga los dos.** Con la versión 5.27 avisa de que falta `qzeros_format`, una marca interna de GPTQModel: sale igual con el modelo de AutoAWQ y no cambia el resultado. El de AWQ se carga también con transformers 4.51.3 y las capas de AutoAWQ: 17,65.
- **Importa `gptqmodel` antes de cargar un AWQ con transformers 5.27.** Si no, falla con cualquier modelo AWQ, también con el de AutoAWQ: `Tensor.item() cannot be called on meta tensors`.
- **GPTQModel 7.15 guarda con nombres propios** (`self_attn.q`, `mlp.down`, `model.token_embedding`). inferllm-rs los lee; escribe siempre los de Hugging Face.
- **Sin medir:** otros modelos y tamaños, 2 y 8 bits con un modelo real, `--order energy` y la velocidad de calibrar.

## Etapa 5: MoE, Mamba, servidor ampliado y decodificación especulativa

29 de diciembre de 2026 (rama `stage5-pesos-llm`).

- **Arquitecturas (`tests/small_models.rs`, `tests/batch.rs`, `scripts/gen_small_models.py`):** modelos pequeños con pesos aleatorios de Mixtral (`mixtral`, 4 expertos, `top_k = 2`, GQA 4/2) y Mamba (`mamba`, `d_model = 48`, `d_state = 8`, `d_conv = 4`) comparados contra `transformers` 5.x en `f64` (pasada entera, sesión por tramos, `truncate`, conversión a GGUF y `Batch`). Diferencia máxima `< 1e-4` en CPU y `< 2e-4` en CUDA en ambos.
- **Servidor (`tests/server.rs`, `crates/inferllm-grammar/src/lib.rs`):** `logprobs` y `top_logprobs` (en `/v1/completions` y `/v1/chat/completions`, con y sin streaming), `presence_penalty`, `frequency_penalty`, `logit_bias`, salida restringida byte a byte (GBNF, `response_format: json_object` y `json_schema`) y `tools` / `tool_choice` (`none`, `auto`, `required`, función concreta, `role: "tool"` y `finish_reason: "tool_calls"`). 10 de 10 pruebas HTTP reales pasan.
- **Decodificación especulativa (`tests/speculate.rs`, `generate` y `serve` con `--draft MODELO`):** el mismo texto, token a token, que sin borrador, en CPU y en Vulkan por software, con cualquier muestreo, penalización y gramática. Tanto si el borrador es el propio modelo como si es uno de 1 capa que falla casi siempre. Rechaza los modelos cuyo estado no puede volver atrás (Mamba, DeltaNet).

### Mamba en CPU

31 de diciembre de 2026. `mamba-130m-hf` en `f16`, Xeon a 2,8 GHz con 4 hilos, perfil `release`. Entre paréntesis, la memoria máxima. El recorrido selectivo de forja se componía con unas nueve pasadas sobre tensores de `[tokens, 1536, 16]`; ahora es una.

| Tokens por segundo | Antes | Con el kernel |
|---|---|---|
| Leer 512 | 21,6 (1068 MiB) | 445 (312 MiB) |
| Escribir 32 | 33,5 | 43 |

La comparación con llama.cpp está en [CPU con AVX-512 sin VBMI](#cpu-con-avx-512-sin-vbmi). La que había aquí era con el paquete de Python, compilado sin AVX-512, y no era justa.

Los logits tras 109 tokens se separan de los de llama.cpp en 0,0002 como mucho, de 44,8. Al escribir, más de la mitad del tiempo son los productos con una sola fila. En GPU sigue compuesto, sin medir.

### CPU con AVX-512 sin VBMI

31 de diciembre de 2026. Xeon Cascade Lake a 2,8 GHz, 4 hilos, 256 tokens de prompt y 24 escritos. llama.cpp compilado en la misma máquina (`-march=native`), `llama-bench`. Medianas de 3 a 6 pasadas, alternando los dos programas; la máquina es virtual y con ruido (hasta un 20 % entre pasadas).

| Tokens por segundo | Leer: inferllm-rs | Leer: llama.cpp | Escribir: inferllm-rs | Escribir: llama.cpp |
|---|---:|---:|---:|---:|
| Qwen3 0.6B `Q8_0` | 257 | 123 | 41,3 | 33,4 |
| DeepSeek Coder 1.3B `Q8_0` | 144 | 51 | 22,8 | 17,1 |
| Falcon3 1B `Q4_K_M` | 155 | 96 | 26,8 | 21,5 |
| SmolLM2 135M `Q8_0` | 730 | 453 | 110 | 107 |
| SmolLM2 135M `Q4_K_M` | 798 | 440 | 109 | 104 |
| Mamba 130M `f16` | 410 | 243 | 60,5 | **68** |

Antes de los productos nuevos de forja, escribir iba de 0,5 a 0,8 veces llama.cpp en todos. Las dos filas de SmolLM2 al escribir están dentro del ruido.

Mamba se midió en otra tanda, tras quitar copias alrededor de sus productos: al escribir pasó de 0,71 a 0,89 veces llama.cpp. Es el único caso en que se pierde. Unos dos tercios de cada token son leer los pesos, a unos 23 GB/s, cerca del límite de esta memoria.

### Un modelo que no cabe en la RAM

31 de diciembre de 2026. DeepSeek Coder 1.3B `Q8_0` (1,33 GiB) con la memoria limitada por un `cgroup`, disco de unos 0,5 GB/s, archivo fuera de la caché al empezar. Una pasada de cada uno.

| Límite | inferllm-rs antes | Ahora | llama.cpp |
|---|---:|---:|---:|
| 1100 MiB | 0,3 | 0,6 | 0,1 |
| 800 MiB | | 0,4 | 0,4 |

Tokens por segundo al escribir. El texto es el mismo que con memoria de sobra. Con 1100 MiB se releen 13 de 24 capas por token (0,7 GiB), y manda el disco. Una sola medida corta, así que las diferencias pequeñas no significan nada.

### Caché en 8 bits

31 de diciembre de 2026, el mismo procesador de 4 núcleos, solo CPU. Tokens por segundo al escribir 24 tras unos 2.000: medianas de 2 a 4 rondas alternadas, con bastante ruido. llama.cpp con `-ctk`, `-ctv` y `-fa on`. En Falcon3, inferllm-rs parte de 2.294 tokens y llama.cpp de 2.066.

| Modelo | Caché | inferllm-rs | llama.cpp | Perplejidad en inferllm-rs |
|---|---|---:|---:|---:|
| Qwen3-0.6B `Q8_0` | `f32` | 15,0 | | 24,79 |
| | `f16` | 18,4 | 10,2 | 24,80 |
| | `q8_0` | 21,7 | 11,3 | 24,88 |
| Falcon3-1B `Q4_K_M` | `f32` | 12,3 | | 20,12 |
| | `f16` | 16,1 | 13,8 | 20,11 |
| | `q8_0` | 15,4 | 12,5 | 20,08 |
| SmolLM2-135M `Q8_0` | `f32` | | | 28,89 |
| | `f16` | | | 28,82 |
| | `q8_0` | | | 28,90 |

- **Memoria** por token de Qwen3-0.6B: 224 KiB en `f32`, 112 en `f16` y 59,5 en `q8_0`.
- **Perplejidad:** 12 trozos de 512 tokens de la documentación de forja, con un error de 1,2 a 1,7. No se distinguen. El texto greedy sí puede cambiar.
- **Por qué va más rápido:** con textos largos manda leer la caché de la memoria, y abrirla cuesta menos que traer cuatro veces más bytes.
- **`f16`** iba antes a unos 10,5 en Qwen3: abría 8 números cada vez, no 16.
- **Sin medir:** GPU, y procesadores sin AVX-512.

### Caché en 4 bits: descartada

1 de enero de 2027, prototipo en CPU que no está en el código. Perplejidad con 6 trozos de 512 tokens del mismo texto:

| Claves | Valores | Bytes frente a `q8_0` | Qwen3-0.6B | Falcon3-1B | SmolLM2-135M |
|---|---|---:|---:|---:|---:|
| `f32` | `f32` | | 24,78 | 15,77 | 25,82 |
| `q8_0` | `q8_0` | 1 | 24,81 | 15,78 | |
| `q8_0` | `q4_0` | 0,76 | 24,97 | 15,79 | 25,96 |
| `q5_0` | `q5_0` | 0,65 | 30,22 | 15,74 | |
| `q4_1` | `q4_1` | 0,59 | **373,54** | 15,90 | |
| `q4_0` | `q4_0` | 0,53 | **122,40** | 15,78 | |
| `q4_0`, giradas | `q4_0` | 0,53 | **104,53** | 16,05 | 26,39 |

- **Fallan las claves, no los valores.** En Qwen3, con solo las claves en `q4_0` sale 120,68, y con solo los valores, 24,96.
- **Giradas:** claves por una matriz de Hadamard, que no cambia los productos con las consultas giradas igual y reparte los valores grandes. No basta.
- **SmolLM2 con 15 trozos:** `f32` 26,03, `q8_0` 26,04, `q5_0` 26,52, `q4_1` 27,18, `iq4_nl` 27,42 y `q4_0` 28,90.
- **Claves en `q8_0` y valores en `q4_0`** es lo único que aguanta en los tres. Ahorra un 24 % sobre `q8_0`, y pide dos tipos en la misma caché en todos los kernels de atención.
- **Sin contrastar** con llama.cpp.

### Salida con formato: máscara por estado

30 de diciembre de 2026, RTX 5070 Laptop, Dory 2.0 `q8_0`, `--loops 1`, vocabulario de 131.072 tokens, temperatura 0. Una petición cada vez, sin repetir rondas.

| | Antes | Ahora |
|---|---:|---:|
| 4 tokens con `json_object` | 18,4 a 25,9 s | 0,12 s |
| 200 tokens con `json_schema` | sin respuesta | 3,99 s |
| 200 tokens libres | | 3,87 s |
| Máscara dentro de una cadena, solo CPU | 8,6 a 11,7 s | 11,6 ms la peor, la primera vez; luego está guardada |

- **Las máscaras son las mismas:** ninguna diferencia con las de antes en 1 de cada 37 tokens del vocabulario, cada 6 bytes de un texto, con `json_object` y con un esquema.
- **Las cadenas largas salían mal:** a partir de unos 120 a 130 caracteres la gramática se quedaba sin salida, y entonces se muestreaba sin ella. Ahora no crece con el texto, y quedarse sin salida es un error.

## Qwen2-MoE y Qwen3-MoE

30 de diciembre de 2026, en la CPU de una máquina virtual con 4 hilos.

- **Mismos logits:** dos modelos pequeños de 6 expertos, 3 por token, contra `transformers` en `f64`, desde el directorio y desde un GGUF. Convertidos con el script de llama.cpp, la diferencia máxima es 6,5e-6 aquí y 7,3e-6 en llama.cpp.
- **Dos fallos corregidos:** los GGUF `qwen2moe` y `qwen3moe` se rechazaban. Y si el archivo no decía si los pesos de los expertos elegidos suman 1, se escalaban siempre; Qwen2-MoE no lo hace.
- **Velocidad:** las salidas de los expertos se juntan de una vez. Con 64 expertos del tamaño de los de Qwen3-30B-A3B en `Q8_0`, 2 capas y 512 tokens de prompt, de 2109 y 2329 tokens/s a 2662 y 2575 (dos pasadas alternas). Al generar de uno en uno no cambia: la diferencia es menor que el ruido.

### Expertos en el tipo del archivo

1 de enero de 2027, el mismo procesador de 4 hilos. Qwen3-0.6B-MoE `Q4_K_M` (32 expertos, 392 MiB), prompt de 370 tokens y 48 generados, dos rondas alternadas.

| | Carga | Memoria propia | Prompt, tokens/s | Generar, tokens/s |
|---|---:|---:|---:|---:|
| Antes | 12,4 s | 1.675 MiB | 178 | 13,6 |
| Ahora | 0,0 s | 670 MiB | 162 | 24,2 |
| llama.cpp | | | 227 | 54,9 |

- **El fallo:** los GGUF con los expertos de una capa en un solo tensor, que son los habituales, los abrían a `f32` al cargar. Ya no estaban en el archivo, así que tampoco se podían leer del disco.
- **Perplejidad** con 12 trozos: 44,06 antes y 43,90 ahora, con un error de 2,7.
- **llama.cpp seguía por delante** en este modelo, 2,3 veces al generar: ver [Expertos a la vez](#expertos-a-la-vez).

Sin probar: una GPU real. Con Vulkan por software y los expertos en la CPU, el texto es el mismo con `--no-op-offload` y sin ella.

## Expertos a la vez

1 de enero de 2027. El mismo modelo y procesador, 64 tokens generados, tres rondas alternadas, en tokens/s. El prompt es de 370 tokens, dos rondas.

| | 1 hilo | 4 hilos | Prompt, ms |
|---|---:|---:|---:|
| Antes | 17,5 a 18,3 | 24,4 a 25,0 | 1.608 y 1.883 |
| Ahora | 17,0 a 17,9 | 46,7 a 51,0 | 1.313 y 1.346 |
| llama.cpp | 18,2 a 19,6 | 53,1 a 64,1 | sin medir aquí |

- **La causa:** cada producto de un experto dura unos 3 µs, y se repartía entre los hilos uno a uno. Ahora cada hilo calcula expertos enteros (`forja::Device::at_once`).
- **Mismo texto**, byte a byte, en 200 tokens.
- **Falta un 20 %** hasta llama.cpp con 4 hilos. Con uno, casi todo el tiempo son ya los productos.
- **Cuándo se usa:** si ningún experto tiene más trabajo que lo que toca a cada hilo. Con más hilos que expertos por token se sigue repartiendo cada producto.

Sin probar: modelos de expertos grandes y más de 4 hilos.

## Expertos que no caben en la RAM

1 de enero de 2027. El mismo Qwen3-0.6B-MoE `Q4_K_M` (392 MiB, de cada capa usa 16 de 32 expertos por token), 4 hilos, memoria limitada con un `cgroup` y el archivo fuera de la caché. 32 tokens generados, en tokens/s; entre paréntesis, MiB leídos del disco.

| Límite, MiB | Antes | Ahora | llama.cpp |
|---:|---:|---:|---:|
| 350 | 1,0 (12.108) | 3,1 a 3,4 (3.450) | 1,9 a 2,0 (8.025) |
| 400 | 1,0 (12.106) | 4,1 a 4,5 (2.790) | 1,9 a 2,1 (7.450) |
| 450 | 0,9 a 1,7 (5.787 a 12.109) | 5,8 a 5,9 (1.860) | 2,0 a 2,1 (7.130) |
| 490 | 7,4 a 10,9 (681 a 1.062) | 9,2 a 9,8 (1.080) | 6,4 a 26,7 (708 a 2.258) |
| 600, cabe todo | 24,4 a 25,4 (397) | 24,0 a 24,7 (394) | sin medir |

- **Qué cambia:** se quedan en la RAM los expertos más usados, los demás se piden al disco en cuanto se sabe cuáles tocan y se sueltan al acabar. Antes el sistema echaba los usados hace más tiempo, que son los siguientes de la pasada.
- **El texto es el mismo**, byte a byte, con límite y sin él.
- **Cuando casi cabe todo** (490 MiB) no se gana nada, y llama.cpp llegó a ser más rápido en una de dos rondas.
- **Los prompts largos no ganan:** usan casi todos los expertos una sola vez. Con 850 MiB y 370 tokens, 3,0 s antes y ahora.

Las filas de 350 y 450 MiB son de una versión anterior al último ajuste, que solo afecta cuando cabe todo. Sin probar: un modelo de muchos GiB, otros discos, Windows y macOS.

## Un archivo por arquitectura

31-12-2026. El cambio de la [fase 1](PLAN.md#fase-1-un-archivo-por-arquitectura) no cambia ningún resultado:

- **Antes contra después, bit a bit, en CPU y en CUDA:** los mismos logits en modelos al azar de las 13 arquitecturas, desde el directorio de Hugging Face y desde su copia en GGUF, de una vez y por partes. También los mismos metadatos, ajustes y mensajes de error con unas 60 variantes de `config.json` en 20 tipos de modelo y 30 de las claves de GGUF en 16 nombres. La única diferencia: un archivo de Dory con dos fallos a la vez avisa antes del otro.
- **Contra transformers 5.27.1 en `f64`:** `llama`, `mistral3`, `qwen2`, `qwen3`, `gemma`, `gemma2` y `gemma3` tienen ahora modelo pequeño (`scripts/gen_small_models.py`), como las demás. Diferencia máxima `< 1e-4` en CPU, CUDA, OpenCL y Vulkan. El de `gemma2` tiene ventana y topes; el de `gemma3`, dos juegos de posiciones; el de `mistral3`, YaRN y consultas que crecen.
- **Tensores que nadie lee:** cinco modelos reales en GGUF (tres Qwen2, S1-mini y Dory 2.0 4B) se abren sin falsas alarmas.

Velocidad con Qwen2.5-0.5B-Instruct `Q8_0`, alternando los dos programas, en tokens/s:

| | Antes | Después |
|---|---:|---:|
| CUDA (RTX 5070 Laptop), leer 512, media de 15 | 23.439 | 23.815 |
| CUDA, escribir 128, media de 15 | 245,7 | 247,6 |
| CPU, leer 128, media de 4 | 555 | 590 |
| CPU, escribir 32, media de 4 | 50,9 | 52,1 |

Las diferencias son menores que las que hay entre dos rondas del mismo programa.

## Modelos publicados de las arquitecturas nuevas

1 de enero de 2027, en CPU. Dos prompts («The capital of France is» y el principio de una función de Python), 24 tokens en greedy, contra llama.cpp.

| Modelo | Textos iguales | Diferencia |
|---|---|---|
| ERNIE 4.5 0.3B `Q8_0` | 2 de 2 | |
| OLMo 2 1B Instruct `Q4_K_M` | 2 de 2 | |
| Granite 4.0 350M `Q8_0` | 2 de 2 | |
| StableLM 2 1.6B Chat `Q4_K_M` | 1 de 2 | Dos candidatos a 0,5; con los pesos en `f32` se elige el de llama.cpp |
| Granite 3.0 1B-A400M Instruct `Q4_K_M`, con expertos | 1 de 2 | El redondeo, como mucho el de llama.cpp: tabla de abajo |
| DeepSeek V2 Lite Chat `Q2_K` (16B) | 0 de 2 | El redondeo: explicado abajo |
| Pythia 160M `Q8_0` | 0 de 2 | En el segundo, los dos primeros candidatos están a 0,007. Con los pesos originales, 2 de 2 iguales a transformers |

- **Dos fallos corregidos:** Granite 4.0 escribe las cabezas de claves de cada capa en una lista, y aquí se tomaba otro número y el programa caía. Los GGUF de StableLM 2 dicen que van en paralelo y no es así: no se abrían.
- **Redondeo en CPU,** diferencia de log-probabilidad con los mismos pesos en `f32`, de los 10 primeros candidatos en 53 posiciones:

| Modelo `Q4_K_M` | inferllm-rs: media y p99 | llama.cpp: media y p99 |
|---|---|---|
| StableLM 2 1.6B | 0,135 y 0,54 | 0,139 y 0,57 |
| OLMo 2 1B | 0,108 y 0,44 | 0,110 y 0,48 |
| Falcon3 1B | 0,109 y 0,42 | 0,110 y 0,38 |
| Granite 3.0 1B-A400M | 0,149 y 0,58 | 0,167 y 0,70 |
| SmolLM2 135M | 0,109 y 0,39 | 0,112 y 0,45 |

- **DeepSeek V2 Lite** en `f32` no cabe en esta máquina. Entre inferllm-rs y llama.cpp hay 0,52 a 0,54 de media, y 0,43 entre llama.cpp leyendo los tokens juntos y llama.cpp leyéndolos de uno en uno: con 2 bits, el modelo cambia mucho con cualquier redondeo.

- **Mamba 2 130M** (`AntonV/mamba2-130m-hf`) en `f32`, contra transformers en `f64`: 0,00004 como mucho entre los 10 primeros candidatos de 53 posiciones.
- **Falcon-H1 Tiny 90M Instruct:** con el directorio original, 0,00001 como mucho contra transformers en `f64`. Con su GGUF en `BF16` tampoco se separa (menos de 0,0001) de transformers con esos mismos pesos; llama.cpp, 0,027 de media y 0,15 como mucho, y hasta 0,22 con su caché en `f16`. De ahí sale la diferencia de hasta 0,83 entre los dos programas que se vio en un texto.
- **Jamba, RWKV 7 y Granite 4 H:** [en ARQUITECTURAS.md](ARQUITECTURAS.md#lista).

### Gemma 4

1-1-2027, en CPU (4 hilos), con GGUF de Unsloth. **No se ha probado en una GPU de verdad.**

- **Tokenizador:** los mismos tokens que `tokenizers` en 17.683 textos, desde el directorio.
- **Modelos pequeños al azar** (con capas que comparten caché, denso y con expertos): los logits de transformers, también en varios textos a la vez, por partes, con los expertos en la CPU y pasados por `convert`.
- **E2B entero, en `Q4_0`,** contra llama.cpp:

| | Aquí | llama.cpp |
|---|---|---|
| Perplejidad (4 trozos de 1024 tokens, más largos que la ventana de 512) | 49,03 | 49,23 |
| Leer 512 tokens | 491 a 504 tokens/s | 276 a 298 tokens/s |
| Escribir 64 tokens | 12,9 a 13,5 tokens/s | 12,9 a 13,2 tokens/s |

- **Diferencia en las probabilidades:** en `Q4_0`, 0,86 como mucho, en logaritmo. Con los mismos pesos pasados a `f16`, 0,06, y los mismos 10 primeros tokens en 5 textos de 5: es el cálculo en 8 bits.
- **Las 6 primeras capas de 26B** (con expertos, `UD-Q4_K_M`): 0,01 como mucho, y la misma pérdida media en 1.022 tokens, 35,79 contra 35,81. **Las de 31B** (`Q4_0`): 0,004 como mucho.
- **Servidor, con E2B:** llama a una herramienta y piensa con `enable_thinking`.

Sin probar: E4B, y 26B y 31B enteros.

### Qwen3.5 (`qwen35` y `qwen35moe`)

Contra llama.cpp en la misma CPU, de 4 núcleos, con las cachés en `f32`:

| Modelo | Comparación | inferllm-rs | llama.cpp |
|---|---|---|---|
| Qwen3.5-4B `Q8_0`, entero | Perplejidad, 1022 tokens | 8,017 | 8,016 |
| Qwen3.5-4B `Q4_K_M`, entero | Perplejidad, 1022 tokens | 8,162 | 8,190 |
| Qwen3.5-4B `Q4_K_M`, entero | Lectura, tokens/s | 102–104 | 67–69 |
| Qwen3.5-4B `Q4_K_M`, entero | Escritura, tokens/s | 7,9–8,1 | 7,3–7,4 |

- **Qwen3.5-35B-A3B `Q4_K_M`, sus 5 primeras capas:** el mismo primer token en 5 textos, y una diferencia máxima de 0,17 en el logaritmo de la probabilidad de los 10 primeros, con una desviación de los logits de 1,5. Así cortado no predice texto: su perplejidad, unos 90 000 en los dos programas, no dice nada.
- **Modelos pequeños al azar,** con 2 y 3 cabezas de valores por clave: los logits de `transformers` desde un directorio, y los de llama.cpp con el GGUF que escribe `convert` (diferencia máxima de 1e-4 en un rango de 38; estos, con claves y valores del mismo tamaño, porque llama.cpp no abre los otros). Un adaptador de PEFT sobre esas cabezas, también como PEFT.
- **Tokenizador de 35B-A3B:** el de Hugging Face, sin diferencias.
- **Sin probar:** 35B-A3B entero, su directorio publicado, y una GPU real.

### Qwen4 (`qwen4exp`)

2-1-2027, Qwen4-35B-A3B `UD-Q4_K_M` entero (36 GiB), en una CPU de 20 hilos y una RTX 5060 Ti de 16 GB. llama.cpp, en la misma CPU con las cachés en `f32`.

| Perplejidad | CPU | RTX 5060 Ti + CPU | llama.cpp, CPU |
|---|---|---|---|
| 2 trozos de 1024 tokens | 5,293 | sin medir | 5,267 |
| 3 trozos de 4096, donde ya elige tokens | 5,916 | 5,942 (12 bloques en la GPU) | 5,906 |

| Tokens/s, 8 hilos | Aquí | llama.cpp |
|---|---|---|
| CPU, leer 512 | 115 | 65 |
| CPU, generar 32 | 14,8 | 13,6 |

| Generar, tokens/s (una vez) | CPU, 8 hilos | RTX 5060 Ti + CPU |
|---|---|---|
| Tras 1088 tokens | 14,0 | 42,8 |
| Tras 4134 | 11,0 | 39,8 |
| Tras 17 858 | sin medir: no acabó en 5 minutos | 39,3 |

- **Leer 17 858 tokens** tarda 48 s con la GPU: crece con el cuadrado del texto.
- **Modelos pequeños** (`small-qwen4`, `small-qwen4moe`) contra transformers en `f64`, a menos de 1e-4, también token a token y por partes, en CPU, CUDA, Vulkan y OpenCL. El GGUF de `convert` del denso, en llama.cpp: 7e-6 en un rango de 2.
- **Tokenizador** del GGUF: los mismos tokens que `tokenizers` en 18 textos.
- **Sin probar:** el directorio publicado, un denso publicado, un adaptador, HIP y Metal.

### LFM2 (`lfm2` y `lfm2moe`)

- **Modelos pequeños** contra transformers en `f64` (`small-lfm2`, `small-lfm2moe`), en CPU y Vulkan por software, y el GGUF de `convert` contra llama.cpp: 1,6e-5 como mucho en logits que llegan a 35.
- **LFM2.5-350M `F16`, entero:** los 10 primeros tokens de 5 textos, a 1,2e-5 de llama.cpp en el logaritmo de la probabilidad. Su directorio y el de LFM2-350M dan lo mismo que sus GGUF, a 1e-5.
- **LFM2-8B-A1B `F16`, sus 5 primeras capas** (3 con expertos): 3,8e-6 con llama.cpp.
- **Cuantizados `Q4_K_M`:** los dos redondean también las entradas de cada producto, y un redondeo distinto basta para separarlos; no se ha buscado otra causa. En LFM2.5-1.2B la diferencia llega a 0,78 en tokens improbables; en LFM2-8B-A1B, a 1,7, y en uno de los 5 textos cambia el primer token.

| Perplejidad, 4 fragmentos de 1024 tokens | Aquí | llama.cpp |
|---|---|---|
| LFM2.5-350M `F16` | 132,618 | 132,619 |
| LFM2.5-1.2B-Instruct `Q4_K_M` | 17,420 | 17,419 |
| LFM2-8B-A1B `Q4_K_M` | 20,37 | 20,74 |

| Tokens/s en CPU, 4 hilos de un Xeon a 2,1 GHz con AMX (dos veces) | Prompt, aquí | Prompt, llama.cpp | Generar, aquí | Generar, llama.cpp |
|---|---|---|---|---|
| LFM2.5-1.2B-Instruct `Q4_K_M` | 359 y 362 | 220 y 219 | 48,2 y 49,1 | 30,4 y 28,0 |
| LFM2-8B-A1B `Q4_K_M` | 179 y 187 | 108 y 104 | 34,5 y 34,2 | 23,5 y 24,4 |

**Generar iba a 31 y 24,6** hasta el 2-1-2027: los pesos cuantizados llegaban tarde de la memoria. Ahora forja los pide 2 KiB antes, también en los procesadores con VBMI y GFNI. El texto no cambia. Vale para cualquier modelo cuantizado que no quepa en la caché: LFM2-350M en `Q8_0` pasa de 64 a 85.

- **Adaptador:** LFM2.5-1.2B-Instruct-smoltalk-LoRA, que cambia también las matrices de las convoluciones, da lo mismo que PEFT, a 1e-5.
- **Tokenizador:** igual que el de Hugging Face en LFM2-350M, LFM2-8B-A1B, LFM2.5-350M, LFM2.5-1.2B y LFM2.5-2.6B.
- **Herramientas:** LFM2.5-1.2B-Instruct y LFM2-8B-A1B llaman a una en el servidor y se lee. Las llamadas de turnos anteriores se escriben como con la plantilla nueva de Liquid AI en Jinja2, también con la del GGUF de 1.2B, que las olvida.
- **Sin probar:** una GPU real, y 24B-A2B, 2.6B y 230M enteros.

### LFM3 (`lfm3`)

2-1-2027, LFM3-1.7B en CPU.

- **`F16` contra llama.cpp:** los 10 primeros tokens de 5 textos cortos y de uno cortado en 17 sitios, de 100 a 1000 tokens (la ventana es de 256), a 4,2e-5 como mucho en el logaritmo de la probabilidad.
- **Su directorio** da lo mismo que su GGUF, el que escribe `convert` y, a 4e-5, transformers.
- **`BF16`:** llama.cpp se separa hasta 0,09, porque redondea también las entradas de cada producto. Aquí se calcula en `f32`.
- **Modelo pequeño** contra transformers en `f64` (`small-lfm3`), en CPU y Vulkan por software.
- **Velocidad,** en la misma máquina que LFM2. Con 4 secuencias a la vez, genera 71 en total:

| `Q4_K_M` | Aquí | llama.cpp |
|---|---|---|
| Prompt, tokens/s (dos veces) | 258 y 257 | 154 y 146 |
| Generar, tokens/s (dos veces) | 28,5 y 28,4 | 19,6 y 19,8 |
| Perplejidad `F16`, 4 fragmentos de 1024 | 17,020 | 17,020 |
| Perplejidad `Q4_K_M` | 19,31 | 19,23 |

- **Tokenizador:** LFM3, LFM2.5-2.6B, LFM2.5-8B-A1B y LFM2.5-VL-3B toman entera una palabra que está en el vocabulario, y los demás LFM2 no. Sus GGUF dicen `lfm2` en los dos casos, así que aquí se distinguen por el tamaño del vocabulario. Hasta ese día los GGUF de los primeros partían mal algunas palabras, como `|---|---|`.
- **Servidor:** piensa, responde, llama a una herramienta y usa el resultado. Una conversación con herramientas se escribe como con su plantilla en Jinja2.
- **Sin probar:** una GPU real, un adaptador, y los de imagen, audio y Omni publicados.

### Qwen3-Next (`qwen3next`)

- **Qwen3-Next-80B-A3B-Instruct `Q2_K`, sus 5 primeras capas,** contra llama.cpp en CPU: el mismo primer token en 4 de 5 textos. En el otro, los dos primeros están a 0,05 y a 0,16 entre sí, y cambian de orden. La diferencia máxima en el logaritmo de la probabilidad de los 10 primeros es de 0,20, con una desviación de los logits de 1,2 a 1,5. Perplejidad, 511 tokens: 15 853 contra 15 909; así cortado no predice texto.
- **Modelo pequeño al azar:** los logits de `transformers` desde un directorio, también con un adaptador de PEFT, y los de llama.cpp con el GGUF que escribe `convert` (diferencia máxima de 9e-6 en un rango de 4).
- **Tokenizador:** el de Hugging Face, sin diferencias.
- **Sin probar:** el modelo entero, su directorio publicado, su velocidad y una GPU real.

### North Mini Code (`cohere2moe`)

1-1-2027, en CPU. El modelo entero no cabe en esta máquina.

- **Tokenizador:** los mismos tokens que `tokenizers` en 17.683 textos, desde el directorio y desde el GGUF que escribe `convert`.
- **llama.cpp corta mal los números pegados a una palabra,** como `1000ms`: da `1`, `000`, y el original `100`, `0`. Le pasa en 1.216 de 8.006 textos.
- **Capas de un GGUF publicado** (`UD-Q4_K_M` de Unsloth): con las dos primeras pasadas a `f32`, las probabilidades son las de llama.cpp a 6e-6, en logaritmo. Con las cinco primeras como vienen, 0,36 como mucho y el mismo token en 5 textos de 5.

Sin probar: un modelo publicado de las otras arquitecturas (V3, R1 y gpt-oss entre ellas), y textos largos.

## Embeddings y rerank

1-1-2027, en CPU y con los pesos en `f32`. Siete textos en varios idiomas, uno a uno en la referencia y juntos aquí. **En GPU no se han probado los modelos publicados;** los pequeños, en `gpu:0` con Vulkan por software (llvmpipe).

Contra transformers 5.27.1 en `f32`, con `scripts/compare_embeddings.py`. Diferencia máxima en un valor del vector, o en la puntuación:

| Modelo | Da | Diferencia |
|---|---|---:|
| all-MiniLM-L6-v2 | vector, `mean` | 1,2e-7 |
| multilingual-e5-small | vector, `mean` | 1,0e-7 |
| nomic-embed-text-v1.5 | vector, `mean` | 1,2e-7 |
| gte-modernbert-base | vector, `cls` | 3,0e-7 |
| Qwen3-Embedding-0.6B | vector, `last` | 1,9e-7 |
| sentence-t5-base, con su `Dense`, hasta 359 tokens | vector, `mean` | 3,4e-8 |
| jina-embeddings-v3 (pesos del GGUF publicado), sin adaptador y con el de una tarea | vector, `mean` | 1,8e-7 |
| ms-marco-MiniLM-L6-v2 | puntuación | 2,8e-6 |
| stsb-roberta-base | puntuación | 4,8e-6 |
| stsb-distilroberta-base | puntuación | 1,4e-6 |
| bge-reranker-base | puntuación | 5,8e-6 |
| gte-reranker-modernbert-base | puntuación | 9,9e-6 |

Clasificadores, con cinco textos. Diferencia máxima en una probabilidad:

| Modelo | Clases | Contra transformers | Su GGUF de `convert`, en llama.cpp |
|---|---|---:|---:|
| nli-MiniLM2-L6-H768 (RoBERTa), con pares | 3 | 5,4e-7 | 8,0e-4, sin pares |
| toxic-bert | 6, varias a la vez | 4,2e-9 | 3,6e-4 |
| ModernFinBERT (ModernBERT) | 3 | 9,5e-8 | sin probar |

Contra el código que publican sus autores, en PyTorch y `f32`, con ocho textos:

| Modelo | Da | Diferencia |
|---|---|---:|
| NeoBERT, hasta 257 tokens | vector, `cls` | 3,0e-7 |
| nomic-embed-text-v2-moe, hasta 254 tokens | vector, `mean` | 1,3e-7 |

El SwiGLU de NeoBERT, que toma de `xformers`, está reescrito para la prueba.

Contra el ONNX que publica Jina, con ONNX Runtime:

| Modelo | Da | Diferencia |
|---|---|---:|
| jina-embeddings-v2-small-en, hasta 1022 tokens | vector, `mean` | 1,6e-7 |
| jina-embeddings-v2-base-en, hasta 1022 tokens | vector, `mean` | 1,2e-7 |
| jina-reranker-v1-tiny-en | puntuación | 1e-5 |

Contra llama.cpp, con GGUF publicados:

| Modelo | Resultado |
|---|---|
| bge-small-en-v1.5 `f16`, nomic-embed-text-v1.5 `f16` | Coseno de 0,999999 o más |
| nomic-embed-text-v2-moe `Q8_0` | Coseno de 0,9997 o más; 0,999995 o más con los pesos en `f32`. Con el modelo original, [menos](ARQUITECTURAS.md#nomic-v2) |
| embeddinggemma-300M `Q8_0` | Coseno de 0,9996 o más; 1,000000 con los mismos pesos pasados a `f32` |
| jina-embeddings-v2-base-code `f16` | Coseno de 1,000000 |
| jina-embeddings-v3 | Coseno de 0,99999 o más, y de 0,99995 o más con el adaptador de una tarea: llama.cpp usa la GELU aproximada |
| Qwen3-Embedding-0.6B `Q8_0` | Coseno de 0,9993 o más |
| Qwen3-Reranker-0.6B `Q8_0` | Misma probabilidad a 0,0005, y a 0,00005 con los pesos en `f32` |
| bge-reranker-v2-m3 `Q8_0` | Hasta 0,14 en la puntuación. Con los pesos en `f32`, 0,023, y 0,0016 si aquí se usa también la GELU aproximada |

Los GGUF que escribe `convert` de all-MiniLM-L6-v2, multilingual-e5-small, gte-modernbert-base y nomic-embed-text-v1.5 abren en llama.cpp y dan los mismos vectores: coseno de 0,999999 o más. El de NeoBERT, de 1,000000. Los de jina-embeddings-v2-small-en y v2-base-zh, de 0,999995 o más.

**Sin probar:** los pesos oficiales de jina-embeddings-v3, de v2-base-es, v2-base-de, v2-base-code y de reranker-v2, que estaban en un servidor inaccesible.

### T5

FLAN-T5 small, 1-1-2027, en CPU y `f32`, greedy:

- **Contra transformers 5.27.1:** el mismo texto en 3 prompts de 12, 17 y 252 tokens, desde el directorio y desde un GGUF publicado.
- **Seis prompts a la vez en `serve`** dan el mismo texto que cada uno solo.
- **El GGUF que escribe `convert`** abre en llama.cpp, que escribe lo mismo.
- **Sin medir:** la velocidad frente a llama.cpp y una GPU de verdad.

### Difusión de texto

1-1-2027, en CPU, contra llama.cpp y con GGUF publicados. Los logits son los de un texto de 23 tokens con seis huecos en medio:

| Modelo | Coseno por posición, el peor | Mismo token más probable |
|---|---:|---:|
| LLaDA-8B-Instruct `Q2_K` | 0,996 | 22 de 23 |
| Dream-v0-Instruct-7B `Q2_K` | 0,998 | 22 de 23 |
| LLaDA-MoE-7B-A1B-Instruct `IQ3_XXS` | 0,949 | 19 de 23 |

- **La diferencia es el cálculo en 8 bits,** que con tan pocos bits cambia mucho. Las dos primeras capas de LLaDA-MoE, con los mismos pesos pasados a `f32`, dan los mismos logits (menos de 1e-5). Cuantizadas, los dos programas se alejan lo mismo de esos: 0,41 de media.
- **Texto greedy:** «The capital of France is Paris, and the capital of Japan is» sigue con «Tokyo» en los dos programas y en los tres modelos. Una lista con los días de la semana sale bien en los dos, pero no igual.
- **Sin medir:** la velocidad frente a llama.cpp y una GPU de verdad.

### GGUF con expertos en llama.cpp

1-1-2027, en CPU. Los GGUF que escribe `convert` desde un directorio, abiertos en llama.cpp:

- **Modelos pequeños en `f32`:** los logits de llama.cpp son los de transformers, a 4e-5 como mucho, en `cohere2moe`, `deepseek2` (V2 y V3), `dots1`, `ernie4_5-moe`, `glm4moe`, `gpt-oss`, `granitehybrid`, `granitemoe`, `jamba`, `llada-moe`, Mixtral, `olmoe`, `qwen2moe`, `qwen3moe` y `rnd1`.
- **En `q8_0`, `q4_k` e `iq3_xxs`** (Mixtral y `qwen3moe`): los dos programas dan las mismas probabilidades a 0,003 como mucho, en logaritmo.
- **Jamba-tiny-dev,** con expertos sueltos en su directorio: el mismo texto en los dos programas en 4 prompts de 32 tokens, en `bf16`, `f16` y `q8_0`.
- **Lo que llama.cpp no admite:** `olmoe` y `dots1` con menos cabezas en `k` y `v` que en `q`, `ernie4_5-moe` con expertos en una de cada varias capas, y un `deepseek2` sin `q_lora_rank` que no tenga las capas de V2-Lite.

Los GGUF con expertos hechos con `convert` antes de esta fecha hay que escribirlos otra vez para abrirlos en llama.cpp. Aquí siguen funcionando.

## Dory 2.0 (`dory2`)

30 de diciembre de 2026. NVIDIA-Nemotron-Labs-Dory2.0-4B en BF16, contra el pull request 32766 de llama.cpp (commit 9873889, CPU), que es la única referencia que lee este archivo.

- **Modelo pequeño con pesos al azar** (`scripts/gen_small_dory.py`, `tests/small_models.rs`): menos de 1e-4 de diferencia en los logits con el grafo en `f64`, con 1 y 3 vueltas, en CPU y CUDA. llama.cpp, con cachés en `f32`, queda a 1,4e-4 en log-probabilidades de ese mismo grafo.
- **Modelo real**, 4 vueltas, tres prompts y 52 posiciones, diferencia entre las 10 log-probabilidades más altas (las mayores de -7):

| | Misma elección | Media | Peor |
|---|---|---|---|
| BF16 en CPU | 51 de 52 | 0,007 a 0,010 | 0,048 |
| `--quant q8_0` en CUDA | 51 de 52 | 0,019 a 0,032 | 0,127 |

El segundo prompt solo tiene 4 posiciones, todas seguras (diferencia 0), y no entra en las medias. No se ha comprobado de dónde sale la diferencia en BF16.

**Con los kernels propios** (`crates/inferllm-model/src/dory/kernels.c` y WGSL), 30 de diciembre de 2026, `Q8_0`, 15 prompts de 5 a 690 tokens y 48 tokens greedy por prompt, contra `llama-server` en CUDA con cachés en `f32`:

| | Textos iguales | Diferencia de log-probabilidad, mediana | p95 |
|---|---|---|---|
| inferllm-rs en CUDA y en Vulkan | 14 de 15 | 0,031 | 0,139 |
| llama.cpp con sus cachés por defecto | 12 de 15 | 0,029 | 0,130 |

El texto que cambia sale de dos candidatos a 0,04. CUDA y Vulkan dan los mismos 15 textos con kernels distintos.

**Velocidad** en una RTX 5070 Laptop de 8 GB enchufada (límite de 85 W), Windows, mismo archivo `Q8_0` (hecho con `llama-quantize`), 4 vueltas, `-p 512 -n 48 -r 2`, caché `f16` en los dos, por turnos, `llama-bench` del pull request 32766. Mediana de 3 rondas en CUDA y de 2 en Vulkan, en tokens por segundo, y entre paréntesis la proporción con llama.cpp:

| | Leer 512 | Generar |
|---|---|---|
| CUDA | 1512 (0,93) | 30,5 (1,03) |
| CUDA, `--dtype tf32` | **1902** (1,17) | **30,6** (1,03) |
| CUDA, llama.cpp | 1624 | 29,7 |
| Vulkan | 208 (2,0) | 28,6 (3,7) |
| Vulkan, `--dtype tf32` | **604** (5,8) | **28,9** (3,8) |
| Vulkan, llama.cpp | 104 | 7,7 |

Antes de los kernels propios, en CUDA la proporción era 0,34 al leer y 0,42 al generar. La diferencia al generar en CUDA es menor que la que hay entre rondas (de 27,2 a 29,9 en llama.cpp): es un empate. Con batería (55 W) salía 0,91 al leer y 0,99 al generar, sin `tf32`.

**`--dtype tf32`** está apagado por defecto. Redondea las activaciones al leer: en CUDA a 15 bits, con más de 64 tokens; en Vulkan a `f16`. No se nota en la calidad:

| | Exacto | `tf32` |
|---|---|---|
| Perplejidad en CUDA y en Vulkan, 40 trozos de 512 tokens de documentación en inglés (±0,38) | 13,6096 | 13,6098 |
| Textos iguales a los de llama.cpp, en CUDA | 14 de 15 | 14 de 15 |

- **Qué lo frenaba:** cada token eran unos 3800 lanzamientos, y en Windows cada uno le cuesta a la CPU entre 4 y 18 µs. Ahora son unos 970.
- **Leer en CUDA:** los productos de matrices son unos 310 de los 430 ms de kernels de un prompt. Usan 23 bits por activación, y llama.cpp redondea más. Es el [límite de los otros modelos](../../forja-rs/docs/TECHO-PROMPTS-CUDA.md), y lo que quita `tf32`.
- **Vulkan:** ese pull request no cambia su backend de Vulkan, y las 56 operaciones GDP de cada token caen a la CPU: el grafo se parte en 114 trozos (`GGML_SCHED_DEBUG=2`). La ventaja puede desaparecer cuando lo añadan.
- **BF16** carga en esa GPU, pero casi sin sitio para textos: con 100 tokens responde, y con 500 el servidor da un 500 `out of memory` tras 30 a 50 s y sigue en pie. Usa `--quant q8_0`.
- **Sin medir:** `q4_k` con estos kernels, HIP, y llama.cpp con 1 o 2 vueltas.

## Decisiones

`decide` contra [AnyJev](https://github.com/nokia-applied-research/AnyJev) 0.3.0 (L0, sin su corrección con otros estados), con Qwen3-0.6B desde su directorio, los dos en `f32` y en CPU: 7 estados por 7 preguntas (enero de 2027, torch 2.16.0 y transformers 5.27.1).

| Pregunta | Mayor diferencia de una probabilidad |
|---|---|
| `choice`, 2 opciones | 1,6e-5 |
| `choice`, 4 opciones, dos con descripción | 2,1e-6 |
| `choice`, 26 opciones | 9,1e-7 |
| `noul` | 8,8e-7 |
| `noul` con `criteria` | 6,6e-6 |
| `score`, 4 niveles | 1,0e-5 |
| `score`, 10 niveles (con letras) | 6,7e-6 |

Las 49 respuestas son las mismas. **Que coincidan no las hace buenas:** para «My order is three weeks late and nobody answers my emails. This is unacceptable!», los dos dicen que el cliente está enfadado con probabilidad 0,03, y el equipo es siempre `other`. Con 0,6B no da para más; con modelos mayores no se ha medido.

```sh
python scripts/compare_anyjev.py target/release/inferllm-rs Qwen3-0.6B/     # con torch, transformers y anyjev
```

## Cómo repetirlo

```sh
cargo build --release --examples
for m in Qwen3-0.6B-Q8_0 qwen2.5-0.5b-instruct-q8_0 Llama-3.2-1B-Instruct-Q8_0; do
  target/release/examples/widen $M/$m.gguf $M/${m%-*}-F32.gguf   # nombres de tests/models.rs
done
PYTHON=venv/bin/python scripts/compare_all.sh LLAMA_DIR target/release/inferllm-rs $M OUT cpu
python scripts/compare_llama.py LLAMA_DIR target/release/inferllm-rs MODEL-F32.gguf -n 64 "--llama-args=-fa off -ctk f32 -ctv f32 -c 4096"
python scripts/compare_llama.py LLAMA_DIR target/release/inferllm-rs $M/Qwen3-0.6B-F32.gguf -n 48 --device cuda:0 --long 380 \
  "--llama-args=-fa off -ctk f32 -ctv f32 -c 16384 --rope-scaling yarn --rope-scale 4 --yarn-orig-ctx 4096" \
  "--forja-args=--rope-scaling yarn --rope-scale 4 --rope-orig-ctx 4096"
PYTHON=venv/bin/python scripts/agreement_all.sh LLAMA_DIR target/release/inferllm-rs $M OUT 32
scripts/speed.sh LLAMA_DIR target/release/inferllm-rs $M/Qwen3-0.6B-Q8_0.gguf 5 128 "cpu cuda:0" "none CUDA0"
python scripts/bench.py LLAMA_DIR target/release/inferllm-rs $M/Qwen3-0.6B-Q8_0.gguf --devices cuda:0 cpu --rounds 5 --threads 4
python scripts/compare_server.py target/release/inferllm-rs $M/Qwen3-0.6B-F32.gguf --device cuda:0
python scripts/bench_server.py LLAMA_DIR target/release/inferllm-rs $M/Qwen3-0.6B-Q8_0.gguf --device cuda:0 --cache f16 --prompt 100
python scripts/bench_batch.py LLAMA_DIR target/release/inferllm-rs $M/Qwen3-0.6B-Q8_0.gguf --device cuda:0
INFERLLM_MODELS=$M cargo test --release -- --ignored     # 24 tokens de cada modelo f32
# Dory 2.0, con el llama-server del pull request 32766 (-dev none -fa off -ctk f32 -ctv f32 -c 4096) en el puerto 8081
python scripts/logprob_agreement.py target/release/inferllm-rs $M/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf http://127.0.0.1:8081
target/release/inferllm-rs bench -m $M/NVIDIA-Nemotron-Labs-Dory2.0-4B-Q8_0.gguf --device cuda:0 --cache f16 --loops 4 -p 512 -n 48 -r 2
cargo run --release --example profile -- $M/NVIDIA-Nemotron-Labs-Dory2.0-4B-Q8_0.gguf --device cuda:0 512 16    # tiempo por kernel
python scripts/build_ptx.py CARPETA_DE_NVRTC_12                                      # tras cambiar crates/inferllm-model/src/dory/kernels.c
# Cuantización. W: WikiText-2 raw (huggingface.co/datasets/ggml-org/ci); HF: Qwen/Qwen2.5-0.5B-Instruct
head -c 2000000 $W/wiki.train.raw > cal.txt
PYTHON=venv/bin/python scripts/quant_gguf.sh LLAMA_DIR target/release/inferllm-rs $M/Qwen3-0.6B-F32.gguf cal.txt $W/wiki.test.raw OUT
target/release/inferllm-rs gptq -m $HF -f cal.txt -o OUT/gptq --device cuda:0        # o awq
python scripts/quant_reference.py gptq $HF cal.txt OUT/gptqmodel                     # con gptqmodel
python scripts/quant_reference.py awq $HF cal.txt OUT/autoawq                        # con autoawq y transformers 4.51.3
python scripts/hf_perplexity.py OUT/gptq $W/wiki.test.raw 1000 transformers float16  # con gptqmodel y optimum
```

**Pasa siempre `-c` a llama.cpp.** Sin él reserva la caché de todo el contexto del modelo: con Ministral 3 (262.144 posiciones) y caché `f32` son unos 55 GB.

Los directorios de Hugging Face que piden los tests están en la cabecera de `tests/models.rs`. Para comparar con otros programas:

```sh
python scripts/compare_formats.py target/release/inferllm-rs Qwen3-0.6B/ Qwen3-0.6B-BF16.gguf --device cpu
python scripts/compare_transformers.py target/release/inferllm-rs Qwen3-0.6B-GPTQ-Int4/ --device cuda:0 --torch-device cuda:0
```

`compare_transformers.py` necesita `torch`, `transformers`, `accelerate`, `optimum`, `gptqmodel` y `bitsandbytes`. El otro venv, `numpy`, `gguf` y `regex`. Copia el binario antes de lanzar una comparación larga: si se recompila mientras corre, la comparación sigue con el binario nuevo.
