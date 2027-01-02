# inferllm-rs frente a llama.cpp

A 1 de enero de 2027. La columna de llama.cpp sale de leer sus fuentes (las de llama-cpp-python 0.3.38) y de las medidas de [RESULTADOS.md](RESULTADOS.md). La de aquí, del código y sus tests. Lo de forja-rs, la biblioteca de debajo, está en [su comparativa](../../forja-rs/docs/COMPARATIVA.md).

- ✅ está, y comprobado
- 🟡 está a medias, o sin probar en un modelo publicado o en ese hardware
- ❌ no está

## Familias de modelos

✅ es un modelo publicado, comparado con llama.cpp o transformers. 🟡, solo un modelo pequeño con pesos al azar, comparado con transformers. **llama.cpp tiene todas estas** menos Dory 2.0. Solo texto: aquí no hay imagen ni sonido. La lista entera, con las que nadie ha empezado, está en [ARQUITECTURAS.md](ARQUITECTURAS.md#lista).

| Familia | Funciona | Falta ❌ |
|---|---|---|
| LLaMA y derivados (Falcon 3, SmolLM 2, DeepSeek Coder) | ✅ `llama` | LLaMA 4 |
| Mistral | ✅ Mistral, Ministral 3 · 🟡 Mixtral, Mistral Small 4 | Mistral Large 4 |
| Qwen | ✅ Qwen 2.5, Qwen 3, Qwen 3.5 (4B), Qwen 4 (35B-A3B) · 🟡 Qwen3-MoE (uno de 0,6B funciona, sin comparar su texto), Qwen2-MoE, Qwen 3.5 MoE (35B-A3B) y Qwen3-Next, estos dos solo con 5 capas | los de imagen |
| Gemma | ✅ 1, 2, 3 y 4 (E2B) · 🟡 Gemma 4 E4B, 26B (con expertos) y 31B | 3n |
| DeepSeek | ✅ V2 · 🟡 V3, R1 | V1, V3.2, V4 |
| OpenAI | 🟡 gpt-oss | GPT-2 |
| GLM | 🟡 GLM 4; GLM 4.5 a 4.7 (`glm4moe`) | GLM 5, ChatGLM |
| Phi | 🟡 Phi 2, Phi 3 (hasta 4K o 16K) | Phi 3 de 128K, Phi MoE |
| Cohere | 🟡 Command R, Command R7B (`cohere2`), `cohere2moe` | |
| AllenAI | ✅ OLMo 2 · 🟡 OLMo, OLMo 3, OLMoE | |
| IBM Granite | ✅ Granite 4, denso e híbrido (4 H), y Granite 3 con expertos · 🟡 Granite 3, Granite Swash | Granite Switch |
| Baidu ERNIE 4.5 | ✅ denso · 🟡 con expertos | |
| NVIDIA | ✅ Dory 2.0 (llama.cpp, en un pull request) · 🟡 Nemotron | Nemotron-H |
| LG EXAONE | 🟡 EXAONE 4, K-EXAONE | EXAONE 3 |
| Stability y EleutherAI | ✅ Pythia (`gptneox`), StableLM 2 | |
| Código | 🟡 StarCoder 2 | StarCoder 1, CodeShell, Refact |
| Otras densas | 🟡 SmolLM 3, Seed-OSS, Arcee, Hunyuan (Hy-MT2) | InternLM 2, Baichuan, Bloom, MPT, Orion... |
| Otros expertos | 🟡 dots.llm1, MiniMax M2, Hunyuan-A13B, Hy3, Mellum 2, Flint | MiniMax M3, Kimi, Grok, DBRX... |
| Recurrentes | ✅ Mamba, Mamba 2, RWKV 7 | RWKV 6, Kimi Linear |
| Híbridas | ✅ Falcon-H1, Jamba, LFM2 y LFM2.5 (350M, 1.2B y 8B-A1B), LFM3 (1.7B) | Plamo 2, Zaya |
| Encoders y embeddings | ✅ BERT, RoBERTa, XLM-R, ModernBERT, NeoBERT, Nomic Embed v1.5 y v2, EuroBERT, Jina v2 y v3, Sentence-T5, EmbeddingGemma, Qwen3-Embedding | |
| Lee un texto y escribe otro | ✅ T5 (FLAN-T5) | mT5 y MADLAD, sin probar |
| Difusión de texto | ✅ Dream, LLaDA, LLaDA-MoE, RND1, también en el servidor; en llama.cpp, solo un programa de ejemplo | Ver cada paso en pantalla (`--diffusion-visual`) |
| **Una que el programa no trae** | ✅ `--arch ARCHIVO.json`, sin recompilar; llama.cpp no lo tiene | |

## Archivos y cuantización

| | inferllm-rs | llama.cpp |
|---|---|---|
| GGUF | ✅ | ✅ |
| Directorio de Hugging Face sin convertir | ✅ | ❌ hay que convertirlo |
| GPTQ, AWQ, bitsandbytes de 4 bits, NVFP4, MXFP8 | ✅ tal cual; MXFP4 (gpt-oss), solo en GGUF | 🟡 su convertidor abre algunos |
| Cuantizar al cargar | ✅ `--quant`, con reglas por nombre | ❌ antes, con `llama-quantize` |
| Calibrar GPTQ y AWQ | ✅ | ❌ |
| Matriz de importancia, perplejidad | ✅ | ✅ |
| GGUF partido en varios archivos | ✅ | ✅ |

## Memoria y dispositivos

| | inferllm-rs | llama.cpp |
|---|---|---|
| CPU, CUDA | ✅ | ✅ |
| HIP, Vulkan | ✅ menos afinados | ✅ |
| Metal | 🟡 sin probar | ✅ |
| Repartir capas entre varias GPU y CPU | ✅ 🟡 con dos o más GPU | ✅ |
| Repartir midiendo la velocidad (`--device auto`) | ✅ | 🟡 `--fit` mira la memoria |
| Partir cada matriz entre GPU | ❌ | ✅ |
| Varias máquinas | ❌ | ✅ RPC |
| Expertos en la RAM y el resto en la GPU | ✅ | ✅ |
| Copias en la GPU de los expertos más usados | 🟡 `--moe-copies`, sin medir | ✅ `--moe-cache-mib` |
| La GPU lee prompts por las capas de la RAM | 🟡 sin medir en una GPU | ✅ |
| Capas que no caben en la RAM | ✅ las lee por adelantado | 🟡 lo deja al sistema |
| Expertos que no caben en la RAM | ✅ se quedan los más usados | 🟡 lo deja al sistema |
| Caché KV en 16 y 8 bits | ✅ CPU · 🟡 GPU | ✅ |
| Caché KV en 4 bits | ❌ [estropea Qwen 3](RESULTADOS.md#caché-en-4-bits-descartada) | ✅ |
| Conversaciones en espera en la RAM | ✅ | ✅ |
| Y en el disco, también tras reiniciar | ✅ `--cache-disk`, solo | 🟡 a mano, por hueco |

## Velocidad

Proporción frente a llama.cpp: más de 1, gana inferllm-rs. Son medidas de fechas y máquinas distintas; las condiciones, en [RESULTADOS.md](RESULTADOS.md).

| | Proporción |
|---|---|
| Escribir, CUDA, de 1 a 16 textos | **1,00 a 1,34** |
| Leer prompts, CUDA | 0,57 a 0,83; con `--dtype tf32`, 0,70 a 0,98 en un prototipo |
| Escribir, CPU con AVX-512 | **1,03 a 1,33**; Mamba, 0,89 |
| Leer prompts, CPU con AVX-512 | **1,6 a 2,8** |
| Servidor en Vulkan | 0,30 a 0,60 |
| Modelo de expertos pequeño, CPU, 4 hilos | 0,8 |
| El mismo, sin RAM para todos sus expertos (350 a 450 MiB) | **1,6 a 2,9** |

## Generación

| | inferllm-rs | llama.cpp |
|---|---|---|
| Muestreo: top-k, top-p, min-p, typical, XTC, DRY, mirostat, temperatura dinámica | ✅ | ✅ |
| `adaptive-p` | ❌ | ✅ |
| Gramáticas GBNF y esquemas JSON | ✅ | ✅ |
| Gramáticas que se activan con un texto o una expresión regular | ✅ | ✅ |
| Salida por lista de opciones o expresión regular, como vLLM | ✅ | 🟡 escribiéndolo en GBNF |
| Modelo borrador | ✅ | ✅ |
| Cuántos tokens adelantar, decidido por lo medido | ✅ 🟡 sin medir la ganancia | 🟡 número fijo, y corta por probabilidad |
| Adelantar con n-gramas | 🟡 1 variante | ✅ 5 variantes |
| MTP, EAGLE-3, DFlash, DSpark, LiLiCorr | ❌ | ✅ |
| LoRA al cargar, y su fuerza en cada petición | ✅ | ✅ |
| LoRA cargada y quitada en marcha | ✅ `--lora-dir` | ❌ |
| Textos con LoRA distinta en la misma pasada | ✅ salvo con expertos o capas prestadas a la GPU | ❌ |

## Servidor

| | inferllm-rs | llama.cpp |
|---|---|---|
| API de OpenAI: conversación, texto y Responses | ✅ | ✅ |
| API de Anthropic | ✅ | ✅ |
| API propia de llama.cpp | 🟡 falta guardar huecos y cambiar `/props` | ✅ |
| Lotes continuos, métricas, varios modelos, página web | ✅ | ✅ |
| Prompt largo que no frena a los demás, por tiempo medido | ✅ 🟡 sin medir en una GPU | 🟡 trozo de tamaño fijo |
| Herramientas y razonamiento: Qwen, GLM, DeepSeek, Kimi, MiniMax, Mistral, Gemma, LLaMA | ✅ contra sus plantillas | ✅ |
| Los de gpt-oss y Cohere (North, Command R7B) | 🟡 contra sus plantillas, sin el modelo | ✅ |
| Embeddings y rerank | ✅ | ✅ |
| Clasificadores de varias clases | ✅ `/classify`, con nombres y probabilidades | 🟡 `llama-embedding`, sin normalizar; en `/rerank`, solo la primera clase |
| Modelos de decisión (Lev, OpenJev, LFM2-D1...) | ❌ | ✅ |
| Decidir con un modelo normal | ✅ [`decide`](CLI.md#decidir), sin ruta en el servidor | ❌ |
| Imagen, sonido y voz | ❌ | ✅ |
| HTTPS, servidores MCP | ❌ | ✅ |
| Traducción sin conexión (OPUS-MT, MADLAD, Hy-MT2) | ✅ `translate` | ❌ |

## Tokenizadores

| | inferllm-rs | llama.cpp |
|---|---|---|
| BPE, con sus pre-tokenizadores | 🟡 79 y el de Gemma 4, faltan unos 21 | ✅ |
| SentencePiece | ✅ | ✅ |
| Unigram, WordPiece, RWKV | 🟡 ningún modelo los usa todavía | ✅ |
| PLaMo 2 y 3 | ❌ | ✅ |
| Plantillas de chat (Jinja) | ✅ como transformers | ✅ |
