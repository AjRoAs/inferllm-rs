# forja-llm frente a llama.cpp

Diciembre de 2026. llama.cpp b13548 (binarios Vulkan y CUDA), CPU de la máquina de desarrollo (20 hilos), greedy, 128 tokens por prompt, los 12 prompts de `scripts/prompts.py` (inglés, español, japonés, código, números, espacios, marcas de chat, emojis).

Modelos: Qwen3-0.6B, Qwen2.5-0.5B-Instruct y Llama 3.2 1B Instruct, en `Q8_0` (los GGUF oficiales) y en `f32` (los mismos pesos pasados a `f32` con `examples/widen.rs`, que escribe con el escritor GGUF de forja; llama.cpp los carga).

## Texto greedy

| Pesos | Caché y atención de llama.cpp | forja-llm | Textos idénticos |
|---|---|---|---|
| `f32` | `f32`, flash attention off | `--cache f32` | **36 de 36** |
| `f32` | `f16`, flash attention off | `--cache f16` | 34 de 36 |
| `f32` | por defecto (`f16`, flash attention auto) | `--cache f16` | 34 de 36 |
| `Q8_0` | `f32`, flash attention off | `--cache f32` | 14 de 36 |

La tokenización del prompt coincide con `llama-tokenize` en los 36 casos de cada fila.

**Por qué `Q8_0` se separa.** Con pesos cuantizados, ggml y forja redondean también las activaciones a 8 bits antes de cada producto. Una diferencia de un ulp antes de redondear cambia un código, y eso basta para cambiar el token cuando dos candidatos están empatados. `forja-llm margin` mide la diferencia de logits en el primer token distinto: en los 22 casos va de 0,005 a 0,15, con un rango de logits de 25 a 41. Son empates, no errores. Las 2 diferencias con caché `f16` son empates aún más finos (0,0014 y 0,0022).

## Log-probabilidades con `Q8_0`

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

## Velocidad

Qwen3-0.6B `Q8_0`, 128 tokens, tokens por segundo al generar. Con la máquina cargada por otros procesos (carga 50-75): solo vale comparar dentro de una misma ronda.

| | forja-llm | llama.cpp |
|---|---|---|
| CPU, en reposo | 27 | 82 |
| CPU, cargada | 22-26 | 49-58 |
| CUDA (RTX 5060 Ti) | 89-99 | 395-427 |
| HIP (Radeon 880M) | 36-48 | no medido |

forja-llm va de 2 a 4 veces más lento. Cada capa son unas 70 operaciones pequeñas, cada token copia la caché entera y no hay atención fusionada. Pendiente en forja ([PENDIENTE.md](../../forja/docs/PENDIENTE.md)).

## Cómo repetirlo

```sh
cargo build --release --examples
for m in Qwen3-0.6B-Q8_0 qwen2.5-0.5b-instruct-q8_0 Llama-3.2-1B-Instruct-Q8_0; do
  target/release/examples/widen $M/$m.gguf $M/${m%-*}-F32.gguf   # nombres de tests/models.rs
done
PYTHON=venv/bin/python scripts/compare_all.sh LLAMA_DIR target/release/forja-llm $M OUT cpu
PYTHON=venv/bin/python scripts/agreement_all.sh LLAMA_DIR target/release/forja-llm $M OUT 32
scripts/speed.sh LLAMA_DIR target/release/forja-llm $M/Qwen3-0.6B-Q8_0.gguf 2 128 "cpu cuda:0" none
FORJA_LLM_MODELS=$M cargo test --release -- --ignored     # 24 tokens de cada modelo f32
```

El venv necesita `numpy`, `gguf` y `regex`. Copia el binario antes de lanzar una comparación larga: si se recompila mientras corre, la comparación sigue con el binario nuevo.
