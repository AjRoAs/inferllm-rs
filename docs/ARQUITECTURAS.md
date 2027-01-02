# Arquitecturas: un archivo cada una

Es la fase 1 del [plan](PLAN.md). **Hecho:** el registro, un archivo para cada una de las 73 de hoy, el error por tensores que nadie lee y el archivo externo (fase 1b). **Sin hacer:** las piezas que ninguna de esas 73 usa.

## ¿Se puede?

**Sí, si las piezas existen.** Entonces una arquitectura es un archivo de Rust que las combina, una línea en el registro y un modelo pequeño que genera un script. Si trae una pieza nueva, primero se escribe la pieza, una vez, y luego el archivo.

Lo que dicen los fuentes de llama.cpp:

- 15 arquitecturas reutilizan el grafo de otra tal cual: Mistral 4 es el de DeepSeek 2, y las cuatro variantes de BERT son el de BERT.
- Las oleadas 1, 2 y 3, 108 arquitecturas, salen de un solo esquema: normalizar, atender, sumar, normalizar, FFN o expertos, sumar.
- Las 18 de la oleada 8 no: cambian la suma residual, la caché o la atención.

Un archivo de llama.cpp tiene una mediana de 200 líneas porque repite el grafo entero. Aquí solo irían las diferencias.

## Diseño

```text
crates/inferllm-model/src/arch.rs         el descriptor y la lista de todas
crates/inferllm-model/src/arch/gemma2.rs  una arquitectura
```

El resto del motor no pregunta nunca de qué arquitectura es un modelo: lee los campos del descriptor, o lo que este puso en `Config`. Un descriptor (`Arch`) dice en qué se aparta de LLaMA:

| Parte | Campos |
|---|---|
| Nombres | `name`, el de GGUF; `hugging_face`, los `model_type`; `outer`, el del modelo que además lee imágenes |
| Desde GGUF | `build` hace el `Config`, casi siempre a partir de `Config::usual`; `interleaved`, cómo giran las posiciones, y `same_rows`, si en Hugging Face ya están en ese orden |
| Desde `config.json` | `defaults`, `activations`, `norm_eps`, `local_rope`, `partial_rope`, `query_growth`, `rope_base`, `windows` y `extra`; o `translate`, si no se parece a las demás |
| Tensores | `root`, `layer`, `alone` y `outside`, los nombres; `norm_offset`, `by_head` y `remap`, lo que GGUF guarda de otra forma |

`Config` es el plan del modelo: lo que cambia de una capa a otra (la ventana, la atención lineal, si giran las posiciones) ya es una lista con un valor por capa.

**Las piezas que faltan** se escriben con la primera arquitectura que las pida, en las fases 3, 6 y 7. Hoy hay los tres esquemas, las cuatro normas, FFN con compuerta o sin ella (todas las activaciones menos xIELU), escalas de entrada, de cada suma y de salida, expertos con softmax o sigmoide, atención GQA, MLA, delta, Mamba 1 y 2 (en lugar de la atención o a la vez), RWKV 7 y el grafo de Dory. Los expertos, solo con compuerta SiLU, o la de gpt-oss, que va acotada. Esta es la lista completa a la que se quiere llegar:

| Pieza | Variantes |
|---|---|
| Esquema | En serie, con normas antes, después o ambas; en paralelo, con una norma o dos |
| Mezclador | Atención, MLA, delta, Mamba 1 y 2, RWKV, KDA, convolución corta |
| Atención | GQA, ventana, RoPE total o parcial, ALiBi, norma de `q` y `k` por cabeza o de todas juntas, `qkv` en una matriz, compuerta, escala, tope, límite de `q`, `k` y `v`, capas sin posiciones, bias, causal o no |
| FFN | Con compuerta o sin ella; SiLU, GELU, GELU exacta, ReLU, ReLU², xIELU; expertos |
| Expertos | Softmax o sigmoide, con sesgo, normalizados o no, escala, compartidos, capas densas al principio |
| Norma | RMSNorm, LayerNorm con o sin bias, sin parámetros |

### Seis ejemplos

Caben sin campos especiales:

| | Esquema | Atención | FFN | Resto |
|---|---|---|---|---|
| `llama` | Serie, norma antes | GQA | Compuerta SiLU, o expertos | RMSNorm |
| `gemma2` | Serie, normas antes y después | Ventana en capas alternas, tope | Compuerta GELU | Escala de entrada, tope de salida |
| `lfm2`, `lfm2moe` | Serie | Convolución corta (3 tokens) entre dos compuertas; en una de cada 2 a 4 capas, atención con normas en `q` y `k` | Compuerta SiLU, o expertos con sigmoide y sesgo | La última norma se llama `token_embd_norm` |
| `lfm3` | Serie, normas antes y después | Convolución corta (7 tokens) entre dos compuertas; en una de cada 2 capas, atención con normas en `q` y `k` y una compuerta por cabeza, casi siempre con ventana | Compuerta SiLU | Dos RoPE, la global solo en media cabeza, como `gemma4` |
| `qwen35`, `qwen35moe`, `qwen3next` | Serie | Delta en 3 de cada 4 capas; las demás con compuerta | Compuerta SiLU, o expertos con uno compartido | Un nombre de tensor propio |
| `qwen4exp` | Varios estados en paralelo en vez de uno: cada bloque lee una mezcla y reparte lo que da (`hyper.rs`) | Delta en la mayoría de capas; las demás atienden solo a los grupos de tokens que elige un índice, y a los últimos (`sparse.rs`) | Como `qwen35` | Una capa lee una tabla con los últimos 2 y 3 tokens, que se queda en la RAM o en el archivo (`engram.rs`) |
| `phi2` | Paralelo, una norma | `qkv` en una matriz o en tres, RoPE parcial | GELU sin compuerta | LayerNorm con bias, bias de salida |
| `command-r` | Paralelo, una norma | GQA | Compuerta SiLU | LayerNorm sin bias, escala de salida |
| `starcoder2` | Serie, norma antes | GQA, ventana | GELU sin compuerta | LayerNorm con bias |

### Cómo es un archivo

Este es el de Qwen2-MoE entero. El de Qwen2 es una línea, y el más largo, Qwen3.5, tiene unas 90.

```rust
//! Qwen2-MoE and Qwen1.5-MoE: experts, and one more with a gate that every token goes through.

pub(super) const ARCH: Arch = Arch {
    name: "qwen2moe",
    hugging_face: &["qwen2_moe"],
    build: |k| {
        let mut c = Config::usual(k)?;
        // The files for llama.cpp do not say it: it has a fixed value for each architecture.
        if let Some(moe) = c.moe.as_mut().filter(|_| k.get("expert_weights_norm").is_none()) {
            moe.normalize = false;
        }
        Ok(c)
    },
    ..Arch::USUAL
};
```

### Por qué las de serie van en Rust

- **Algunas necesitan lógica:** el tamaño distinto de Gemma 27B, o traducir un `config.json` con tres formas de decir lo mismo.
- **El compilador comprueba** que no falte ningún campo.

Para lo demás está el archivo externo.

### Lo que evita textos malos

- **Hecho:** un tensor del archivo que nadie leyó es un error, en GGUF y en Hugging Face. Se exceptúan las capas de `nextn_predict_layers`, que adivinan varios tokens y no se usan. `Model::with_config`, para quien trae sus propios pesos, no lo comprueba.
- **Hecho:** un test recorre la lista y falla si una arquitectura no tiene modelo pequeño.
- **Falta:** que una clave `{arch}.*` que nadie leyó también lo sea, salvo una lista corta de las que solo informan.

## Arquitectura externa, sin tocar el código

Con `--arch ARCHIVO.json` se define una arquitectura sin recompilar (`crates/inferllm-model/src/arch/external.rs`). El archivo se convierte en un `Arch` como los de Rust y cambia el mismo `Config`, así que hay un solo motor y la velocidad es la misma.

```sh
inferllm-rs generate -m modelo.gguf --arch mi-arch.json -p "Hola"
```

```json
{
  "version": 1,
  "name": "mi-arch",
  "hugging_face": ["mi_arch"],
  "base": "llama",
  "layer": {
    "flow": "parallel",
    "norm": {"kind": "layer"},
    "attention": {"window": {"key": "attention.sliding_window"}}
  },
  "layers": [
    {"every": 4, "at": 3, "attention": {"window": null, "rotate": false}}
  ],
  "output": {"scale": {"key": "logit_scale", "default": null}},
  "tensors": {"self_attn.norm_q": "attn_q_norm"},
  "keys": {"attention.layer_norm_epsilon": "layer_norm_eps", "logit_scale": "logit_scale"}
}
```

`llama`, `gemma2` y `qwen35`, escritas así para los tests, están en `tests/data/arch`.

| Campo | Qué dice |
|---|---|
| `version`, `name`, `base` | Obligatorios. `name` es el `general.architecture` del GGUF. `base`, una de serie (no `mamba`, `mamba2`, `rwkv7` ni `dory2`, ni un híbrido): lo que no se nombra queda como en ella |
| `hugging_face` | Los `model_type` que abre en un directorio |
| `interleaved` | Giran juntos los valores vecinos de una cabeza, como en `llama` de GGUF, o los de sus dos mitades |
| `same_rows` | Con `interleaved`, si los archivos de Hugging Face ya tienen las filas de `q` y `k` en ese orden |
| `input.scale`, `layer.residual.scale`, `output.scale`, `output.cap` | Escala de los embeddings, de lo que suma cada bloque y de los logits, y el tope de estos |
| `layer.flow` | `serial`, `parallel` (una norma) o `parallel_two_norms` |
| `layer.norm` | `kind`: `rms`, `layer` o `plain` (sin pesos). `before`: si hay normas antes de cada bloque. `before_feed`: cómo se llama la que va antes de la FFN, `ffn_norm` o `post_attention_norm`. `offset`: lo que GGUF suma a sus pesos |
| `layer.feed` | `activation`: `silu`, `gelu` (la exacta), `gelu_tanh`, `relu` o `relu2`. `gated` |
| `layer.attention` | `kind`: `attention` o `linear` (la de Qwen3.5). `rotate`. `window`: un número o `null`. `scale` y `cap`, de las puntuaciones. `clamp`, el límite de `q`, `k` y `v` |
| `layers` | Lo que cambia en algunas capas: una lista de reglas con `every` y `at`, `from` y `to` (incluido), o `marked`, una lista de los metadatos con `true` o `false`; y en `attention`, `kind`, `rotate` o `window`. Gana la primera que coincide; las demás capas siguen a `layer.attention` |
| `root`, `tensors` | Dónde están las capas en Hugging Face, y qué nombre de GGUF tiene cada módulo, sin expresiones regulares. Van antes que los de la base |
| `keys` | Claves de GGUF, sin el nombre de la arquitectura, y la de `config.json` que dice lo mismo. Solo hacen falta las que la base no traduce. La épsilon tiene que estar en el modelo: en GGUF es `attention.layer_norm_rms_epsilon` con `rms`, y `attention.layer_norm_epsilon` con las otras dos |

- **Un número** es fijo, `null` (no hay) o `{"key": ...}`, que lo lee de los metadatos del modelo. Si la clave falta es un error, salvo que haya `default`, que puede ser `null`. `as` puede ser `sqrt`, `inverse` o `inverse_sqrt`.
- **Las normas con bias** y las de después de un bloque no se dicen: se usan si sus tensores están. Un tensor de más es un error.
- **`layer_types`** de `config.json` tiene que decir lo mismo que las reglas, o es un error.

**Lo que no puede hacer:** inventar una pieza. Combina las de la [tabla](#diseño); una atención o una suma residual nuevas necesitan código. Tampoco hay expresiones ni condiciones: si una arquitectura las pide, va en Rust. Desde un directorio, la atención lineal necesita la base `qwen35`, que trae sus tamaños y sus tensores; desde GGUF vale cualquiera. No abre los modelos que además leen imágenes, ni vale en `translate`.

### Es entrada no fiable

- **Solo se carga si se pide con `--arch`.** Si aparece en el directorio de un modelo o en un repositorio, no se usa. Tampoco se puede enviar por la API.
- **Un campo desconocido, un tipo equivocado u otra versión** son un error que dice dónde está.
- **Límites:** 64 KiB, 64 reglas y 4096 capas. Las formas de los tensores se comparan con el `Config` antes de leerlos.
- **No puede tapar** una arquitectura de serie, ni por su nombre ni por su `model_type`: es un error.

### No está comprobada

Un archivo externo puede cargar bien y dar textos malos: por ejemplo, con otra activación todos los tensores encajan igual. Por eso, al cargarlo se avisa de que nadie lo ha comparado. `scripts/compare_transformers.py --arch ARCHIVO.json` lo compara con transformers sobre un directorio. Se probó con un Helium pequeño de pesos al azar, que aquí no existe: con `"base": "llama"` y `"same_rows": true` da los 12 textos de transformers, y sin `same_rows`, ninguno. Si funciona, pasarlo a Rust es copiar los mismos campos.

### Por qué JSON

`serde_json` ya está y TOML pediría una dependencia nueva. A cambio, JSON no admite comentarios: se acepta un campo `"note"` en cualquier objeto.

## Añadir una de serie

1. Leer su grafo en transformers y en llama.cpp. Si pide una pieza que no hay, primero la pieza: el núcleo en forja, y aquí su variante.
2. Escribir `crates/inferllm-model/src/arch/NOMBRE.rs` y su línea en `ALL`, en `arch.rs`.
3. Añadir su configuración a `MODELS`, en `scripts/gen_small_models.py`, ejecutarlo con su nombre y apuntarla en `tests/small_models.rs`.
4. Compararla: logits de la referencia en `f64`, la caché contra el texto de una vez y varios textos a la vez.
5. Comprobar su `pre` y su plantilla de chat.
6. Si cabe un modelo real, compararlo y apuntarlo en [RESULTADOS.md](RESULTADOS.md). Si no, su nivel es `pequeño`.

## Lista

Las 192 de `llama-arch.cpp` en `4697453`. El reparto sale de buscar qué piezas nombra el grafo de cada una, con un script y ocho correcciones a mano. **Es una estimación:** al leer una de verdad puede cambiar de oleada. Los híbridos y los encoders pueden tener además expertos.

En **negrita**, las que ya funcionan.

| Oleada | Pieza nueva | Total | Arquitecturas |
|---|---|---|---|
| 1 | Ninguna o pequeñas: escalas, FFN sin compuerta, esquemas | 40 | **`llama`** (con Mixtral), **`gemma`**, **`gemma2`**, **`gemma3`**, **`hunyuan-dense`**, **`qwen2`**, **`qwen3`**, `aion`, `apertus`, **`arcee`**, `bitnet`, `chatglm`, `cogvlm`, `deci`, `domynedge`, **`ernie4_5`**, `exaone`, **`exaone4`**, **`glm4`**, `hrm_text`, `hunyuan_vl`, `internlm2`, `maincoder`, `muse-glimmer`, **`olmo2`**, `openelm`, `paddleocr`, `pangu-embedded`, `plamo`, `plamo3`, `qwen`, `qwen2vl`, `qwen3vl`, `ricursive`, **`seed_oss`**, `sensenova_u1`, **`smollm3`**, `spark2_5`, `talkie`, `xverse` |
| 2 | LayerNorm, posiciones aprendidas, ALiBi | 21 | `baichuan`, `bloom`, `chameleon`, `codeshell`, **`cohere2`**, **`command-r`**, `falcon`, `gpt2`, **`gptneox`**, `jais`, `jais2`, `mpt`, **`nemotron`**, **`olmo`**, `orion`, **`phi2`**, `refact`, **`stablelm`**, `starcoder`, **`starcoder2`**, `vllm-decision2` |
| 3 | Expertos en todas sus formas | 47 | **`mistral3`** (sin expertos), `afmoe`, `arctic`, `bailingmoe`, `bailingmoe2`, `beam`, `bienenelfe1`, `clef-omni`, **`cohere2moe`**, `dbrx`, `deepseek`, **`dots1`**, `ergo`, **`ernie4_5-moe`**, **`exaone-moe`**, **`flint`**, **`glm4moe`**, **`gpt-oss`**, **`granite`** (sin expertos), **`granite_swa`**, **`granitemoe`**, `graniteswitch`, `grok`, `grovemoe`, **`hunyuan-moe`**, **`hy_v3`**, `k2-horizon`, `kolibri1`, `laguna`, `llama4`, `maion-coder`, `maple`, **`mellum`**, `mimo2`, `minicpm`, `minicpm5_moe`, **`minimax-m2`**, `minimax-m3`, `muse-spark`, **`olmoe`**, **`phi3`** (hasta 4K o 16K), `phimoe`, **`qwen2moe`**, **`qwen3moe`**, `qwen3vlmoe`, `smallthinker`, `step35` |
| 4 | Sin máscara causal, atención cruzada, difusión de texto | 16 | **`bert`**, **`dream`**, **`eurobert`**, **`gemma-embedding`**, **`jina-bert-v2`**, **`jina-bert-v3`**, `llama-embed`, **`llada`**, **`llada-moe`**, **`modern-bert`**, **`neo-bert`**, **`nomic-bert`**, **`nomic-bert-moe`**, **`rnd1`**, **`t5`**, **`t5encoder`** |
| 5 | MLA | 5 | **`deepseek2`** (con V3), `deepseek2-ocr`, `minicpm3`, **`mistral4`**, `plm` |
| 6 | Estados recurrentes: Mamba 2, RWKV, delta, KDA, convolución corta | 28 | **`mamba`**, **`mamba2`**, **`rwkv7`**, **`granitehybrid`**, **`falcon-h1`**, **`jamba`**, **`qwen35`**, **`qwen35moe`**, **`qwen3next`**, `arwkv7`, `bailingmoe3`, `clef`, `clover_moe`, `inkling2`, `inkling2_loop`, `kimi-linear`, **`lfm2`**, **`lfm2moe`**, **`lfm3`**, `metis16`, `minimax-01`, `nemotron_h`, `nemotron_h_moe`, `plamo2`, `quark`, `rwkv6`, `rwkv6qwen2`, `zaya1` |
| 7 | Embeddings por capa, capas en bucle | 4 | `gemma-embedding2`, `gemma3n`, **`gemma4`**, `nanbeige` |
| 8 | Atención dispersa, hiperconexiones, engram | 18 | `clef2`, `deepseek32`, `deepseek4`, `deepseek41`, `dots3note`, `glm-dsa`, `glm-loop`, `glm5-next`, `hy_v4`, `hy_v4_flash`, `kimi-k3`, `kimi-k31`, `limite`, `mistral-large4`, `nemochonk`, **`qwen4exp`**, `raon1`, `xing4_0` |
| Draft | Fase 8 del plan | 3 | `dflash`, `eagle3`, `gemma4-assistant` |
| Voz | Fase 9 del plan | 8 | `cohere_asr_v2`, `kokoro`, `moshi`, `pockettts`, `qwen3tts`, `tiny-voca`, `wavtokenizer-dec`, `zonos3` |
| No aplica | Torre de imagen; nombre sin grafo | 2 | `clip`, `gptj` |

De las que ya funcionan, las 17 densas añadidas el 1-1-2027 (`granite`, `smollm3`, `ernie4_5`, `seed_oss`, `arcee`, `phi3`, `glm4`, `exaone4`, `olmo`, `olmo2`, `command-r`, `cohere2`, `phi2`, `stablelm`, `gptneox`, `starcoder2` y `nemotron`) están en nivel `pequeño`, salvo `ernie4_5`, `olmo2`, `granite`, `stablelm` y `gptneox`, que tienen [un modelo publicado comparado](RESULTADOS.md#modelos-publicados-de-las-arquitecturas-nuevas). Uno con un `pre` que no esté en la fase 2 no se abre.

- **Comprobado:** logits de transformers en `f64` (a menos de 1e-4), con caché, en varios trozos, varios textos a la vez, y también con el GGUF que escribe el convertidor de llama.cpp de esos mismos pesos (a 1,6e-5 o menos).
- **`internlm2`, `exaone`, `orion` y `xverse`** saldrían con las piezas de hoy, pero transformers 5.27 no tiene su clase y no hay con qué compararlas.
- **`gptneox`:** transformers usa la GELU exacta, y aquí también. llama.cpp, su aproximación: los logits no son los mismos.
- **Son un error:** `phi3` con `longrope`, `su` o `yarn`; `glm4` con posiciones de varios ejes; y `command-r`, `phi2` y `stablelm` con norma en `q` y `k`.
- **Donde llama.cpp da otros logits:** en `starcoder2` no escribe la ventana y lee todo el texto, y en `smollm3` no lee `attention.rope_pattern`. Aquí se siguen si el archivo los dice, como en transformers.

También están en nivel `pequeño`, comprobadas del mismo modo (el GGUF de llama.cpp, a 7e-5 o menos) y además con los expertos en la CPU, `deepseek2` (V2, V3 y R1), `glm4moe` (GLM 4.5 a 4.7), `dots1`, `olmoe`, `granitemoe`, `ernie4_5-moe`, `cohere2moe` y `gpt-oss`. De `deepseek2` (V2 Lite) y `granitemoe` hay además [un modelo publicado comparado](RESULTADOS.md#modelos-publicados-de-las-arquitecturas-nuevas):

- **MLA** guarda por token el latente y las posiciones giradas, como llama.cpp: un DeepSeek V3 ocupa 576 números por capa. Los pesos cuantizados lo siguen estando, salvo `attn_kv_b` en los GGUF antiguos que lo traen junto: se abre en `f32`.
- **YaRN de DeepSeek** necesita `yarn_log_multiplier` en el GGUF, y `mscale` igual a `mscale_all_dim` en `config.json`, como en los publicados. Con otros valores es un error.
- **Son un error:** los grupos de expertos con softmax; un GGUF `deepseek2` sin MLA; un V2 con `norm_topk_prob`; `olmoe` con `clip_qkv`; `dots1` con ventanas; `ernie4_5-moe` si los expertos acaban antes de la última capa; y `cohere2moe` con las capas densas en otro sitio que al principio, o un GGUF suyo sin la lista de ventanas.
- **`cohere2moe`** abre los publicados (North Mini Code), pero no se ha probado uno entero, que tiene 30 mil millones de parámetros: solo [su tokenizador y sus primeras capas](RESULTADOS.md#north-mini-code-cohere2moe). El servidor separa lo que piensa y lee sus llamadas a herramientas, comprobado contra su plantilla.
- **`gemma4`** tiene dos clases de capas: las de ventana y las que miran todo el texto, con otras cabezas y otras posiciones.
  - **E2B y E4B:** las últimas capas leen las claves y valores de otras, así que solo guardan caché las primeras. De un prompt, esas últimas calculan solo la última posición. Su tabla de embeddings por capa se queda siempre en la CPU.
  - **Son un error:** la atención en los dos sentidos, un GGUF sin la lista de ventanas, y GPTQ y AWQ.
  - **Medido:** [E2B entero, y las primeras capas de 26B y 31B](RESULTADOS.md#gemma-4).
- **Las capas que adivinan varios tokens** (`nextn`, MTP) de DeepSeek V3 y GLM no se usan.
- **`gpt-oss`** tiene en cada cabeza una puntuación fija que no mira a ningún token (`self_attn.sinks`). Sus pesos MXFP4 se leen del GGUF. El directorio de Hugging Face que los trae empaquetados (`gate_up_proj_blocks` y `_scales`, como los publicados) es un error: usa el GGUF. Uno en `bf16` o `f32` sí se abre. El servidor separa sus [canales](API.md#conversación); `chat` los enseña con sus marcas.
- **`deepseek`** (V1) no está: transformers 5.27 no tiene su clase.

### Expertos añadidos el 2-1-2027

En nivel `pequeño`: a menos de 1e-4 de transformers en `f64`, también por partes, token a token y varios textos a la vez, en CPU, CUDA, Vulkan y OpenCL. llama.cpp, con el GGUF que escribe `convert`, se queda a 2,4e-5 o menos. El tokenizador publicado de cada una da los mismos tokens que `tokenizers` en 26 a 46 textos.

| | Qué tiene de especial |
|---|---|
| `hunyuan-moe` | `q` y `k` giran antes de normalizarse; RoPE con la base ampliada por `alpha`; un experto compartido |
| `minimax-m2` | La norma de `q` y `k` es de todas las cabezas juntas; expertos con sigmoide y sesgo en todas las capas; gira media cabeza |
| `hy_v3` | Como Qwen3, con la primera capa densa; expertos con sigmoide, sesgo y escala, y uno compartido |
| `mellum` | Qwen3 con expertos; tres de cada cuatro capas tienen ventana y posiciones propias, sin YaRN |
| `exaone-moe` | Primera capa densa; tres de cada cuatro tienen ventana y las demás no giran |
| `flint` | Dos capas densas; cada cabeza puede no atender a nada, como en `gpt-oss`; las capas sin ventana no giran |
| `mistral4` | El grafo de `deepseek2`, con MLA, y consultas que crecen con la posición |
| `granite_swa` | Granite con ventana de 128 en casi todas las capas y cabezas que pueden no atender a nada; con expertos o sin ellos, y puede tener capas sin posiciones |

- **Donde llama.cpp da otros logits:**
  - **`mistral4`:** su convertidor no escribe cuánto crecen las consultas, y en 5 GGUF publicados falta. El modelo pequeño se separa 0,32. Aquí, si falta, se usa el 0,1 de su `config.json`; en el publicado se nota desde la posición 8192.
  - **`granite_swa` con `layer_rope_theta`:** su convertidor lo pierde, y ese GGUF da otros logits (0,60) también aquí, sin que se pueda avisar. Los publicados no usan ese campo.
- **Tokenizador de Granite Swash:** transformers 5 no respeta el `tokenizer.json` publicado y corta los números de otra forma, y el convertidor de llama.cpp lo hereda. Aquí, desde el directorio se sigue `tokenizer.json`, y desde ese GGUF, lo que dice el GGUF. No se sabe con cuál se entrenó.
- **Hunyuan-A13B** para también en el token 127967 según `generation_config.json`, que no se lee: ese token no corta el texto.
- **Flint** acaba su turno en `<|user|>`, `<|observation|>` y `<|developer|>`.
- **Son un error:** el FP8 de MiniMax M2 y Mistral Small 4; otro router que el publicado; capas densas que no estén al principio; `exaone-moe` sin ventana; `mellum` con posiciones escaladas en las capas con ventana; `mistral4` sin YaRN o sin `llama_4_scaling_beta`; `granite_swa` con varias bases en `layer_rope_theta`; y `hunyuan-moe` con ajustes distintos en cada capa.

### Las demás

Las diez que leen en los dos sentidos (`bert`, `neo-bert`, `nomic-bert`, `nomic-bert-moe`, `modern-bert`, `eurobert`, `jina-bert-v2`, `jina-bert-v3`, `t5encoder` y `gemma-embedding`) no escriben: dan el vector de un texto, la puntuación de un par o la probabilidad de cada clase.

- **Comprobado** con modelos pequeños contra transformers en `f64` (a menos de 1e-4): los estados de cada token y las puntuaciones, desde el directorio y desde el GGUF que escribe `convert`. Con modelos publicados, en [RESULTADOS.md](RESULTADOS.md#embeddings-y-rerank).
- **`bert`** lee también RoBERTa, XLM-RoBERTa y CamemBERT. De CamemBERT no se ha probado ningún modelo.
- **EmbeddingGemma** es un Gemma 3 con `use_bidirectional_attention`. Las capas `Dense` de `modules.json` se leen si son lineales, dos como mucho y antes de normalizar. Con Sentence-T5 está comprobado; con EmbeddingGemma, no: su directorio pide permiso.
- **Son un error:** los clasificadores de `nomic-bert` y `eurobert`, los de regresión con varios números, un pooling que no sea `mean`, `cls` o `last`, y `gptq` y `awq`.
- **Jina v2** (`jina-bert-v2`) no gira posiciones: resta a cada puntuación según la distancia (ALiBi). Lee también el modelo para código, con normas en `q` y `k`, y los rerankers v1. Transformers no lo trae: la referencia es el código de Jina (pasado a `scripts/gen_small_models.py`) y su ONNX.
- **Los GGUF publicados de los rerankers v1 de Jina** no se abren: su pre-tokenizador (`jina-v1-en`) no está, y les falta una matriz del clasificador. Usa el directorio.
- **Jina v3** tiene cinco adaptadores, uno por tarea. Aquí se elige con `--lora` el del GGUF publicado; sin él, el modelo base. El directorio de Jina (`custom_code`) es un error; el de transformers (`-hf`) está comprobado solo con un modelo pequeño.
- **Qwen3-Reranker** solo desde GGUF: su directorio es el de un modelo que escribe, y no dice que puntúe.
- **Donde llama.cpp da otros números:** usa en `bert` la GELU aproximada, y transformers la exacta. En bge-reranker-v2-m3 son hasta 0,023 de diferencia en la puntuación.

- **NeoBERT:** transformers no lo trae; la referencia es el código de sus autores. Un clasificador suyo solo está comprobado con un modelo pequeño: no se ha probado ninguno publicado.

### Nomic v2

`nomic-bert-moe` es `nomic-bert` sin puertas y con ocho expertos, de los que usa dos, en una de cada dos capas.

- **Un sesgo que llama.cpp no lee:** cada capa con expertos suma uno a su salida. El conversor de llama.cpp lo descarta, así que los GGUF publicados dan otros vectores que el modelo original: coseno de 0,994 a 0,9997 entre los dos.
- **Aquí se usa si está.** Desde el directorio, los vectores son los del código de Nomic. Desde un GGUF publicado, los de llama.cpp.
- **`convert` lo guarda** como `blk.N.ffn_moe.bias`, y por eso llama.cpp no abre ese GGUF.

### Difusión de texto

`dream` (Qwen2), `llada` (LLaMA), `llada-moe` y `rnd1` (Qwen3 con expertos) no escriben un token detrás de otro. La respuesta empieza como huecos, todas las posiciones se ven entre sí y cada paso rellena las que el modelo tiene más claras.

- **Comprobado** con modelos pequeños: los logits, contra transformers en `f64` sin su máscara, y el texto greedy, contra el `generate` de LLaDA y el de Dream reescritos en `scripts/gen_small_models.py`. Los logits de `llada` son también los del código de sus autores, y los cuatro GGUF dan en llama.cpp los mismos a 5e-6. Con modelos publicados, en [RESULTADOS.md](RESULTADOS.md#difusión-de-texto).
- **Funciona en** `generate`, `chat` y `serve`, con streaming: cada token sale cuando están todos los de antes. También `embed`.
- **Cuesta una pasada entera por paso,** sin caché. Por defecto hay tantos pasos como tokens; [con menos](CLI.md#difusión-de-texto) es más rápido y peor. Al llegar al fin del texto, lo que queda detrás no se calcula.
- **El largo se fija al empezar:** `-n` o `max_tokens`. Sin él, 128.
- **Nunca escribe el token del hueco.** El código de los autores y llama.cpp no lo impiden.
- **Son un error:** las penalizaciones, DRY, Mirostat, las gramáticas (y las herramientas que las usan), el límite para pensar, los `logprobs`, `--draft`, `--spec-type`, `perplexity`, `imatrix`, `bench`, `gptq` y `awq`. Todo eso cuenta con los tokens anteriores.
- **Donde llama.cpp hace otra cosa:** con `--diffusion-algorithm 1` rellena primero las posiciones con **más** entropía, las menos claras. Aquí, las que tienen menos, como el código de Dream.
- **Sin probar:** un `rnd1` publicado, que tiene 30 mil millones de parámetros, y cualquiera en una GPU de verdad. En `serve`, varios textos a la vez van en una pasada cada uno.

### T5

`t5` lee el texto entero con unas capas y escribe la respuesta con otras, que miran lo leído (atención cruzada). Está comprobada con modelos pequeños contra transformers en `f64`, con FFN normal y con compuerta, y con [FLAN-T5](RESULTADOS.md#t5).

- **El prompt es el texto que lee,** de hasta `n_positions` tokens (512 en los publicados), y escribe otros tantos como mucho.
- **Funciona en** `generate`, `embed` y `serve`, con varios textos a la vez, `--cache-type` y gramáticas.
- **Son un error:** repartirla entre dispositivos, `--draft`, cambiar un adaptador ya cargada, los `logprobs` del prompt, `perplexity`, `imatrix`, `bench`, `gptq`, `awq` y `chat`.
- **No se reutiliza nada entre prompts:** una respuesta depende del texto entero. Un texto que pierde su sitio se lee otra vez.
- **Sentence-T5** (`t5encoder`) acaba en una capa `Dense`. `convert` la escribe, pero llama.cpp no la conoce en T5 y no abre ese GGUF. El de FLAN-T5 sí lo abre.
- **Sin probar:** mT5, MADLAD y el T5 original publicado, cuya matriz de salida es la tabla de embeddings (sí un modelo pequeño así).

Las cinco con estado recurrente (`mamba2`, `rwkv7`, `granitehybrid`, `falcon-h1` y `jamba`):

- **Comprobado** con modelos pequeños, igual que las anteriores: contra transformers en `f64`, y contra el GGUF que escribe el convertidor de llama.cpp. Diferencia máxima con ese GGUF, 9e-6.
- **`rwkv7`** solo se abre desde GGUF: transformers no tiene su clase. Los logits pequeños son de una implementación aparte en PyTorch (`scripts/gen_small_rwkv7.py`), que coincide con llama.cpp con cabezas de 64, las de todos los modelos publicados. Con cabezas más pequeñas llama.cpp da otros logits en CPU.
- **Con modelos publicados,** solo en CPU, 4 textos de 48 tokens contra llama.cpp:
  - Jamba-tiny-dev `Q4_K_M`: el mismo texto en los 4.
  - RWKV7-Goose-World2.8-0.1B `Q8_0`: el mismo en 3. En el otro, los dos tokens en que se separan están casi empatados.
  - granite-4.0-h-350m `Q4_K_M` y Falcon-H1-Tiny-90M-Instruct `Q8_0`: los 4 textos se separan pronto, por el redondeo de los pesos cuantizados. Con los mismos pesos pasados a `f32`, el token más probable es el mismo en todas las posiciones (147 y 155), y los logits difieren como mucho en 0,015 de 53 y en 0,83 de 120. En Falcon-H1 [quien se separa de transformers es llama.cpp](RESULTADOS.md#modelos-publicados-de-las-arquitecturas-nuevas).
  - mamba2-130m en `f32`: los logits de transformers, a 0,00004 como mucho.
- **El GGUF que escribe `convert`** abre en llama.cpp, también con [expertos](RESULTADOS.md#gguf-con-expertos-en-llamacpp).
- **`falcon-h1`** con embeddings atados tiene dos factores para una sola matriz. Aquí se usa el de la salida (`falcon-h1.logit_scale` en el GGUF que escribe `convert`); el convertidor de llama.cpp lo pierde, y eso cambia el efecto de la temperatura.
- **Son un error:** límites en `time_step_limit`, y en `falcon-h1` los bias y `mamba_norm_before_gate` con norma.

**`dory2`** no está en esa lista: llama.cpp la tiene en el pull request 32766.

### Solo en vLLM

Según su tabla de modelos, sin buscar cada una en llama.cpp con otro nombre: OPT, GPT-J, Zamba2, OLMo Hybrid, FlexOlmo, LongCat-Flash, A.X-K1, Param2, Sarvam 2 con MLA, openPangu Pro y Ultra MoE, Solar Pro, Rnj-1, EKA-1, AliceAI, Lara Mini, HyperCLOVA X, Youtu-LLM, VaultGemma y Nemotron Labs Diffusion. Antes de escribir un archivo hay que mirar si alguna es el grafo de otra: Sarvam y Youtu ya tienen su `pre` en llama.cpp.

Las suyas de imagen y audio, unas 115 clases, van en la fase 9 del plan.
