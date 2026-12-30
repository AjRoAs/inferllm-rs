# Arquitecturas: un archivo cada una

Es el diseño de la fase 1 del [plan](PLAN.md). **Todavía no está hecho.** Hoy el nombre de la arquitectura se consulta en seis archivos de `src/`, en unas 80 líneas: la mitad, en `crates/inferllm-core/src/source/config.rs`.

## ¿Se puede?

**Sí, si las piezas existen.** Entonces una arquitectura es un archivo de Rust que las combina, una línea en el registro y un modelo pequeño que genera un script. Si trae una pieza nueva, primero se escribe la pieza, una vez, y luego el archivo.

Lo que dicen los fuentes de llama.cpp:

- 15 arquitecturas reutilizan el grafo de otra tal cual: Mistral 4 es el de DeepSeek 2, y las cuatro variantes de BERT son el de BERT.
- Las oleadas 1, 2 y 3, 108 arquitecturas, salen de un solo esquema: normalizar, atender, sumar, normalizar, FFN o expertos, sumar.
- Las 18 de la oleada 8 no: cambian la suma residual, la caché o la atención.

Un archivo de llama.cpp tiene una mediana de 200 líneas porque repite el grafo entero. Aquí solo irían las diferencias.

## Diseño

```text
crates/inferllm-core/src/arch.rs        el descriptor y el registro
crates/inferllm-core/src/arch/olmo2.rs  una arquitectura
```

Un descriptor dice:

| Parte | Contenido |
|---|---|
| Nombres | El de GGUF y los `model_type` de Hugging Face |
| Claves | Valores por defecto, traducción de `config.json` y lo que se rechaza |
| Tensores | Solo los nombres que se salen de la tabla común, y sus transformaciones (el `+ 1` de Gemma) |
| Entrada | Escala, posiciones aprendidas, norma |
| Capas | Una lista: cada capa dice su esquema, su mezclador, su FFN y su norma |
| Salida | Norma, bias, escala, tope |
| Texto | `pre` por defecto y lector de herramientas, si es propio |

Las capas son una lista, no un ajuste global, porque los híbridos (Jamba, Granite 4, Qwen3.5) cambian de una a otra.

| Pieza | Variantes |
|---|---|
| Esquema | En serie, con normas antes, después o ambas; en paralelo, con una norma o dos |
| Mezclador | Atención, MLA, delta, Mamba 1 y 2, RWKV, KDA, convolución corta |
| Atención | GQA, ventana, RoPE total o parcial, ALiBi, norma de `q` y `k`, `qkv` en una matriz, compuerta, escala, tope, bias, causal o no |
| FFN | Con compuerta o sin ella; SiLU, GELU, GELU exacta, ReLU, ReLU², xIELU; expertos |
| Expertos | Softmax o sigmoide, con sesgo, normalizados o no, escala, compartidos, capas densas al principio |
| Norma | RMSNorm, LayerNorm con o sin bias, sin parámetros |

### Comprobado sobre el papel

Estas seis caben sin campos especiales. Las tres últimas se leyeron en el grafo de llama.cpp:

| | Esquema | Atención | FFN | Resto |
|---|---|---|---|---|
| `llama` | Serie, norma antes | GQA | Compuerta SiLU, o expertos | RMSNorm |
| `gemma2` | Serie, normas antes y después | Ventana en capas alternas, tope | Compuerta GELU | Escala de entrada, tope de salida |
| `qwen35` | Serie | Delta en 3 de cada 4 capas; las demás con compuerta | Compuerta SiLU | Un nombre de tensor propio |
| `phi2` | Paralelo, una norma | `qkv` en una matriz, RoPE parcial | GELU sin compuerta | LayerNorm con bias, bias de salida |
| `command-r` | Paralelo, una norma | GQA | Compuerta SiLU | LayerNorm sin bias, escala de salida |
| `starcoder2` | Serie, norma antes | GQA | GELU sin compuerta | LayerNorm con bias |

### Cómo sería un archivo

Los nombres son orientativos; se fijan al escribirlo.

```rust
//! Command-R: attention and feed-forward side by side, on one norm.

pub(super) const ARCH: Arch = Arch {
    gguf: &["command-r"],
    hugging_face: &["cohere"],
    build: |k| {
        let layer = LayerPlan {
            flow: Flow::Parallel,
            norm: Norm::Layer { bias: false },
            mixer: Mixer::Attention(Attention::from_keys(k)?),
            feed: Feed::Gated(Activation::Silu),
        };
        Ok(Plan {
            logit_scale: k.float("logit_scale")?,
            ..Plan::uniform(k, layer)?
        })
    },
    ..Arch::USUAL
};
```

### Por qué las de serie van en Rust

- **Algunas necesitan lógica:** el tamaño distinto de Gemma 27B, o traducir un `config.json` con tres formas de decir lo mismo.
- **El compilador comprueba** que no falte ningún campo.

Para lo demás está el archivo externo.

### Lo que evita textos malos

- Un tensor del archivo que nadie leyó es un error: caza un descriptor incompleto. Desde Hugging Face ya es así; falta en GGUF.
- Una clave `{arch}.*` que nadie leyó también, salvo una lista corta de las que solo informan.
- Un test recorre el registro y falla si una arquitectura no tiene modelo pequeño.

## Arquitectura externa, sin tocar el código

Con `--arch ARCHIVO.json` se define una arquitectura sin recompilar. El archivo y los descriptores de Rust construyen el mismo `Plan`, así que hay un solo motor y la velocidad es la misma.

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
    "norm": {"kind": "layer", "bias": false},
    "feed": {"kind": "gated", "activation": "silu"}
  },
  "layers": [
    {"every": 4, "at": 3, "attention": {"window": null}},
    {"otherwise": true, "attention": {"window": {"key": "attention.sliding_window"}}}
  ],
  "output": {"scale": {"key": "logit_scale", "default": 1.0}},
  "tensors": {"self_attn.norm_q": "attn_q_norm"}
}
```

- **`base`** parte de una arquitectura de serie y cambia solo lo que se nombra. Sin ella hay que decirlo todo.
- **Un valor** es fijo, o `{"key": ...}` lo lee de los metadatos del modelo, con `default` si puede faltar.
- **`layers`** reparte lo que cambia de una capa a otra: `every` y `at`, `from` y `to`, o una lista de los metadatos. Gana la primera regla que coincide.
- **`tensors`** da los nombres que se salen de la tabla común, sin expresiones regulares.
- **`hugging_face`** permite abrir un directorio con ese `model_type`. Las claves de `config.json` que no siguen los nombres habituales se traducen en `keys`.

**Lo que no puede hacer:** inventar una pieza. Combina las de la [tabla](#diseño); una atención o una suma residual nuevas necesitan código. Tampoco hay expresiones ni condiciones: si una arquitectura las pide, va en Rust.

### Es entrada no fiable

- **Solo se carga si se pide con `--arch`.** Si aparece en el directorio de un modelo o en un repositorio, no se usa. Tampoco se puede enviar por la API.
- **Un campo desconocido, un tipo equivocado o una versión posterior** son un error que dice dónde está.
- **Límites:** tamaño del archivo, número de reglas y de capas. Las formas de los tensores se comprueban contra el plan antes de reservar memoria.
- **No puede tapar** una arquitectura de serie con el mismo nombre: es un error.

### No está comprobada

Un archivo externo puede cargar bien y dar textos malos: por ejemplo, si normaliza en otro orden, todos los tensores encajan igual. Por eso, al cargarla se avisa de que nadie la ha comparado, y `--arch` se acompaña de un script que compara sus logits con los de transformers o llama.cpp. Si funciona, pasarla a Rust es copiar los mismos campos.

### Por qué JSON

`serde_json` ya está y TOML pediría una dependencia nueva. A cambio, JSON no admite comentarios: se acepta un campo `"note"` en cualquier objeto.

## Añadir una de serie

1. Leer su grafo en transformers y en llama.cpp. Si pide una pieza que no hay, primero la pieza: el núcleo en forja, y aquí su variante.
2. Escribir `crates/inferllm-core/src/arch/NOMBRE.rs` y su línea en el registro.
3. Añadir su configuración al generador de modelos pequeños y ejecutarlo.
4. Compararla: logits de la referencia en `f64`, la caché contra el texto de una vez y varios textos a la vez.
5. Comprobar su `pre` y su plantilla de chat.
6. Si cabe un modelo real, compararlo y apuntarlo en [RESULTADOS.md](RESULTADOS.md). Si no, su nivel es `pequeño`.

## Lista

Las 192 de `llama-arch.cpp` en `4697453`. El reparto sale de buscar qué piezas nombra el grafo de cada una, con un script y ocho correcciones a mano. **Es una estimación:** al leer una de verdad puede cambiar de oleada. Los híbridos y los encoders pueden tener además expertos.

En **negrita**, las que ya funcionan.

| Oleada | Pieza nueva | Total | Arquitecturas |
|---|---|---|---|
| 1 | Ninguna o pequeñas: escalas, FFN sin compuerta, esquemas | 40 | **`llama`** (con Mixtral), **`gemma`**, **`gemma2`**, **`gemma3`**, **`hunyuan-dense`**, **`qwen2`**, **`qwen3`**, `aion`, `apertus`, `arcee`, `bitnet`, `chatglm`, `cogvlm`, `deci`, `domynedge`, `ernie4_5`, `exaone`, `exaone4`, `glm4`, `hrm_text`, `hunyuan_vl`, `internlm2`, `maincoder`, `muse-glimmer`, `olmo2`, `openelm`, `paddleocr`, `pangu-embedded`, `plamo`, `plamo3`, `qwen`, `qwen2vl`, `qwen3vl`, `ricursive`, `seed_oss`, `sensenova_u1`, `smollm3`, `spark2_5`, `talkie`, `xverse` |
| 2 | LayerNorm, posiciones aprendidas, ALiBi | 21 | `baichuan`, `bloom`, `chameleon`, `codeshell`, `cohere2`, `command-r`, `falcon`, `gpt2`, `gptneox`, `jais`, `jais2`, `mpt`, `nemotron`, `olmo`, `orion`, `phi2`, `refact`, `stablelm`, `starcoder`, `starcoder2`, `vllm-decision2` |
| 3 | Expertos en todas sus formas | 47 | **`mistral3`** (sin expertos), `afmoe`, `arctic`, `bailingmoe`, `bailingmoe2`, `beam`, `bienenelfe1`, `clef-omni`, `cohere2moe`, `dbrx`, `deepseek`, `dots1`, `ergo`, `ernie4_5-moe`, `exaone-moe`, `flint`, `glm4moe`, `gpt-oss`, `granite`, `granite_swa`, `granitemoe`, `graniteswitch`, `grok`, `grovemoe`, `hunyuan-moe`, `hy_v3`, `k2-horizon`, `kolibri1`, `laguna`, `llama4`, `maion-coder`, `maple`, `mellum`, `mimo2`, `minicpm`, `minicpm5_moe`, `minimax-m2`, `minimax-m3`, `muse-spark`, `olmoe`, `phi3`, `phimoe`, `qwen2moe`, `qwen3moe`, `qwen3vlmoe`, `smallthinker`, `step35` |
| 4 | Sin máscara causal, atención cruzada, difusión de texto | 16 | `bert`, `dream`, `eurobert`, `gemma-embedding`, `jina-bert-v2`, `jina-bert-v3`, `llama-embed`, `llada`, `llada-moe`, `modern-bert`, `neo-bert`, `nomic-bert`, `nomic-bert-moe`, `rnd1`, `t5`, `t5encoder` |
| 5 | MLA | 5 | `deepseek2` (con V3), `deepseek2-ocr`, `minicpm3`, `mistral4`, `plm` |
| 6 | Estados recurrentes: Mamba 2, RWKV, delta, KDA, convolución corta | 28 | **`mamba`**, **`qwen35`**, `arwkv7`, `bailingmoe3`, `clef`, `clover_moe`, `falcon-h1`, `granitehybrid`, `inkling2`, `inkling2_loop`, `jamba`, `kimi-linear`, `lfm2`, `lfm2moe`, `lfm3`, `mamba2`, `metis16`, `minimax-01`, `nemotron_h`, `nemotron_h_moe`, `plamo2`, `quark`, `qwen35moe`, `qwen3next`, `rwkv6`, `rwkv6qwen2`, `rwkv7`, `zaya1` |
| 7 | Embeddings por capa, capas en bucle | 4 | `gemma-embedding2`, `gemma3n`, `gemma4`, `nanbeige` |
| 8 | Atención dispersa, hiperconexiones, engram | 18 | `clef2`, `deepseek32`, `deepseek4`, `deepseek41`, `dots3note`, `glm-dsa`, `glm-loop`, `glm5-next`, `hy_v4`, `hy_v4_flash`, `kimi-k3`, `kimi-k31`, `limite`, `mistral-large4`, `nemochonk`, `qwen4exp`, `raon1`, `xing4_0` |
| Draft | Fase 8 del plan | 3 | `dflash`, `eagle3`, `gemma4-assistant` |
| Voz | Fase 9 del plan | 8 | `cohere_asr_v2`, `kokoro`, `moshi`, `pockettts`, `qwen3tts`, `tiny-voca`, `wavtokenizer-dec`, `zonos3` |
| No aplica | Torre de imagen; nombre sin grafo | 2 | `clip`, `gptj` |

**`dory2`** no está en esa lista: llama.cpp la tiene en el pull request 32766.

### Solo en vLLM

Según su tabla de modelos, sin buscar cada una en llama.cpp con otro nombre: OPT, GPT-J, Zamba2, OLMo Hybrid, FlexOlmo, LongCat-Flash, A.X-K1, Param2, Sarvam 2 con MLA, openPangu Pro y Ultra MoE, Solar Pro, Rnj-1, EKA-1, AliceAI, Lara Mini, HyperCLOVA X, Youtu-LLM, VaultGemma y Nemotron Labs Diffusion. Antes de escribir un archivo hay que mirar si alguna es el grafo de otra: Sarvam y Youtu ya tienen su `pre` en llama.cpp.

Las suyas de imagen y audio, unas 115 clases, van en la fase 9 del plan.
