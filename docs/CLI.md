# Línea de comandos

```
inferllm-rs ORDEN -m MODELO [opciones]
```

Las opciones van como `--nombre valor` o `--nombre=valor`; repetidas, cuenta la última. **Una opción desconocida, o que la orden no usa, es un error.** `--help`, solo o tras la orden, da un resumen; `--version`, la versión.

## Órdenes

| Orden | Qué hace |
|---|---|
| `generate` | Sigue un texto |
| `chat` | Conversa: un mensaje por línea de la entrada, o solo el de `-p` |
| `serve` | Servidor HTTP: [API.md](API.md) |
| `completion`, `cli`, `server` | `generate`, `chat` y `serve` con los valores por defecto de llama.cpp. También `llama-completion`, `llama-cli` y `llama-server` |
| `template` | El texto que la plantilla hace de `--messages ARCHIVO.json` |
| `tokenize` | Los tokens de un texto |
| `bench` | Tokens por segundo, como `llama-bench` |
| `embed` | El vector del texto de `-p`, o de cada línea de `-f`, como una lista JSON por línea |
| `rerank` | Ordena las líneas de `-f` según lo que responden a la pregunta de `-p`, con su puntuación |
| `classify` | La probabilidad de cada clase para el texto de `-p`, o para cada línea de `-f`, de más a menos, como una lista JSON por línea. Con los dos, cada línea se lee tras el texto de `-p` |
| `decide` | [Responde preguntas sobre un estado](#decidir) con la probabilidad de cada opción, sin escribir texto |
| `perplexity`, `imatrix` | Como `llama-perplexity` y `llama-imatrix` |
| `convert` | Escribe un GGUF, cuantizado o no |
| `gptq`, `awq` | Calibra un directorio de Hugging Face |
| `margin`, `logprobs` | Compara con el texto de otro programa |
| `translate` | Traduce sin conexión. Tiene [sus propias opciones](#traducir) |

## Pasar de llama.cpp

Cambia el programa por la orden y deja las opciones:

```sh
llama-server -m m.gguf -ngl 99 -c 8192 --jinja       # antes
inferllm-rs server -m m.gguf -ngl 99 -c 8192 --jinja # ahora
```

Los nombres de llama.cpp cambian lo que pasa cuando algo **no se dice**:

| | `generate`, `chat`, `serve` | `completion`, `cli`, `server` |
|---|---|---|
| `--temp` | 0 (el más probable); en `serve`, 0.8 | 0.8 |
| `--seed` | 1; en `serve`, al azar | al azar |
| `-n` | 64 en `generate`, 1024 en `chat` | -1, hasta llenar el contexto |
| `-c` | en `serve`, 8192 | el del modelo |
| `\n` en `-p` | tal cual, salvo con `-e` | salto de línea, salvo con `--no-escape` |
| `-f` | el archivo entero | sin su último salto de línea |

Diferencias que quedan:

- **Sin `--device` ni `-ngl` se usa la CPU.** llama.cpp usa la GPU si puede: aquí, `-ngl 99`.
- `-c` en `server` es de cada texto, no el total entre los huecos. En `cli` limita cada respuesta y guarda sitio, pero la conversación puede crecer hasta el contexto del modelo.
- `cli -p MENSAJE` responde una vez y termina.
- `-no-cnv` no vale en `cli`: para seguir un texto está `completion`.
- La caché es `f32`, no `f16`. De los tipos de `-ctk` y `-ctv` están `f32`, `f16` y `q8_0`, y los dos tienen que ser iguales.
- `--chat-template llama3` usa [la plantilla de ese nombre](#plantillas-por-nombre). llama.cpp solo lo hace con `--no-jinja`, salvo `chatml`.
- `-r` no devuelve el turno a mitad de un texto: no hay modo interactivo en `completion`.
- De las variables `LLAMA_ARG_*` se leen [las de lo que hay aquí](#variables).
- `Vulkan0` no vale como dispositivo: la numeración es otra. Usa los ids de forja, `gpu:0`.

### Variables

`completion`, `cli` y `server` leen las variables de entorno de llama.cpp. Con los nombres de aquí (`generate`, `chat`, `serve`) no se leen.

```sh
LLAMA_ARG_HF_REPO=Qwen/Qwen3-0.6B-GGUF:Q8_0 LLAMA_ARG_CTX_SIZE=8192 LLAMA_ARG_PORT=8081 inferllm-rs server
```

- **La línea de comandos va antes** que la variable. Con `-m` no cuentan `LLAMA_ARG_HF_REPO` ni `LLAMA_ARG_HF_FILE`, y al revés; lo mismo pasa entre `--draft` y `-hfd`. Una vacía no dice nada.
- **Una que no se admite es un error,** como lo sería su opción. En `cli` y `completion` no cuentan las que solo usa el servidor.
- **Con un valor:** `MODEL`, `HF_REPO`, `HF_FILE`, `DEVICE`, `N_GPU_LAYERS`, `N_CPU_MOE`, `THREADS`, `CTX_SIZE`, `N_PREDICT`, `N_PARALLEL`, `CACHE_TYPE_K`, `CACHE_TYPE_V`, `CACHE_RAM`, `TEMPERATURE`, `TOP_K`, `TOP_P`, `MIN_P`, `REPEAT_PENALTY`, `PRESENCE_PENALTY`, `FREQUENCY_PENALTY`, `CHAT_TEMPLATE`, `CHAT_TEMPLATE_FILE`, `CHAT_TEMPLATE_KWARGS`, `THINK_BUDGET`, `THINK_BUDGET_MESSAGE`, `HOST`, `PORT`, `ALIAS`, `API_KEY_FILE`, `MODELS_DIR`, `MODELS_MAX`, `SPEC_DRAFT_MODEL`, `SPEC_DRAFT_HF_REPO`, `SPEC_DRAFT_N_MAX` (`DRAFT_MAX`), `SPEC_DRAFT_P_MIN` y `SPEC_TYPE`. En `cli` y `completion`, también `ROPE_SCALING_TYPE`, `ROPE_SCALE` y `YARN_ORIG_CTX`.
- **Sí o no** (`1`, `true`, `on`, `enabled` o `0`, `false`, `off`, `disabled`): `OFFLINE`, `MODELS_AUTOLOAD` y `UI`. `LLAMA_ARG_NO_UI`, con cualquier valor, es un no.
- **`MODELS_AUTOLOAD` sin poner es un no;** en llama.cpp es un sí.
- **Se aceptan y no hacen nada:** `BATCH`, `UBATCH`, `CACHE_REUSE`, `NUMA`, `LOG_VERBOSITY`, `FLASH_ATTN`, `ENDPOINT_METRICS`, `MMAP`, `MLOCK` y `PERF`; y si piden lo que aquí es siempre así, `JINJA`, `CONT_BATCHING`, `CACHE_PROMPT`, `ENDPOINT_SLOTS` (sí) y `CONTEXT_SHIFT` (no).

Aparte, todas las órdenes leen `HF_TOKEN`, y las del servidor `LLAMA_API_KEY`.

## Opciones

Entre paréntesis, los otros nombres que valen.

### Modelo y dispositivo (todas las órdenes)

| Opción | Qué hace |
|---|---|
| `-m` (`--model`) | Archivo GGUF o directorio de Hugging Face |
| `-hf` (`--hf-repo`, `-hfr`) | En vez de `-m`, un archivo GGUF por el nombre de su repositorio: `AUTOR/MODELO[:CUANTIZACIÓN]`. [Más](#modelos-de-hugging-face-por-su-nombre). No vale en `gptq` ni `awq` |
| `-hff` (`--hf-file`) | Con `-hf`, un archivo concreto del repositorio |
| `-hft` (`--hf-token`) | Con `-hf`, `-hfd` o `--models-dir`, el token de Hugging Face. Mejor en `HF_TOKEN`: la línea de comandos la ven otros usuarios de la máquina |
| `--offline` | Con `-hf`, usa lo ya descargado sin conectarse |
| `--device` (`-dev`) | `cpu`, `gpu:0`, `cuda:0`, `best`, `auto`, `cuda:0+cpu`, `20@cuda:0+cpu`. También `CUDA0`, `CUDA0,CUDA1`, `ROCm0` y `none` |
| `-ngl` (`--gpu-layers`, `--n-gpu-layers`) | Capas en la GPU, como en llama.cpp, donde la salida cuenta como una. 0 y 1: todo en la CPU. Más de las que hay: todas y la salida, con la tabla de entrada en la CPU. 99 o más, `all`, `auto` o -1: todo en la GPU. Sin `--device`, en el mejor dispositivo |
| `--cpu-moe` (`-cmoe`), `--n-cpu-moe N` (`-ncmoe`) | Los expertos de todas las capas, o de las N primeras, en la RAM, y el resto en la GPU. Sin ellas, con `cuda:0+cpu` salen solo los expertos que hagan falta. En un modelo sin expertos no hacen nada |
| `--no-op-offload` | Con parte de las capas o de los expertos en la CPU (`cuda:0+cpu`, `--cpu-moe`), que los calcule siempre ella. Sin ella, con 32 tokens o más las calcula la GPU: los pesos de cada capa van allí, de la RAM o del disco, y se sueltan al acabar. Conviene si la GPU es más lenta que la CPU |
| `--moe-copies` | Con expertos en la CPU y el resto de sus capas en la GPU, que esta guarde copias de los más usados, en la memoria que dejan los pesos y la caché KV. Los que faltan los calcula la CPU a la vez. Cambian solo entre pasadas, y si falta memoria se sueltan primero. Sin medir en una GPU: puede ir más rápido o más lento. La misma petición puede dar otro texto, porque la CPU y la GPU no redondean igual y las copias dependen de lo leído antes. No hace nada con `--no-op-offload`, con adaptadores en los expertos ni donde el sistema no dice cuánta memoria hay libre (Metal, DX12) |
| `--dtype` | `f32`, `f16`, `bf16`, `tf32`. Con `tf32` las GPU de NVIDIA (CUDA y Vulkan) leen antes los prompts, a cambio de redondear las activaciones: [medidas](RESULTADOS.md#dory-20-dory2) |
| `--quant` | Cuantiza al cargar: `q4_k`, `q4_k,output=q8_0` |
| `--imatrix` | Matriz de importancia para `--quant` |
| `--arch` | Una arquitectura que el programa no trae, en JSON ([formato](ARQUITECTURAS.md#arquitectura-externa-sin-tocar-el-código)). Avisa de que nadie la ha comparado: puede cargar bien y dar textos malos. En `serve` vale para todos los modelos que se carguen. No va en `translate` |
| `--lora`, `--lora-scaled` | Adaptadores LoRA: `ARCHIVO,...` y `ARCHIVO:FUERZA,...`, que se pueden repetir. Con un modelo GGUF, un adaptador GGUF; con un directorio de Hugging Face, uno de PEFT. No vale en `gptq`, `awq`, `tokenize` ni `template`. [Más](#adaptadores-lora) |
| `-t` (`--threads`) | Hilos de la CPU |

### Modelos de Hugging Face por su nombre

```sh
inferllm-rs chat -hf Qwen/Qwen3-0.6B-GGUF:Q8_0
```

- **Se descarga una vez,** con el `curl` del sistema. Si se corta, la misma orden sigue donde estaba.
- **Qué archivo:** el de la cuantización que se pida. Sin ella, `Q4_K_M`; si no está, `Q8_0`; si tampoco, el primero. Como en llama.cpp.
- **Dónde queda:** en `INFERLLM_CACHE`, o en `inferllm-rs` dentro de la carpeta de caché del usuario (`~/.cache` en Linux, `~/Library/Caches` en macOS, `%LOCALAPPDATA%` en Windows). No comparte la de llama.cpp ni la de Hugging Face, y nada la limpia.
- **Sin conexión** usa lo que haya, y lo avisa. Con conexión pregunta cada vez por la lista de archivos.
- **Si el repositorio cambia** sigue con el archivo que hay, y lo avisa: bórralo para tener el nuevo. Solo lo nota si cambia el tamaño.
- **Antes de bajarlo entero** mira si la arquitectura y el tokenizador están admitidos.
- **Los que piden permiso** (Llama, Gemma...): acepta sus condiciones en su página, crea un token de lectura en <https://huggingface.co/settings/tokens> y ponlo en `HF_TOKEN`. Se le pasa a `curl` sin que salga en su línea de comandos. No se lee el que guarda `hf auth login`.
- **No están** los repositorios que no tienen GGUF ni el `mmproj` de las imágenes.

### Adaptadores LoRA

- **Los pesos no cambian:** el adaptador se suma en cada producto, también sobre pesos cuantizados, GPTQ y AWQ. Con varios, se suman todos.
- **`convert` los funde** en el modelo que escribe, antes de cuantizar. Sobre GPTQ y AWQ es un error.
- **Con `--draft`,** solo los usa el modelo grande.
- **Son un error:** un adaptador de otro formato que el modelo (lo pasa `convert_lora_to_gguf.py` de llama.cpp), uno que nombra una matriz que no hay o de otro tamaño, DoRA, aLoRA, y uno que cambia la tabla de embeddings cuando también es la matriz de salida.
- **No se comprueba que el adaptador sea de ese modelo.** Uno de otro con las mismas medidas se aplica y da un texto malo.

### Texto

| Opción | Órdenes | Qué hace |
|---|---|---|
| `-p` (`--prompt`) | `generate` `chat` `tokenize` `margin` `logprobs` | El texto. En `bench`, cuántos tokens leer |
| `-f` (`--file`) | las mismas, `perplexity` `imatrix` `gptq` `awq` | El texto, de un archivo. Va antes que `-p` |
| `-e` (`--escape`), `--no-escape` | `generate` `chat` `tokenize` | Si `\n`, `\t`, `\xHH`... se interpretan |
| `-n` (`--predict`, `--n-predict`) | `generate` `chat` `serve` `bench` | Tokens como máximo. -1: hasta llenar el contexto |
| `-c` (`--ctx-size`, `--ctx`) | casi todas | Contexto. En `serve`, de cada texto; 0 es el del modelo. La memoria se toma según crecen los textos. En `perplexity` y las que calibran, tamaño del trozo (512) |
| `--loops` | las que cargan un modelo para usarlo | Vueltas de las capas que se repiten (`dory2`), de 1 al máximo del modelo. Sin ella, las del archivo. En los demás modelos es un error |
| `--pooling` | `embed` `serve` | De qué sale el vector de un texto: `mean`, `cls`, `last` o `none` (uno por token). Por defecto, lo que diga el archivo |
| `--embd-normalize` | `embed` | 2 (por defecto): longitud 1. -1: sin normalizar. Los demás, en [API.md](API.md#vectores-de-textos) |
| `--cache` | `generate` `chat` `serve` `bench` `perplexity` | `f32`, `f16` o `q8_0` (también `-ctk` y `-ctv`, juntas) |
| `--no-display-prompt`, `--ids` | `generate` | No repite el prompt; escribe los ids en la salida de errores |
| `--draft` (`-md`, `--model-draft`, `--spec-draft-model`), `--draft-tokens` (`--draft-max`, `--draft-n`, `--spec-draft-n-max`) | `generate` `serve` | [Modelo pequeño que adelanta tokens](API.md#modelo-borrador), y cuántos como mucho (4): en cada paso se eligen los que más rinden. En `generate`, el texto acaba donde el contexto del modelo |
| `-hfd` (`-hfrd`, `--hf-repo-draft`, `--spec-draft-hf`) | `generate` `serve` | El modelo borrador por el nombre de su repositorio, [como `-hf`](#modelos-de-hugging-face-por-su-nombre). Con `--draft ARCHIVO`, ese archivo del repositorio. `-hft` y `--offline` valen para los dos modelos |
| `--spec-type` | `generate` `serve` | `ngram-simple` [adelanta lo que el propio texto ya dijo](API.md#adelantar-sin-otro-modelo), sin modelo borrador. También se admiten `none` y `draft-simple`, que es lo que hace `--draft`; los demás tipos de llama.cpp son un error |
| `--spec-ngram-simple-size-n`, `--spec-ngram-simple-size-m` | `generate` `serve` | Con `ngram-simple`, cuántos tokens seguidos tienen que repetirse (12) y cuántos adelantar como mucho (48) |
| `--draft-p-min` (`--spec-draft-p-min`) | `generate` `serve` | El modelo pequeño deja de adelantar tokens ante uno con menos probabilidad que esta (0) |
| `--rope-scaling`, `--rope-scale`, `--rope-orig-ctx` (`--yarn-orig-ctx`) | `generate` `chat` `margin` `logprobs` | `none`, `linear`, `yarn` o `ntk`, el factor y el contexto original |

### Muestreo (`generate`, `chat`, `serve`)

En `serve` son los valores de las peticiones que no los dan. Uno inválido impide arrancar.

| Opción | Por defecto |
|---|---|
| `--temp` (`--temperature`) | ver arriba |
| `--top-k`, `--top-p`, `--min-p` | 40, 0.95, 0.05 |
| `--seed` (`-s`) | ver arriba. -1: al azar |
| `--repeat-penalty`, `--repeat-last-n` | 1.0, 64 |
| `--presence-penalty`, `--frequency-penalty` | 0.0 |
| `--typical` (`--typical-p`), `--top-nsigma` (`--top-n-sigma`), `--min-keep` | 1.0, -1.0, 0 |
| `--xtc-probability`, `--xtc-threshold` | 0.0, 0.1 |
| `--dynatemp-range`, `--dynatemp-exp` | 0.0, 1.0 |
| `--dry-multiplier`, `--dry-base`, `--dry-allowed-length`, `--dry-penalty-last-n` | 0.0, 1.75, 2, 64 |
| `--dry-sequence-breaker` | `\n`, `:`, `"` y `*`. Se puede repetir, y quita los de por defecto. `none`: ninguno |
| `--mirostat`, `--mirostat-ent`, `--mirostat-lr` | 0, 5.0, 0.1 |
| `--reasoning-budget`, `--reasoning-budget-message` | -1, sin mensaje. [Tokens como máximo para pensar](API.md#límite-para-pensar), y qué se escribe al llegar |
| `--samplers` | `penalties;dry;top_n_sigma;top_k;typ_p;top_p;min_p;xtc;temperature`, en cualquier orden |

Qué hace cada uno: [API.md](API.md#opciones-comunes-de-generar). `--min-keep` no existe en llama.cpp, que solo lo tiene en su API.

`--reverse-prompt` (`-r`) acaba el texto en ese otro, y se puede repetir. En `completion` y `generate` se escribe también, como en llama.cpp; en `chat` y `serve` no. En `serve` vale para las peticiones sin `stop`. Con los nombres de llama.cpp, `\n` es un salto de línea.

Solo en `generate` y `chat`:

| Opción | Qué hace |
|---|---|
| `--logit-bias` (`-l`) | `ID+SESGO` o `ID-SESGO`. Se puede repetir |
| `--ignore-eos` | No escribe nunca el token de fin |
| `--grammar`, `--grammar-file` | Gramática GBNF |
| `--json-schema` (`-j`), `--json-schema-file` (`-jf`) | Esquema JSON. `{}` es cualquier objeto |

### Difusión de texto

Para los modelos que [escriben así](ARQUITECTURAS.md#difusión-de-texto), en `generate`, `chat` y `serve`. En `serve` valen para todas las peticiones. Con otro modelo, en `generate` y `chat`, son un error.

| Opción | Qué hace |
|---|---|
| `--diffusion-steps` | Pasadas del modelo como mucho. Por defecto, tantas como tokens |
| `--diffusion-block-length` | Tokens de cada bloque: uno se rellena entero antes de empezar el siguiente. Por defecto, todo es un bloque |
| `--diffusion-algorithm` | Qué se rellena antes: `confidence` (4, por defecto), `entropy` (1), `margin` (2), `random` (3) o `independent` (0, el `origin` de Dream). Los números son los de llama.cpp |
| `--diffusion-eps` | Reparte los tokens entre los pasos como Dream, hasta este tiempo (suele ser 0.001). Por defecto, los mismos en cada paso, como LLaDA |
| `--diffusion-alg-temp` | Sortea las posiciones en vez de tomar las mejores. 0 lo apaga |
| `--diffusion-cfg-scale` | Aleja el texto del que saldría sin el prompt. Cada paso cuesta el doble. 0 lo apaga |

Valen también `--temp`, `--top-k`, `--top-p`, `--min-p`, `--seed` y `--logit-bias`. De llama.cpp no están `--diffusion-visual` ni `--diffusion-add-gumbel-noise`: sortear con `--temp` da la misma distribución que ese ruido.

### Conversación

| Opción | Órdenes | Qué hace |
|---|---|---|
| `--system` (`-sys`, `--system-prompt`), `--system-file` (`-sysf`, `--system-prompt-file`) | `chat` | Mensaje de sistema |
| `--vars` (`--chat-template-kwargs`) | `chat` `serve` `template` | Variables de la plantilla: `'{"enable_thinking": false}'` |
| `--chat-template` | `chat` `serve` `template` `decide` | En lugar de la del modelo, una plantilla de Jinja o [el nombre de una](#plantillas-por-nombre) |
| `--template` (`--chat-template-file`) | `chat` `serve` `template` `decide` | Lo mismo, de un archivo |
| `--messages`, `--no-generation-prompt` | `template` | Lista de mensajes en JSON; sin abrir la respuesta |

### Plantillas por nombre

Para los archivos que no traen la suya, o la traen mal. Son las 54 de llama.cpp y dan el mismo texto:

`bailing`, `bailing-think`, `bailing2`, `chatglm3`, `chatglm4`, `chatml`, `command-r`, `deepseek`, `deepseek2`, `deepseek3`, `deepseek-ocr`, `exaone3`, `exaone4`, `exaone-moe`, `falcon3`, `gemma`, `gigachat`, `glmedge`, `gpt-oss`, `granite`, `granite-4.0`, `granite-4.1`, `grok-2`, `hunyuan-dense`, `hunyuan-moe`, `hunyuan-vl`, `kimi-k2`, `llama2`, `llama2-sys`, `llama2-sys-bos`, `llama2-sys-strip`, `llama3`, `llama4`, `megrez`, `minicpm`, `mistral-v1`, `mistral-v3`, `mistral-v3-tekken`, `mistral-v7`, `mistral-v7-tekken`, `monarch`, `openchat`, `orion`, `pangu-embedded`, `phi3`, `phi4`, `rwkv-world`, `seed_oss`, `smolvlm`, `solar-open`, `vicuna`, `vicuna-orca`, `yandex`, `zephyr`.

- **La del modelo es mejor si la trae:** estas no saben de herramientas ni de razonamiento. Una petición con `tools` es un error.
- **No se comprueba que sea la del modelo.** Con otra responde, pero peor.

### Servidor

| Opción | Por defecto | Qué hace |
|---|---|---|
| `--host`, `--port` | `127.0.0.1`, 8080 | Dónde escucha |
| `--parallel` (`-np`) | 4 | Textos a la vez; el resto espera. En `bench`, cuántos medir |
| `--cache-ram` (`-cram`) | 8192, o un cuarto de la RAM si es menos | MiB de RAM para las [conversaciones que pierden su hueco](API.md#conversaciones-que-pierden-su-hueco); 0 no guarda ninguna y -1 no pone límite |
| `--cache-disk` | | Carpeta para [seguir las conversaciones al reiniciar](API.md#conversaciones-en-disco). Se crea si no está. Sin ella no se escribe nada |
| `--reasoning-format` | `auto` | Dónde va lo que el modelo [piensa](API.md#lo-que-piensa) en las conversaciones: `auto`, `deepseek`, `deepseek-legacy` o `none` |
| `--cache-reuse` | 0 | Tokens como mínimo de los [trozos del medio del prompt](API.md#trozos-del-medio-del-prompt) que no se vuelven a leer; 0 lo apaga. La respuesta puede cambiar |
| `--cache-disk-max` | 10240 | MiB que pueden ocupar sus archivos, los de todos los modelos; -1 no pone límite |
| `--api-key`, `--api-key-file` | | Una sola clave. Mejor en `INFERLLM_API_KEY` o `LLAMA_API_KEY`: la línea de comandos la ven otros usuarios de la máquina |
| `--alias` (`-a`) | nombre del archivo | Nombre del modelo en las respuestas |
| `--lora-dir` | | Carpeta con los adaptadores LoRA que se pueden [cargar en marcha](API.md#cargarlos-en-marcha). Sin ella, no se puede |
| `--models-dir` | | Carpeta con los modelos que se pueden cargar, descargar y borrar desde la página o la [API](API.md#modelos). Con ella `-m` no hace falta: arranca sin modelo |
| `--models-max` | 1 | Modelos en la memoria [a la vez](API.md#varios-a-la-vez). Para cargar otro sale el que lleva más tiempo sin usarse |
| `--models-autoload` | | Cada petición [carga el modelo que nombra](API.md#cargar-el-que-nombra-la-petición), de `--models-dir` |
| `--no-webui` | | Sin la página web de `/` |

### Medir y cuantizar

| Opción | Órdenes | Qué hace |
|---|---|---|
| `-r` (`--repetitions`) | `bench` | Rondas (3) |
| `-o` (`--output`, `--output-file`) | `convert` `imatrix` `gptq` `awq` | Dónde escribir |
| `--chunks` (`--samples`) | `perplexity` `imatrix` `gptq` `awq` | Trozos de texto. -1: todos. En `gptq` y `awq`, 128 |
| `--process-output` | `imatrix` | Incluye la matriz de salida |
| `--bits`, `--group`, `--asym`, `--sym` | `gptq` `awq` | 4 bits, grupos de 128; `gptq` es simétrico y `awq` no |
| `--order`, `--damp` | `gptq` | `groups`, `energy` o `natural`; 0.05 |
| `--ref`, `--ref-ids` | `margin` `logprobs` | El texto que escribió el otro programa, o sus ids |
| `-k` | `logprobs` | Alternativas por posición (10) |

### Decidir

`inferllm-rs decide -m MODELO -f PREGUNTAS.json` lee el JSON de Jev y vale con cualquier modelo que escriba en orden y tenga plantilla de chat (o con `--chat-template`):

```json
{"state": "Mi pedido llega tarde y nadie contesta",
 "questions": {
   "equipo": {"type": "choice", "instructions": "¿A qué equipo va?", "criteria": {"facturas": null, "envíos": "pedidos que no llegan"}},
   "enfado": {"type": "noul", "instructions": "¿Está enfadado?"},
   "prisa": {"type": "score", "instructions": "¿Cuánta prisa hay?", "criteria": ["puede esperar", "esta semana", "hoy"]}}}
```

| Tipo | Opciones | Respuesta |
|---|---|---|
| `choice` | De 2 a 26, con su descripción o `null` | `choice`, la más probable |
| `noul` | Sí o no. `criteria` puede describir `true` y `false` | `noul`, la probabilidad de que sí |
| `score` | De 2 a 10 niveles, del más bajo al más alto | `score`, la media de los niveles según su probabilidad, desde 0 |

- `state` puede ser un texto, una lista de mensajes (`role` y `content`) u otro JSON.
- Cada respuesta de `choice` y `score` trae `probabilities` y `confidence`: 0 si todas son iguales de probables, 1 si no hay duda.
- `label_mass`, que no está en Jev, es la probabilidad de que el modelo contestase con una de las etiquetas. Si es baja, iba a decir otra cosa: no te fíes de la respuesta.
- `choice` lee las opciones en todos sus giros y `noul` en los dos órdenes, para que no cuente el sitio. Una pregunta con 26 opciones son 26 lecturas; lo que se repite del principio se lee una vez, salvo en los modelos recurrentes.
- Un campo que no se conoce es un error, salvo `model`, que se ignora. También lo es una plantilla que no admite mensajes de sistema.

### Traducir

```sh
inferllm-rs translate --from es --to en "Hola, mundo."
inferllm-rs translate -m index-translate-2b --device cuda:0 --quant q8_0 -f es -t en -i carta.txt -o letter.txt
```

**Las opciones de `translate` no son las de las demás órdenes:** `-f` es `--from`, `-t` es `--to`, `-c` es `--context` y `-i`, `--input`. Las lista `inferllm-rs translate --help`, y las explica [su README](../crates/inferllm-translate/README.md), con los modelos y sus límites. Las de forja (`--device`, `--dtype`, `--quant`) son las mismas, pero sin `--device` usa la CPU.

### Se aceptan y no hacen nada

Cambian cómo calcula llama.cpp, no lo que escribe, o piden lo que aquí es siempre así: `-b`, `-ub`, `-tb`, `-fa`, `--numa`, `--prio`, `--poll`, `--jinja`, `--mmap`, `--no-mmap`, `--mlock`, `--warmup`, `--no-warmup`, `-cb`, `--no-context-shift`, `--slots`, `--metrics`, `--embedding` y `--rerank` (en `serve`: lo que da cada modelo lo dice su archivo), `--simple-io`, `--perf`, `--no-perf`, `--log-disable`, `-lv`, `-v`; `-cnv` en `cli` y `-no-cnv` en `completion`.
