# API del servidor

`inferllm-rs serve` (o `server`, con los valores por defecto de llama.cpp) habla dos API a la vez: la parte de la de OpenAI que genera texto y la propia de `llama-server`. Las opciones de la línea de comandos están en [CLI.md](CLI.md).

```sh
inferllm-rs serve -m modelo.gguf --device cuda:0 --parallel 4 -c 8192   # http://127.0.0.1:8080
```

**Regla general:** lo que una petición pide y el servidor no hace es un error, no una respuesta que parece buena. Los campos que no conoce los ignora sin avisar.

## Rutas

| Ruta | Método | Qué hace |
|---|---|---|
| `/v1/chat/completions`, `/chat/completions` | POST | [Conversación](#conversación) |
| `/v1/responses`, `/responses` | POST | [Conversación, forma de Responses](#conversación-forma-de-responses) |
| `/v1/responses/input_tokens`, `/responses/input_tokens` | POST | Cuántos tokens ocupa una de esas conversaciones: `{"object": "response.input_tokens", "input_tokens": 12}` |
| `/v1/messages` | POST | [Conversación, forma de Anthropic](#conversación-forma-de-anthropic) |
| `/v1/messages/count_tokens` | POST | Cuántos tokens ocupa una de esas conversaciones: `{"input_tokens": 12}` |
| `/v1/completions` | POST | [Texto, forma de OpenAI](#texto-forma-de-openai) |
| `/completion`, `/completions` | POST | [Texto, forma de llama.cpp](#texto-forma-de-llamacpp) |
| `/infill` | POST | [Rellenar en medio de un código](#infill) |
| `/tokenize`, `/detokenize` | POST | [Tokens](#tokens) |
| `/apply-template` | POST | El texto que la plantilla hace de una conversación, sin generar |
| `/v1/chat/completions/input_tokens`, `/chat/completions/input_tokens` | POST | Cuántos tokens ocupa una conversación |
| `/` | GET | [Página web](#página-web) para conversar y gestionar los modelos |
| `/v1/models` | GET | Los modelos cargados, y con `--models-autoload` los que se pueden cargar |
| `/models` | GET | [Todos los modelos](#modelos) que se pueden cargar, con su estado |
| `/models/load`, `/models/unload`, `/models/search`, `/models/files`, `/models/download`, `/models/cancel`, `/models/delete` | POST | [Gestionarlos](#modelos) |
| `/props` | GET | Valores por defecto, plantilla, contexto |
| `/slots` | GET | Qué hace cada hueco. Con `?fail_on_no_slot=1`, 503 si no queda ninguno libre |
| `/metrics` | GET | [Métricas](#métricas) para Prometheus, también sin modelo cargado |
| `/lora-adapters` | GET, POST | Los de `--lora` y `--lora-scaled`, y [cambiar su fuerza](#adaptadores-lora) |
| `/v1/load_lora_adapter`, `/v1/unload_lora_adapter` | POST | [Cargar y quitar adaptadores en marcha](#cargarlos-en-marcha) |
| `/health`, `/v1/health` | GET | `{"status": "ok"}`, también sin modelo cargado. Con la página web, lo único que no pide la clave |
| `/v1/embeddings` | POST | [Vectores de textos](#vectores-de-textos), forma de OpenAI |
| `/embedding`, `/embeddings` | POST | Lo mismo, forma de llama.cpp |
| `/v1/rerank`, `/v1/reranking`, `/rerank`, `/reranking` | POST | [Ordenar textos](#ordenar-textos) según lo que responden a una pregunta |
| `/classify` | POST | [De qué clase es un texto](#clasificar-textos), forma de vLLM |
| `/slots/N` | | 501 |

`/completions` es la ruta de llama.cpp y `/v1/completions` la de OpenAI: no responden lo mismo.

## Acceso

- **Clave:** `Authorization: Bearer CLAVE` o `X-Api-Key: CLAVE`, si el servidor tiene una. `X-Api-Key` solo se mira si no hay `Authorization`.
- **Navegadores:** solo se admiten páginas de esta máquina o del mismo servidor; las demás reciben 403. Si solo escucha en `127.0.0.1`, también da 403 una petición con otro nombre en `Host`.
- **Sin HTTPS.** Para salir de la máquina, pon delante un proxy que cifre.

## Página web

En `/`, salvo con `--no-webui`. Conversa con el modelo cargado y gestiona los demás. Viene dentro del programa: no carga nada de internet, y su política de contenido (CSP) no deja ejecutar otro código. La barra sobre el mensaje es el contexto que ocupa la conversación. De Markdown entiende títulos, listas, tablas, código, negrita y cursiva; los enlaces y las imágenes salen como texto. `node tests/page.mjs` comprueba eso y lo que se saca de los nombres de los archivos. La conversación solo está en la página: al recargarla se pierde. Los ajustes se guardan en el navegador, y la clave, hasta cerrar la pestaña.

Con `--models-dir`, en `/#buscar` se buscan y se bajan modelos de Hugging Face. Cada tira es un repositorio y cada foto una cuantización, de 8 a 2 bits: más grano es más pérdida, y las oscuras no caben enteras en el dispositivo elegido. El tamaño de las fotos se estima con el nombre y los parámetros; el del modelo elegido es el exacto, con el contexto aparte si se puede leer del archivo. La página compara eso con la **memoria total** del dispositivo, no con la libre, y deja un margen: es una guía, no una promesa. Lo que no cabe entero se puede cargar repartido, con `cuda:0+cpu` en «Opciones al cargar».

## Modelos

```sh
inferllm-rs serve --models-dir ~/models --device cuda:0        # sin -m, arranca sin modelo
curl http://127.0.0.1:8080/models/load -d '{"model": "Qwen3-0.6B-Q8_0.gguf"}'
```

Por defecto hay **uno en memoria a la vez**: cargar otro saca antes el que hay. El campo `model` de las peticiones de texto se ignora, y responde el que esté cargado. Si el nuevo falla, no queda ninguno. Los textos a medias acaban con el error `the model was unloaded`. Sin modelo, dan 503.

### Varios a la vez

```bash
inferllm-rs serve --models-dir ~/models --models-max 3
```

- **`model` elige quién responde:** el nombre del modelo o su `id`, con `.gguf` o sin él. En las rutas GET, `?model=NOMBRE`. Si no está cargado da 404, y si falta y hay varios, 400: nunca responde otro.
- **Al llegar al máximo sale el que lleva más tiempo sin recibir peticiones,** antes uno parado que uno que escribe. También si la GPU no tiene memoria para los pesos del nuevo.
- **Generan a la vez** y se reparten el dispositivo: cada uno va más despacio. Mientras uno se carga, los demás siguen.
- **La memoria no se reserva.** Si las conversaciones de uno la llenan, los textos de otro pueden esperar o fallar. En la CPU no hay límite: elige un máximo que quepa en la RAM.
- `--cache-ram` se reparte a partes iguales entre los que caben, y `--cache-disk-max` es para todos juntos.
- Cargar otra vez el mismo archivo con otras opciones sustituye al que había.

### Cargar el que nombra la petición

Con `--models-autoload`, una petición POST que nombra un modelo de la carpeta lo carga y espera. Vale también con uno solo a la vez, y entonces `model` cuenta: un nombre que no existe da 404 en vez de responder otro. Sin `model`, responde el que haya si solo hay uno.

- **No corta a nadie:** si no cabe otro, espera a que uno acabe sus respuestas. Uno que nunca queda libre no se cambia.
- **La primera respuesta tarda** lo que tarde la carga, sin enviar nada mientras: sube el tiempo de espera del cliente.
- **Se carga con las opciones del servidor.** Para otras, usa `/models/load`.
- **Uno que no es válido** da 500 con el motivo, y no se vuelve a intentar mientras sea el último fallo. `/models/load` lo intenta de nuevo.
- `/v1/models` da también los que se pueden cargar; los que están en la memoria llevan `meta`. Las rutas GET no cargan nada.
- Si otros equipos llegan al servidor, hace falta una clave.

`GET /models` y las rutas `load` y `unload` se llaman como en `llama-server` con varios modelos; las otras son propias. Todas las de POST responden enseguida `{"success": true}` y el trabajo sigue: el resultado se ve en `GET /models`.

| Ruta | Petición |
|---|---|
| `/models/load` | `model`, un `id` de `GET /models`. Opcionales: `device` y `quant`, como `--device` y `--quant` (`"quant": ""` es sin cuantizar); `context`, tokens de cada texto (0, todo el del modelo); `loops`, como `--loops`. Lo que no se da es lo del servidor |
| `/models/unload` | `model`, opcional: sin él salen todos |
| `/models/search` | Busca en Hugging Face repositorios con GGUF. Todo es opcional: `search`; `kind`, `model` o `adapter`; `max_parameters`; `sort`, `trending` (por defecto), `downloads`, `likes`, `modified` o `created`; y `cursor`, el `next` de la página anterior. Responde `{"models": [...], "next"}`, de 30 en 30. Cada uno lleva `repo`, `downloads`, `likes`, `modified`, `files` (los nombres de sus GGUF, sin tamaños), `parameters`, `context`, `architecture` y `supported`: si el motor tiene esa arquitectura, o `null` si no se sabe |
| `/models/files` | `repo`, `autor/nombre` o la dirección de su página en huggingface.co. Responde `{"repo", "files": [{"file", "size", "parts"}], "token_bytes", "problem"}`, solo los GGUF. Lee el principio de uno para dar `token_bytes`, lo que ocupa cada token de contexto en la caché, y `problem`, por qué no lo puede leer el motor. Son `null` si no se sabe o no hay problema |
| `/models/download` | `repo` y `file`, uno de los anteriores. Un archivo en partes se baja entero |
| `/models/cancel` | `id` de la descarga. Borra lo que había bajado |
| `/models/delete` | `model`. **Borra el archivo del disco**, sin papelera. Solo GGUF del directorio, y no el que está cargado |

`GET /models` responde:

| Campo | Qué es |
|---|---|
| `data[]` | `id`, `path`, `size`, `deletable`, `adapter` y `status`: `{"value": "loaded"}`, `loading` o `unloaded`, con `failed` y `error` si no se pudo cargar. Los cargados llevan `meta`, con `n_ctx`, `n_vocab` y `setup` |
| `downloads[]` | `id`, `repo`, `file`, `size`, `done` y `error`. Al terminar desaparece y el modelo sale en `data`. Pedir otra vez una que falló la reanuda |
| `devices[]` | `id`, `name`, `memory` y `free` (bytes, o `null` si no se puede saber sin abrir el dispositivo). Vacío los primeros segundos: buscarlos tarda |
| `defaults` | `device` y `context` con que se carga si no se dice otra cosa |
| `directory` | El de `--models-dir`, o `null` |

El directorio se lee sin entrar en subcarpetas, salvo las que tienen un `config.json`, que son modelos de Hugging Face.

- **Descargar usa el `curl` del sistema**, solo por HTTPS desde huggingface.co, hasta 4 a la vez. Comprueba el tamaño y que sea un GGUF, no su hash. Mientras baja se llama `AUTOR--MODELO--ARCHIVO.part`. Los repositorios que piden permiso necesitan `HF_TOKEN` al arrancar el servidor, [como `-hf`](CLI.md#modelos-de-hugging-face-por-su-nombre).
- **Ese token es de todos los que usan el servidor:** quien pueda gestionar los modelos ve y baja lo que tu cuenta puede leer, también tus repositorios privados si sabe su nombre. Dale solo lectura de lo que haga falta. Buscar va sin él, y el servidor nunca lo enseña.
- **Hugging Face limita las peticiones.** Al pasarse, buscar da 502 con `429` en el mensaje: hay que esperar unos minutos.
- **Los adaptadores LoRA se buscan, se bajan y se borran, pero no se cargan desde aquí:** da 400. Se usan al arrancar, con `-m MODELO --lora ARCHIVO`, o [en marcha](#cargarlos-en-marcha), y los primeros siguen con ese modelo si se vuelve a cargar. Con `kind: "adapter"`, `supported` es siempre `false`. Un repositorio de adaptador puede traer también el modelo ya mezclado; ese sí se carga, si la arquitectura vale.
- **`parameters` lo dice Hugging Face** de uno de los archivos del repositorio, y a veces es el de visión: un modelo de 35B puede salir como de 27M, también al filtrar con `max_parameters`.
- **Gestionar desde otra máquina pide clave.** Si el servidor escucha fuera de `127.0.0.1` y no tiene `--api-key`, estas rutas de POST dan 403.

## Opciones comunes de generar

Valen en las tres rutas de texto y en `/infill`, salvo lo que diga la columna. Un `null` es como no ponerla. `--temp`, `-n` y otras opciones de `serve` cambian los valores por defecto.

| Campo | Por defecto | Notas |
|---|---|---|
| `n_predict` | -1 en las de llama.cpp | Tokens como máximo. -1: hasta llenar el contexto. Va antes que `max_completion_tokens` y `max_tokens`, que también valen |
| `temperature` | 0.8 | 0 elige siempre el más probable |
| `top_k` | 40 | 0 lo apaga |
| `top_p` | 0.95 | 1 lo apaga |
| `min_p` | 0.05 | 0 lo apaga |
| `seed` | al azar | -1 también es al azar. Con `n`, cada texto suma 1 |
| `repeat_penalty` | 1.0 | También `repetition_penalty` |
| `repeat_last_n` | 64 | Tokens que ven las penalizaciones. 0 las apaga, -1 es todo el contexto |
| `presence_penalty`, `frequency_penalty` | 0.0 | En las rutas de OpenAI, de -2 a 2 |
| `typical_p` | 1.0 | Se queda con los de sorpresa más cercana a la media. 1 lo apaga |
| `top_n_sigma` | -1.0 | Se queda con los que están a menos de N desviaciones del mejor. 0 o menos lo apaga |
| `min_keep` | 0 | Los que dejan como mínimo `top_p`, `min_p`, `typical_p` y XTC |
| `xtc_probability`, `xtc_threshold` | 0.0, 0.1 | Con esa probabilidad, quita los que llegan al umbral menos el último de ellos. Un umbral mayor que 0.5 lo apaga |
| `dynatemp_range`, `dynatemp_exponent` | 0.0, 1.0 | La temperatura va de `temperature - rango` a `temperature + rango` según la entropía. Con `temperature` 0 no es greedy, como en llama.cpp |
| `dry_multiplier`, `dry_base`, `dry_allowed_length`, `dry_penalty_last_n` | 0.0, 1.75, 2, 64 | DRY: baja los tokens que alargan una repetición, `multiplicador * base ^ (largo - permitido)`. Ve el prompt. -1 tokens es todo el contexto |
| `dry_sequence_breakers` | `["\n", ":", "\"", "*"]` | Textos que cortan una repetición, 64 como máximo. `[]` es ninguno |
| `mirostat`, `mirostat_tau`, `mirostat_eta` | 0, 5.0, 0.1 | 1 o 2: versión de Mirostat. Solo deja en pie `temperature`, el sesgo y la gramática |
| `samplers` | todos | Los pasos y su orden, que puede ser cualquiera: `["penalties", "dry", "top_n_sigma", "top_k", "typ_p", "top_p", "min_p", "xtc", "temperature"]`. Uno que no está no se aplica |
| `logit_bias` | | `{"ID": sesgo}`. Las de llama.cpp admiten también `[[ID o texto, sesgo], ...]` y `false` para prohibir |
| `stop` | | Un texto o una lista de hasta 16. No sale en la respuesta |
| `t_max_predict_ms` | -1 | Pasado ese tiempo desde el primer token, el texto acaba en el siguiente salto de línea. Sin saltos de línea no acaba. 0 o menos lo apaga |
| `reasoning_budget_tokens` | -1 | Tokens como máximo para [pensar](#límite-para-pensar). También `thinking_budget_tokens`. -1 es sin límite |
| `reasoning_budget_message` | | Texto que se escribe antes de `</think>` al llegar al límite |
| `n_cache_reuse` | 0 | Tokens como mínimo de los [trozos del medio](#trozos-del-medio-del-prompt) que no se vuelven a leer. 0 es apagado |
| `n_indent` | 0 | El texto acaba antes de una línea con menos espacios o tabuladores que estos al principio. La primera no cuenta, y una línea vacía sí. Para completar código |
| `ignore_eos` | `false` | En las de llama.cpp el token de fin no se escribe nunca; en las de OpenAI, se sigue después de él |
| `grammar` | | Gramática GBNF, también con [tokens](#tokens-en-las-gramáticas) |
| `json_schema` | | Esquema JSON. `{}` es cualquier objeto |
| `response_format` | | `text`, `json_object` o `json_schema`, como en OpenAI |
| `structured_outputs` | | Como en vLLM: `choice`, `regex`, `json`, `grammar` o `json_object` ([abajo](#listas-de-opciones-y-expresiones-regulares)) |
| `n` | 1 | Textos por prompt. En las de llama.cpp también `n_cmpl` |
| `stream` | `false` | Respuesta por partes ([SSE](#streaming)) |

Solo una de `grammar`, `json_schema`, `response_format` y `structured_outputs`. En las rutas de OpenAI, `presence_penalty` y `frequency_penalty` ven solo la respuesta, salvo que se dé `repeat_penalty` o `repeat_last_n`: entonces ven los últimos tokens, prompt incluido, como en llama.cpp.

**Es un error si se activa**, y se acepta con el valor que la apaga: `adaptive_target`. `post_sampling_probs` solo vale en `/completion` e `/infill`.

### Límite para pensar

Con `reasoning_budget_tokens`, lo que el modelo escribe entre `<think>` y `</think>` tiene como máximo esos tokens. Al llegar, el servidor escribe `reasoning_budget_message`, si lo hay, y `</think>`, y el modelo sigue con la respuesta. Como en llama.cpp:

- **Con 0** cierra el pensamiento en cuanto empieza. Para no pensar es mejor `enable_thinking: false`, si la plantilla lo tiene.
- **Un mensaje ayuda,** porque cortar en seco puede dejar peor la respuesta: `"\n\nSe acabó el tiempo, contesto ya.\n"`.
- **El mensaje y `</think>` no cuentan** para este límite, pero sí para `max_tokens`. Cada `<think>` empieza la cuenta de cero.
- **No cuenta lo que no es pensar:** si Ministral 3, Gemma 4 o Cohere empiezan una llamada sin cerrar el pensamiento, el límite deja de contar.
- **No corta un carácter por la mitad:** puede pasarse algún token.
- **Con las marcas de cada modelo:** si su vocabulario tiene las de Ministral 3, Gemma 4, Cohere (North, Command R7B y A) o gpt-oss, son esas, y si no, `<think>`. Pedir otras en `reasoning_budget_start_tag` o `reasoning_budget_end_tag` es un error.
- **La gramática va antes:** si no deja cerrar, no se cierra, y si el prompt acaba en `<think>` se escribe ella sin pensar. Las [que esperan](#gramáticas-que-esperan) no estorban.

### Listas de opciones y expresiones regulares

`structured_outputs` lleva una sola de estas:

| Campo | La respuesta es |
|---|---|
| `choice` | Uno de los textos de la lista: `{"choice": ["sí", "no"]}` |
| `regex` | Un texto que cumple la expresión de principio a fin: `{"regex": "\\d{4}-\\d{2}"}` |
| `json` | JSON según el esquema, dado como objeto o como texto |
| `grammar` | Lo que admite la gramática, en GBNF |
| `json_object` | Con `true`, cualquier objeto JSON |

Con el cliente de OpenAI se manda en `extra_body={"structured_outputs": {"choice": ["sí", "no"]}}`.

- **Expresiones:** `.`, `[...]`, `|`, grupos con o sin nombre, `*`, `+`, `?`, `{2,5}`, `\d`, `\w`, `\s` y sus contrarias, `\x41`, `\u0041`, `^` al principio y `$` al final. `.` no admite el salto de línea.
- **`\d`, `\w` y `\s` son solo de ASCII:** para la ñ o las tildes, `[\wñá-ú]`.
- **Son un error:** `\b`, `\p{...}`, mirar delante o detrás, referencias a un grupo, opciones como `(?i)` y más de 50 grupos anidados.
- **Una expresión sin tope, como `\w+`, puede no acabar:** pon `{1,40}` o `max_tokens`.
- **No están** `structural_tag`, `whitespace_pattern`, `disable_any_whitespace` ni `disable_additional_properties`. Las antiguas `guided_choice`, `guided_regex`, `guided_json` y `guided_grammar` son un error, como aviso de que hay que cambiarlas.

### Tokens en las gramáticas

Un token entero, por su nombre o por su número, como en llama.cpp:

| Se escribe | Admite |
|---|---|
| `<think>` | Ese token. Es un error si el modelo no lo tiene como uno solo |
| `<[1000]>`, `<[1000,1005-1010]>` | Los de esos números |
| `!</think>`, `!<[1000]>` | Cualquier otro, menos los que acaban el texto |

Por ejemplo, para pensar poco y contestar con una palabra:

```
root ::= <think> (!</think>){1,200} </think> "\n\n" ("sí" | "no")
```

- **Un token nombrado ya no vale como caracteres** en esa gramática: `.*` no admite `</think>` si la gramática lo nombra.
- **Un token que acaba el texto**, como `<|im_end|>`, es un error: la gramática acaba donde acaban sus reglas.
- **Un carácter partido en varios tokens** se completa siempre antes de seguir.

### Gramáticas que esperan

Con `grammar_lazy`, el texto es libre hasta que aparece un disparador. Desde el principio de él cuenta la gramática, así que sus reglas también tienen que admitirlo. Por ejemplo, pensar sin límites y contestar con una palabra:

```json
{"grammar": "root ::= </think> \"\\n\\n\" (\"sí\" | \"no\")",
 "grammar_lazy": true,
 "grammar_triggers": [{"type": 1, "value": "</think>"}],
 "preserved_tokens": ["</think>"]}
```

| `type` | Dispara |
|---|---|
| 0 | El token de número `token` |
| 1 | El texto `value`, aunque empiece o acabe dentro de un token. Si es un solo token, tiene que estar también en `preserved_tokens`, y entonces solo dispara ese token |
| 2 | La expresión regular `value` en cualquier sitio del texto. La gramática cuenta desde su primer grupo que no esté vacío, o desde el principio de lo encontrado si no hay ninguno |
| 3 | Lo mismo, si la expresión admite todo el texto hasta ahí |

- **Las expresiones regulares** admiten lo mismo que [las que fijan el texto](#listas-de-opciones-y-expresiones-regulares), con hasta 16 grupos `(...)` y cierto tamaño; lo demás es un 400. Su tiempo crece con el texto, nunca más deprisa.
- **`preserved_tokens`** hace además que los tokens de control de la lista salgan en la respuesta y valgan como caracteres en la gramática.
- **Si el disparador no aparece, el texto es libre** hasta el final.
- **Vale con cualquier gramática o esquema** de la petición, en todas las rutas. En `/v1/chat/completions`, llama.cpp ignora estos tres campos.
- **También dispara mientras el modelo piensa.**

**Se ignoran**, porque no cambian el texto o no hay nada que hacer: `cache_prompt` (la caché se reutiliza siempre), `id_slot`, `n_keep`, `return_progress` y `sse_ping_interval`.

### Adaptadores LoRA

Se cargan al arrancar, con `--lora` y `--lora-scaled`. Después cada texto puede llevar los suyos:

- **En una petición,** `"lora": [{"id": 0, "scale": 0.5}]`, en todas las rutas que generan. El que no se nombra queda apagado. Sin el campo, o con una lista vacía, valen las fuerzas del servidor.
- **Para todos,** `POST /lora-adapters` con la misma lista. Vale para las peticiones que lleguen después, hasta cargar otra vez el modelo. Aquí una lista vacía los apaga todos. Desde otra máquina pide clave, como [gestionar modelos](#modelos).
- **Los que no pueden cambiar** dan 400 si se les pide otra fuerza: los que traen tensores enteros (`modules_to_save`), tocan algo que no es una matriz o una que se lee en varias partes, o nombran partes que el modelo de texto no usa (como la visión). Tampoco cambian los de `dory2`.
- **Coste:** los textos con fuerzas distintas se generan a la vez, en una sola pasada. En los modelos de expertos, cada combinación necesita la suya. Lo ya leído solo se reutiliza entre textos con las mismas fuerzas.

#### Cargarlos en marcha

Con `--lora-dir CARPETA`, como en vLLM:

```sh
curl http://127.0.0.1:8080/v1/load_lora_adapter -H "Content-Type: application/json" -d '{"lora_name": "sql", "lora_path": "sql-lora"}'
curl http://127.0.0.1:8080/v1/completions -H "Content-Type: application/json" -d '{"model": "sql", "prompt": "SELECT"}'
curl http://127.0.0.1:8080/v1/unload_lora_adapter -H "Content-Type: application/json" -d '{"lora_name": "sql"}'
```

- **`lora_path`** es relativo a la carpeta, o absoluto dentro de ella. Lo que está fuera, también por un enlace, da 400 igual que lo que no existe. Sin `--lora-dir`, 403. Desde otra máquina piden clave, como [gestionar modelos](#modelos).
- **Con `"model": "sql"`** el texto lleva ese adaptador a fuerza 1, además de los del arranque con las suyas, en todas las rutas que generan. `/v1/models` los lista, con su modelo en `parent`.
- **Con `--lora-dir`, `model` cuenta:** un nombre que no es de un modelo ni de un adaptador da 404, en vez de responder el modelo solo.
- **Con varios modelos cargados,** `model` dice al cargar para cuál es. Al descargar un modelo se van sus adaptadores.
- **Al quitar uno,** los textos que ya lo usan acaban con él. Después, su nombre queda libre.
- **Dan 400** los que al arrancar serían un error, los que no podrían cambiar de fuerza, y `load_inplace`: quítalo y cárgalo otra vez.
- **`--cache-disk`** no guarda los textos con adaptadores cargados en marcha.

## Conversación

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "messages": [{"role": "user", "content": "Hola"}], "max_tokens": 100}'
```

Además de las comunes:

| Campo | Notas |
|---|---|
| `messages` | Obligatorio. `content` es un texto o una lista de partes `{"type": "text"}`. Imágenes y sonido son un error. `developer` pasa a ser `system` |
| `max_completion_tokens`, `max_tokens` | Sin ninguno, hasta llenar el contexto |
| `logprobs`, `top_logprobs` | `true`, y de 0 a 20 alternativas |
| `tools`, `tool_choice` | Funciones. `none`, `auto`, `required` o `{"type": "function", "function": {"name": ...}}`. Las dos últimas obligan con una gramática |
| `chat_template_kwargs` | Variables de la plantilla: `{"enable_thinking": false}` |
| `reasoning_format` | `auto` por defecto, o el de `--reasoning-format`. Dónde va [lo que piensa](#lo-que-piensa) |
| `add_generation_prompt` | `true` por defecto |
| `stream_options` | `{"include_usage": true}` |

La respuesta es la de OpenAI: `choices[].message.content`, o `tool_calls` con `finish_reason: "tool_calls"`; `finish_reason` `stop` o `length`; y `usage`, con los tokens que ya estaban en la caché en `prompt_tokens_details.cached_tokens`. En streaming, el texto y los [argumentos de las llamadas](#llamadas-en-streaming) salen según se escriben.

### Lo que piensa

Lo que el modelo escribe entre `<think>` y `</think>`, o entre las marcas de Ministral 3 y Gemma 4, va en `reasoning_content`, sin las marcas, y el resto en `content`. Una llamada escrita ahí no es una llamada. `reasoning_format` lo cambia, con los nombres de llama.cpp:

| | |
|---|---|
| `auto`, `deepseek` | Aparte |
| `none` | Dentro de `content`, como lo escribe el modelo |
| `deepseek-legacy` | Aparte, y en streaming dentro de `content` |

- **Si los tokens se acaban mientras piensa,** `content` queda vacío. Dale más, limita lo que [piensa](#límite-para-pensar) o apágalo con `enable_thinking`.
- **Con una gramática** que no espera, lo que el modelo escribe tras un `<think>` que abre la plantilla es todo `content`.
- **Hasta el 2-1-2027** iba siempre dentro de `content`: `--reasoning-format none` lo deja así.

**gpt-oss** escribe en canales, y sus marcas no salen nunca en la respuesta. `analysis` va en `reasoning_content`, aparte; `final` y los avisos antes de una llamada, en `content`. Devuelve los dos en el mensaje siguiente si sigue a una llamada. Su plantilla no admite a la vez un pensamiento y un texto junto a una llamada: se queda el pensamiento, como en llama.cpp.

**North Mini Code, Command R7B y Command A** ponen cada parte entre marcas, que tampoco salen: el pensamiento va en `reasoning_content`, y el texto en `content`. North no tiene `enable_thinking`, pero aquí vale también para él.

Si el modelo no trae plantilla, estas peticiones dan 400: usa `--template ARCHIVO` al arrancar.

## Conversación, forma de Responses

```sh
curl http://127.0.0.1:8080/v1/responses -H "Content-Type: application/json" -d '{
  "input": "Hola", "max_output_tokens": 100}'
```

El servidor no guarda nada: cada petición lleva la conversación entera, y los elementos de `output` se pueden devolver tal cual en `input`. Además de estos campos valen los comunes.

| Campo | Notas |
|---|---|
| `input` | Obligatorio. Un texto o una lista de mensajes, `reasoning`, `function_call` y `function_call_output`. Imágenes, archivos y otros elementos son un error |
| `instructions` | Mensaje de sistema, delante de `input` |
| `max_output_tokens` | Sin él, hasta llenar el contexto |
| `tools`, `tool_choice` | Funciones. `none`, `auto`, `required` o `{"type": "function", "name": ...}`; las dos últimas obligan con una gramática. `parallel_tool_calls: false` deja solo la primera llamada |
| `text.format` | `text`, `json_object` o `json_schema` |
| `reasoning.effort` | Da `enable_thinking` a la plantilla: `false` con `none` y `true` con los demás |

La respuesta es la de OpenAI. Lo que el modelo escribe entre `<think>` y `</think>`, entre las marcas de Ministral 3, Gemma 4 y Cohere o en el canal `analysis` de gpt-oss, sale en un elemento `reasoning`. `status` es `incomplete` si se acaban los tokens o el contexto. En streaming, el texto y los [argumentos de las llamadas](#llamadas-en-streaming) salen según se escriben.

Se ignoran `model` (salvo con [varios](#varios-a-la-vez)), `store`, `truncation` (lo que no cabe es un error), `strict`, `text.verbosity`, `context_management` y el razonamiento cifrado. Son un error `previous_response_id`, `conversation`, `prompt`, `background`, `moderation`, los logprobs y las herramientas que no son funciones, como `web_search`.

## Conversación, forma de Anthropic

```sh
curl http://127.0.0.1:8080/v1/messages -H "Content-Type: application/json" -d '{
  "messages": [{"role": "user", "content": "Hola"}], "max_tokens": 100}'
```

El cliente oficial funciona con `base_url="http://127.0.0.1:8080"` y la clave de `--api-key`, o cualquiera si no hay. Además de estos campos valen los comunes: con ese cliente van en `extra_body`.

| Campo | Notas |
|---|---|
| `messages` | Obligatorio. Bloques `text`, `thinking`, `tool_use` y `tool_result`. El último no puede ser del asistente. Imágenes, documentos y otros bloques son un error |
| `system` | Un texto o una lista de bloques de texto |
| `max_tokens` | Sin él, hasta llenar el contexto |
| `stop_sequences` | Hasta 16 |
| `tools`, `tool_choice` | Las que ejecuta el cliente. `auto`, `any`, `tool` o `none`; `any` y `tool` obligan con una gramática. `disable_parallel_tool_use` deja solo la primera llamada |
| `output_config.format` | `{"type": "json_schema", "schema": ...}` |
| `thinking` | Da `enable_thinking` a la plantilla: `false` con `disabled` y `true` con los demás. `budget_tokens` es el [límite para pensar](#límite-para-pensar) |

La respuesta es la de Anthropic, con `stop_reason` `end_turn`, `max_tokens`, `stop_sequence`, `tool_use` o `model_context_window_exceeded`. Lo que el modelo escribe entre `<think>` y `</think>`, entre las marcas de Ministral 3, Gemma 4 y Cohere o en el canal `analysis` de gpt-oss, sale en un bloque `thinking`, con la firma vacía. En streaming, el texto y los [argumentos de las llamadas](#llamadas-en-streaming) salen según se escriben.

Se ignoran `model` (salvo con [varios](#varios-a-la-vez)), `metadata`, `cache_control` (la caché es automática), `output_config.effort`, `strict` y `defer_loading` de las herramientas, `is_error` de los resultados y los bloques `redacted_thinking`. Son un error `mcp_servers`, `container` y las herramientas que ejecuta Anthropic.

## Texto, forma de OpenAI

`POST /v1/completions`. `prompt` es un texto, una lista de tokens o una lista de cualquiera de los dos (hasta 128 textos por petición, contando `n`). `max_tokens` es 16 por defecto, como en OpenAI. `logprobs` va de 0 a 5. Un `best_of` mayor que `n` es un error. llama.cpp no admite estas dos:

- **`echo`** pone el prompt delante del texto. Con `logprobs` da también los del prompt, siempre los del modelo, sin `logit_bias` ni penalizaciones; el primer token tiene `null`. Entonces lee el prompt entero, aunque esté en la caché, de 128 en 128 tokens. Con `suffix` y `logprobs` a la vez es un error.

  Es lo que usa [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) para puntuar respuestas:

  ```sh
  lm_eval --model local-completions --tasks arc_easy --batch_size 4 \
    --model_args model=x,base_url=http://127.0.0.1:8080/v1/completions,tokenizer=HuggingFaceTB/SmolLM2-135M
  ```

  Con ese modelo sin cuantizar y 40 preguntas da lo mismo que con transformers. Un `Q8_0` se aparta más: en la CPU se redondean también las activaciones.
- **`suffix`** es lo que va después del hueco, y `prompt` lo que va antes. Usa los tokens del modelo para esto (FIM); si no los tiene, da 501. No se recorta: tiene que caber. Para añadir otros archivos está [`/infill`](#infill).

## Texto, forma de llama.cpp

```sh
curl http://127.0.0.1:8080/completion -d '{"prompt": "La capital de Francia es", "n_predict": 32}'
```

`prompt` es un texto, una lista que mezcla textos y tokens (un solo prompt), una lista de prompts, o `{"prompt_string": texto}`. Además de las comunes:

| Campo | Notas |
|---|---|
| `n_probs`, `logprobs` | Alternativas de cada token, hasta 1000. Salen en `completion_probabilities` |
| `post_sampling_probs` | Con `n_probs`, las probabilidades con las que se eligió el token, después de todos los pasos: `prob` y `top_probs` en vez de `logprob` y `top_logprobs`. Con `temperature` 0 es un solo token, con 1. Con gramática, solo salen los que ella permite |
| `return_tokens` | Los ids en `tokens`. En un stream van siempre |
| `timings_per_token` | `timings` en cada parte del stream |
| `response_fields` | Solo estos campos en la respuesta final: `["content", "generation_settings/n_predict"]` |

`n_predict: 0` lee el prompt y no escribe nada.

La respuesta:

| Campo | Qué es |
|---|---|
| `content`, `tokens` | El texto y, si se piden, sus ids |
| `stop_type` | `eos`, `limit` o `word`; con `word`, cuál en `stopping_word` |
| `tokens_predicted`, `tokens_evaluated`, `tokens_cached` | Tokens escritos, del prompt y la suma |
| `truncated` | Si paró por llenar el contexto |
| `generation_settings` | Las opciones que se usaron, con la semilla |
| `timings` | `cache_n`, `prompt_n`, `prompt_ms`, `predicted_n`, `predicted_ms` y sus velocidades |
| `prompt`, `model`, `index`, `has_new_line`, `stop` | |
| `id_slot` | Siempre -1 |

Con varios textos, la respuesta es una lista.

### `/infill`

Rellena entre `input_prefix` e `input_suffix`, los dos obligatorios. `prompt` se añade tras el prefijo, e `input_extra` es una lista de `{"filename": ..., "text": ...}` con otros archivos. Admite las opciones de `/completion`. Alrededor del cursor lee como mucho 2048 tokens, o medio contexto si es menos; lo que sobra se corta. Si el modelo no tiene tokens para esto (FIM), da 501.

## Vectores de textos

`/v1/embeddings`, con un modelo de embeddings (BERT, NeoBERT, Jina, Nomic Embed, ModernBERT, Sentence-T5, EmbeddingGemma, Qwen3-Embedding...):

```sh
curl http://127.0.0.1:8080/v1/embeddings -d '{"input": ["hola", "adiós"]}'
```

| Campo | Qué hace |
|---|---|
| `input` (o `content`) | Un texto, una lista de tokens, o una lista de hasta 2048 de cualquiera de los dos. Los tokens se leen tal cual, sin añadir los de los extremos |
| `encoding_format` | `float` o `base64` (`f32` en little endian) |
| `dimensions` | Solo los primeros valores, normalizados después. Úsalo con modelos entrenados para eso; llama.cpp no lo tiene |
| `embd_normalize` | 2 (por defecto): longitud 1. -1: sin normalizar. 0: el valor mayor es 32760. Otro: norma p |

- **De qué estados sale el vector** (`mean`, `cls` o `last`) lo dice el archivo. Si no lo dice, hace falta `--pooling`; sin él, `/v1/embeddings` responde 400.
- **Prefijos:** el servidor no los añade. Los que pida el modelo (`query: `, `search_document: `...) van en el texto.
- **Un texto más largo que el contexto es un error**, no se recorta.
- `/embedding` responde `[{"index", "embedding": [[...]]}]`. Con `--pooling none`, o si no hay otro, da un vector por token, sin normalizar.
- Con un adaptador que nombra la petición, o con la fuerza de los de `--lora` cambiada, responde 501.
- Los modelos que solo leen responden 501 a las rutas que escriben.
- **T5 hace las dos cosas:** aquí da el vector de su encoder, y en `/v1/completions` y `/completion` escribe la respuesta al `prompt`. Con él son un 400 `echo`, un prompt más largo de lo que lee (512 tokens en los publicados) y el token con que empieza sus respuestas. No tiene plantilla de chat, así que `/v1/chat/completions` también.

## Ordenar textos

`/v1/rerank`, con un modelo que puntúa pares (bge-reranker, los cross-encoder de BERT, ModernBERT o RoBERTa, el reranker v1 de Jina desde su directorio, y Qwen3-Reranker en GGUF):

```sh
curl http://127.0.0.1:8080/v1/rerank -d '{"query": "¿Capital de Francia?", "documents": ["París", "Berlín"], "top_n": 1}'
```

Responde `results`, de más a menos `relevance_score`, con el `index` de cada documento. Con `texts` en lugar de `documents` responde como Text Embeddings Inference: una lista con `index`, `score` y, con `return_text`, `text`.

- **La puntuación es la del modelo, sin pasar por una sigmoide**, como en llama.cpp. En Qwen3-Reranker es una probabilidad.
- **El par se escribe como en transformers:** con el separador del final y, en BERT, con el segundo texto marcado como tal. llama.cpp omite las dos cosas si el GGUF no trae plantilla, así que puntúa distinto.

## Clasificar textos

`/classify`, con un modelo que distingue varias clases (sentimiento, toxicidad, NLI...):

```sh
curl http://127.0.0.1:8080/classify -d '{"input": ["Me encanta", "Es horrible"]}'
```

`input` es como en `/v1/embeddings`. En una lista, un elemento `["premisa", "hipótesis"]` es un par de textos. Responde `data`, con `index`, `label` (la clase más probable), `num_classes` y `probs` para cada texto, y `labels`, con los nombres en el orden de `probs`.

- **Las probabilidades suman 1**, salvo si el modelo admite varias clases a la vez (`problem_type: multi_label_classification`): ahí cada una va por su cuenta.
- **Los GGUF de llama.cpp no dicen si admite varias a la vez,** y se leen como de una sola. Los de `convert` sí lo guardan.
- `/v1/embeddings` y `/v1/rerank` responden 501 con estos modelos, y `/classify` con los demás.

## Tokens

| Ruta | Petición | Respuesta |
|---|---|---|
| `/tokenize` | `content`; `add_special` (`false`), `parse_special` (`true`), `with_pieces` (`false`) | `{"tokens": [1, 2]}`, o `[{"id": 1, "piece": "a"}]`. Un trozo que no es UTF-8 sale como lista de bytes |
| `/detokenize` | `tokens` | `{"content": texto}` |
| `/apply-template` | Como una conversación | `{"prompt": texto}` |
| `/v1/chat/completions/input_tokens` | Como una conversación | `{"object": "response.input_tokens", "input_tokens": 12}` |

## Streaming

Con `"stream": true` llegan líneas `data: {...}` separadas por una vacía.

- **OpenAI:** la primera parte de una conversación lleva el `role`, la última el `finish_reason`, y cierra `data: [DONE]`.
- **Responses:** cada evento lleva también su línea `event:` y su `sequence_number`, de `response.created` a `response.completed` o `response.incomplete`. No hay `[DONE]`.
- **Anthropic:** cada evento lleva también su línea `event:`, de `message_start` a `message_stop`. No hay `[DONE]`.
- **llama.cpp:** cada parte lleva `"stop": false`; la última, `"stop": true` con los datos finales y `content` vacío. No hay `[DONE]`.

Un error a mitad llega como `data: {"error": ...}`, como `event: response.failed` en Responses o como `event: error` en la forma de Anthropic, y corta el stream. Si el cliente cierra la conexión, su texto se cancela.

## Errores

```json
{"error": {"message": "...", "type": "invalid_request_error", "param": null, "code": null}}
```

En las rutas de OpenAI `code` es `null` o un texto (`invalid_api_key`, `context_length_exceeded`); en las de llama.cpp, el número del estado. Las de Anthropic dan `{"type": "error", "error": {"type": "invalid_request_error", "message": "..."}}`.

| Estado | Cuándo |
|---|---|
| 400 | Opción inválida o no admitida, gramática que ningún texto cumple, prompt que no cabe en el contexto |
| 401 | Falta la clave o es otra |
| 403 | Página web de otro sitio, otro nombre en `Host`, o gestionar modelos desde fuera sin clave |
| 404, 405 | Ruta, modelo o descarga que no existe, o modelo sin cargar si puede haber varios (`model_not_found`); método que no es el suyo |
| 409 | Otro modelo se está cargando, borrar el cargado, descargar lo que ya está |
| 408, 413, 431 | Petición que tarda más de 30 s en llegar, cuerpo de más de 32 MiB, cabeceras de más de 64 KiB o más de 100 |
| 500 | Falló al generar, o ningún token puede seguir a lo escrito según la gramática |
| 501 | Ruta de llama.cpp que no está, o `/infill` sin tokens FIM |
| 502 | Hugging Face o `curl` fallan |
| 503 | Sin modelo cargado o cargándose (`model_not_loaded`), más de 512 conexiones, o `fail_on_no_slot` sin huecos |

Las peticiones que no caben en `--parallel` no fallan: esperan su turno.

## Caché de los modelos recurrentes

Qwen3.5, Qwen3-Next, Qwen4, Dory 2.0, Mamba 1 y 2, RWKV 7, Granite 4 H, Falcon-H1, Jamba, LFM2 y LFM3 resumen lo leído en un estado y no pueden volver a cualquier posición. El servidor guarda copias del estado y sigue desde la última que valga:

- **Al final de la conversación recibida,** antes de lo que abre la respuesta. Así no se relee aunque la plantilla quite el razonamiento de la respuesta en el turno siguiente. Vale en las tres formas de conversación.
- **Al final del sistema y las herramientas,** en las tres formas de conversación, si son 16 tokens o más. Así otra conversación con los mismos sigue desde ahí.
- **Cada 4096 tokens.** Son las únicas en `/completion`, `/infill` y `/v1/completions`.

Hay 8 por hueco como mucho: se quedan la del sistema y las últimas. Están en la memoria del dispositivo. En Qwen3.5, cada una ocupa 1,07 MiB por capa de atención lineal con 16 cabezas de 128 × 128: unos 19 MiB con 18 de esas capas. Los de 4B y 35B-A3B tienen 32 cabezas, el doble por capa: unos 64 MiB en el segundo, con 30 capas (calculado, no medido). La lectura se corta en esas posiciones, y eso cuesta hasta dos pasos más por petición.

## Conversaciones que pierden su hueco

Hay `--parallel` huecos, y cada uno recuerda lo último que leyó. Cuando otra petición ocupa el de una conversación, lo leído se copia a la RAM, y si la conversación vuelve sigue desde ahí en vez de leerse entera. Vale para cualquier petición que empiece igual y con los mismos adaptadores.

- **Límite:** el de [`--cache-ram`](CLI.md#servidor). Al llenarse salen las usadas hace más tiempo. Una que no cabe sola no se guarda.
- **Tamaño:** el de sus claves y valores, sin el sitio reservado para crecer. En los modelos recurrentes se guardan también las copias del estado.
- **Se pierden** al cambiar de modelo y al apagar el servidor, salvo con [`--cache-disk`](#conversaciones-en-disco).

## Trozos del medio del prompt

Un prompt sigue desde donde deja de ser igual a uno ya leído. Con `n_cache_reuse` se aprovecha además lo que venía detrás, en trozos de al menos esos tokens: por ejemplo, al quitar los mensajes viejos de una conversación larga, o al cambiar la fecha que hay antes de un documento. Lo nuevo se lee en su sitio. Se apaga con 0, que es lo que hay sin decir nada, y [`--cache-reuse`](CLI.md#servidor) lo pone para todas las peticiones.

- **La respuesta puede cambiar.** Los trozos se leyeron con el texto que ya no está, y algo de él les queda. Por eso hay que pedirlo. Es así también en llama.cpp.
- **No lo uses si lo de detrás depende de lo que cambia.** Los trozos conocen lo que había antes, no lo que hay ahora: el modelo puede mezclar los dos.
- **Va más allá que llama.cpp,** que solo aprovecha lo que hay detrás de algo que se quita. Si se cambia por otra cosa, lee todo desde ahí.
- **Hasta 16 cambios por prompt.** Lo que hay detrás del siguiente se lee.
- **Solo afecta a quien lo pide.** Lo que se leyó así no lo usan las demás peticiones, y no se guarda en el disco. En llama.cpp sí lo usan.
- **El mínimo real es 16,** aunque se pida menos.
- **Los trozos van en el mismo orden** en los dos textos, y se toman de uno solo de los ya leídos, el que más ahorre.
- **No hace nada** en los modelos recurrentes (los de [arriba](#caché-de-los-modelos-recurrentes)), en Hunyuan, ni con escala de posiciones `dynamic`: se lee todo, sin error. Tampoco con `cache_prompt: false`.

## Llamadas en streaming

Con herramientas, el nombre de la función sale en cuanto empiezan sus argumentos, y estos según se escriben, sin los blancos de alrededor. Vale igual para `/v1/chat/completions`, `/v1/responses` y `/v1/messages`.

- **Una llamada puede quedar a medias:** si se acaban los tokens o el modelo escribe un JSON roto, el cliente ya ha recibido el principio. El final no es entonces `tool_calls` ni `tool_use`, sino `length`, `stop` o el que toque, y en `/v1/responses` el elemento queda `incomplete`. No la ejecutes. Sin streaming, eso sale como texto.
- **Salen enteras de una vez** las llamadas que ponen los argumentos antes del nombre o como un texto, y las que no llevan `<tool_call>` ni `[TOOL_CALLS]` cuando `tool_choice` es `auto`: hasta el final no se sabe si son una llamada.
- **También salen enteras** las que no van en JSON con su nombre, sino como las escribe cada familia: Qwen3-Coder, Qwen3.5 y LFM3, GLM, DeepSeek, Kimi K2, MiniMax M2, Mistral, Ministral 3, Gemma 4, gpt-oss, Cohere (North, Command R7B y A) y LFM2. Si no se pueden leer, son texto.
- **Los argumentos sin comillas** de Qwen, GLM y MiniMax toman el tipo que dice el esquema de la herramienta: `0042` es un texto si pide `string`.
- **LFM2:** la plantilla de muchos de sus GGUF olvida las llamadas ya hechas. Se añaden al texto de la respuesta, como las escriben las plantillas nuevas de Liquid AI.
- **Una marca citada como texto** (`usa <tool_call> para...`) no detiene lo que sigue.

## Conversaciones en disco

Con `--cache-disk CARPETA`, lo leído de cada conversación se guarda en un archivo. Tras reiniciar el servidor, una petición que empiece igual sigue desde ahí en vez de leerse entera.

- **Cuándo se escribe:** tras 2 segundos sin peticiones, al cambiar de modelo, o cuando una conversación sale de la RAM y el disco está libre. Si el servidor se cierra antes, lo último se pierde y se vuelve a leer.
- **Solo desde 256 tokens,** y solo se lee si ahorra al menos otros tantos.
- **Tamaño:** el de las claves y valores. Cada turno escribe la conversación entera y borra el archivo del anterior: cuenta con ello en un SSD. Al pasar de `--cache-disk-max` se borran las usadas hace más tiempo.
- **Los demás textos no esperan al disco,** salvo por la copia desde la tarjeta gráfica, que se hace cuando no hay peticiones.
- **Un archivo vale para el mismo modelo, adaptadores, dispositivo, `--quant`, `--dtype`, `--cache` y versión.** Con otra cosa no se usa. Copiar el modelo o cambiarle la fecha también lo invalida.
- **Un archivo dañado se borra con un aviso** y el texto se vuelve a leer. La suma detecta daños, no a alguien que quiera engañar: no uses una carpeta donde escriban otros.
- **Los archivos llevan la conversación sin cifrar.** La carpeta, si la crea el servidor, solo la puede abrir su usuario (en Linux y macOS).
- No están las rutas `/slots/N?action=save` de llama.cpp.

## Modelo borrador

Con `serve -m GRANDE --draft PEQUEÑO`, y lo mismo en `generate` (o `-hfd AUTOR/MODELO` para bajarlo de Hugging Face), el pequeño adelanta hasta `--draft-tokens` tokens de cada texto que se está escribiendo, y el grande los lee todos en el mismo paso. Un adelanto vale si coincide con el token que el grande saca de sus propias probabilidades.

- **El texto es el mismo que sin él,** con cualquier muestreo, gramática, herramienta o adaptador. Un paso con más filas puede redondear distinto la última cifra en algún dispositivo, y eso cambiaría un token muy de vez en cuando.
- **Cuántos adelanta se decide en cada paso,** de 0 a `--draft-tokens`: los que den más tokens por segundo, con el tiempo medido de los pasos anteriores y lo que se acertó en cada posición. Uno de cada 32 segundos, más o menos, se va en probar otra cantidad, por si algo ha cambiado. Por eso el número de adelantos no es igual en dos ejecuciones; el texto, sí.
- **Compensa si acierta mucho y es mucho más pequeño.** `/metrics`, o `generate` al acabar, dice cuántos tokens adelanta y cuántos valen. Con varios textos a la vez ahorra menos.
- **Los dos modelos deben tener los mismos tokens,** salvo hasta 128 al final. No va con modelos recurrentes. Lo contrario es un error al cargar.
- **Es del modelo de `-m`:** los que se cargan después van sin él.
- Usa el mismo dispositivo, `--quant` y `--cache` que el grande. Relee la conversación si esta cambia de hueco.

### Adelantar sin otro modelo

Con `--spec-type ngram-simple`, en `serve` y en `generate`, los adelantos salen del propio texto: se buscan sus últimos 12 tokens más atrás, también en el prompt, y se propone lo que vino después la última vez, hasta 48 tokens. Sirve para textos que copian: corregir código, citar o extraer datos. Va apagado si no se pide.

- **El texto es el mismo que sin ello,** y cuántos se adelantan se decide igual que con un modelo borrador. Si no hay nada repetido, no cuesta nada.
- **Los tamaños** se cambian con `--spec-ngram-simple-size-n` y `--spec-ngram-simple-size-m`. A diferencia de llama.cpp, también se proponen continuaciones más cortas que lo buscado.
- **No va con `--draft` ni con modelos recurrentes:** son un error al arrancar o al cargar. Vale para todos los modelos que cargue el servidor.

## Cuando se acaba la memoria del dispositivo

No se para el servidor ni se pierde lo leído. Por este orden:

1. **Se vacía el [modelo borrador](#modelo-borrador),** si lo hay, y descansa hasta que acabe un texto.
1. **Salen las conversaciones que nadie usa,** a la RAM si caben en `--cache-ram`.
2. **La petición más nueva vuelve a la cola** hasta que acabe otra. Con sitio en la RAM sigue desde donde estaba; sin él, relee.
3. **La que queda sola lee en trozos cada vez menores,** que necesitan menos memoria.
4. **Si ni así cabe, falla ella sola** y se sigue con las demás.

En los modelos recurrentes, las peticiones del paso que se cortó vuelven a la última copia del estado.

## Métricas

`/metrics` está siempre, sin `--metrics`, y pide la clave si hay una. Los totales son desde que arrancó el servidor, aunque cambie el modelo. Todos los nombres llevan delante `llamacpp:`.

| Nombre | Qué es |
|---|---|
| `prompt_tokens_total`, `prompt_tokens_cached_total` | Tokens de prompt leídos, y los que ya estaban en la caché |
| `prompt_seconds_total` | Tiempo de los pasos que leen prompts |
| `tokens_predicted_total` | Tokens escritos, sin contar el que acaba el texto |
| `tokens_predicted_seconds_total` | Tiempo escribiendo, sumado por cada texto: con varios a la vez pasa del que da el reloj |
| `n_decode_total` | Pasos del modelo |
| `spec_decode_num_draft_tokens_total`, `spec_decode_num_accepted_tokens_total` | Tokens adelantados, y los que valieron |
| `n_tokens_max` | Tokens del texto más largo, con su prompt |
| `prompt_tokens_seconds`, `predicted_tokens_seconds` | Tokens por segundo **desde la petición anterior a `/metrics`**; el segundo, de un solo texto. Con varios que preguntan, usa `rate()` con los totales |
| `requests_processing`, `requests_deferred` | Textos con hueco, y los que esperan uno |
| `n_busy_slots_per_decode` | Media de textos en cada paso |

Los tokens adelantados son 0 sin [modelo borrador](#modelo-borrador) ni `--spec-type ngram-simple`.

## Diferencias con llama-server

- Los modelos de [difusión de texto](ARQUITECTURAS.md#difusión-de-texto) funcionan en todas las rutas que escriben; `llama-server` no los admite. Sin límite de tokens, la respuesta es de 128 como mucho.
- La misma semilla no da el mismo texto: el generador de números es otro. Con `temperature: 0` sí se pueden comparar.
- Con `--models-dir`, `llama-server` carga el modelo que nombra cada petición, hasta 4. Aquí hacen falta `--models-autoload` y `--models-max 4`.
- `-c` es el contexto de **cada** texto, no el total que se reparte entre los huecos.
- `/slots` no da los parámetros de cada texto, `/props` no se puede cambiar y los huecos no se guardan con `action=save`: hay [otra forma](#conversaciones-en-disco).
- `/metrics` cuenta lo escrito en cada paso, no al acabar cada texto, y `n_tokens_max` es un `gauge`.
- En `/v1/responses`, una herramienta que no es una función es un error; llama.cpp la quita sin decirlo a quien la pide.
- En `/v1/messages`, parar por un texto de `stop_sequences` da `stop_sequence`, como en Anthropic; llama.cpp da `end_turn`.
- Donde el README de llama.cpp y su código no coinciden, se sigue el código.
