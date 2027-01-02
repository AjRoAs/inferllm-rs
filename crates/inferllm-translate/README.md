# inferllm-translate

Traduce texto **sin conexión**, en Rust puro sobre [forja-rs](https://github.com/AjRoAs/forja-rs). Es la orden `translate` de [inferllm-rs](../../README.md); antes era el proyecto translate-rs. Hay tres modelos para elegir:

| Para | `--model` | Tamaño | Idiomas |
|---|---|---:|---|
| **Rapidez** (por defecto) | `opus-mt-es-en`, `opus-mt-en-es` | 0,3 GB cada uno | un par por modelo |
| **Calidad**, glosario y contexto | `index-translate-2b` | 4,6 GB | 150 |
| **Idiomas poco comunes** | `madlad400-3b-mt` | 11,8 GB | más de 400 |

También funciona `hy-mt2-1.8b`, que en español queda por detrás de Index-Translate. De español a inglés, MADLAD-400 está a su altura, pero pide el doble de memoria ([comparación](docs/RESULTADOS.md)).

- **Misma traducción que transformers**, token a token en `f32` ([resultados](docs/RESULTADOS.md)).
- **Conserva el documento:** líneas, párrafos, listas, sangrías y bloques de código.
- **No toca** URL, correos, etiquetas HTML, `código`, `{variables}`, @menciones, #etiquetas, nombres de archivo ni las marcas que le digas.
- **Glosario:** `red=grid` sale siempre como `grid`, con cualquier modelo.
- **Vigila los números:** pasa `1.234,5` a `1,234.5`, corrige los que el modelo copia mal y avisa si falta alguno.

## Empezar

```sh
# Desde la raíz de inferllm-rs
cargo build --release
crates/inferllm-translate/scripts/download-models.sh   # es→en y en→es, a ~/.local/share/translate-rs
target/release/inferllm-rs translate --from es --to en "Hola, mundo."

# Con más calidad, en la GPU:
crates/inferllm-translate/scripts/download-models.sh ~/.local/share/translate-rs index-translate-2b
target/release/inferllm-rs translate -m index-translate-2b --device cuda:0 --quant q8_0 -f es -t en "Hola, mundo."
```

## Usar

```sh
inferllm-rs translate --from es --to en -i carta.txt -o letter.txt
cat notas.md | inferllm-rs translate --from en --to es
inferllm-rs translate -f es -t en --keep "Manzana Azul" "Manzana Azul abre hoy."
inferllm-rs translate -f es -t en --glossary red=grid --glossary terminos.txt -i informe.md
inferllm-rs translate -m index-translate-2b -f es -t en --context 3 -i cuento.txt
```

| Opción | Para qué |
|---|---|
| `--keep TÉRMINO` | Marca o nombre que no se traduce. Se puede repetir |
| `--glossary G` | Término con traducción obligatoria, `red=grid`, o un archivo con uno por línea. Se puede repetir |
| `--context N` | El modelo ve las N líneas anteriores al traducir cada una. Tarda el doble. Solo Index-Translate y Hy-MT2 |
| `--join-lines` | El texto viene cortado a un ancho fijo: une las líneas de cada párrafo |
| `--device cuda:0` | GPU. `--devices` lista las que hay (`gpu:0` es Vulkan, Metal o DX12) |
| `--quant q8_0` | Pesos cuantizados, en cualquier formato de forja: menos memoria y, en CPU, más rápido, con alguna palabra distinta. `--fast` es lo mismo que `--quant q8_0` |
| `--dtype f16` | Tipo de los pesos y de los productos: `f32` (por defecto), `f16` o `bf16` |
| `--model opus-mt-tc-big-en-es` | Otro modelo. El grande en→es traduce mejor y va más lento |
| `--sentences` | Una frase por línea, tal como sale del modelo |

`--help` las lista todas. Los modelos se buscan en `--models`, en `$TRANSLATE_RS_MODELS` o en `~/.local/share/translate-rs`.

**Otros idiomas:** con `index-translate-2b` y `madlad400-3b-mt` basta con cambiar `--from` y `--to` (`ca`, `eu`, `gn`...). También debería servir cualquier `opus-mt-XX-YY` de Hugging Face con un solo idioma de destino, si se copia su carpeta. Las reglas de números y abreviaturas son solo de español e inglés.

## Desde otro programa

`inferllm-rs translate serve` se queda abierto con el modelo en memoria. Lee un trabajo por línea y contesta con líneas de JSON:

```json
{"id": 1, "model": "/ruta/opus-mt-es-en", "from": "es", "to": "en", "text": "Hola", "glossary": ["red=grid"], "keep": ["Manzana Azul"], "context": 0}
```

- Avisos, con su `id`: `loading`, `step` por cada lote de frases, y `done` o `error`. Sin él, `ready` al arrancar y `memory` tras cada trabajo.
- `done` trae `result`: `{"text": "Hello", "warnings": []}`, con los números que faltan en `warnings`.
- `step` vuelve a empezar si hay frases que traducir otra vez: las que pierden una marca, o todas con `context`.
- Si un trabajo falla, sigue con el siguiente. Otro `model` suelta el anterior; otros idiomas, no. Acaba al cerrarse la entrada; para cancelar hay que cerrar el proceso.

`inferllm-rs translate list [DIR...]` escribe en JSON los modelos que hay en esas carpetas, con sus idiomas y los campos que admite cada uno. Un Qwen3.5 solo sale si su nombre dice `translate`.

## Como biblioteca

```rust
use inferllm_translate::{Glossary, Options, Translator};

let setup = forja::Setup::default(); // dispositivo, tipos y cuantización
let dir = std::path::Path::new("modelos/opus-mt-es-en");
let t = Translator::open(dir, "es", "en", &setup)?;
let glossary = Glossary::new([("red".to_string(), "grid".to_string())]);
let out = t.translate("Hola, mundo.", &Options { glossary, ..Options::default() })?;
println!("{}", out.text); // y out.warnings: números que faltan
```

## Cómo protege las cosas

1. Separa el texto en líneas y frases.
2. Cambia cada parte protegida por una marca (`XYZ`) y traduce.
3. Si el modelo pierde la marca, prueba con otra (`[0]`).
4. Si también la pierde, traduce por separado lo que hay alrededor. La frase puede quedar peor, pero **la parte protegida sale siempre intacta**.

Con los números elige, entre las 4 mejores traducciones, la primera que los tiene todos.

**El glosario** va por el mismo camino: la marca se cambia por la traducción que has dado. A Index-Translate y Hy-MT2 primero se les pide que usen el término, y así lo encajan en la frase (plurales, artículos). Solo si no lo hacen se recurre a las marcas.

## Límites

- **OPUS-MT y MADLAD-400 traducen cada frase sola:** no ven la anterior, así que pueden equivocarse de género o de sujeto. Con Index-Translate, `--context` lo arregla a veces: de 16 frases ambiguas acierta 10, y 7 sin él.
- **Index-Translate y Hy-MT2 van de párrafo en párrafo y de uno en uno**, sin lotes: en textos largos son mucho más lentos que los otros.
- **Idiomas con pocos textos:** el guaraní sale flojo, y el quechua no sirve con ningún modelo.
- **Glosario:** el término se busca como palabra entera, tal como lo escribes (la primera letra puede ir en mayúscula). `red` no encuentra `redes`: añade las dos.
- **Marcas:** solo se protegen las de `--keep` y las que llevan ®, ™ o ©. «Manzana Azul» sin `--keep` se traduce.
- **Los números de más no se avisan**, solo los que faltan.
- **Las frases largas** (256 tokens; 384 en Index-Translate y Hy-MT2) se parten por la puntuación más cercana al centro.
- **OPUS-MT con varios idiomas de destino** (`>>spa<<`): sin soporte.

## Piezas

| Archivo | Qué hace |
|---|---|
| `src/marian.rs`, `src/t5.rs` | OPUS-MT y MADLAD-400: el transformer y la lectura del modelo |
| `src/llm.rs`, `languages.rs` | Lo que se pide a Index-Translate y Hy-MT2; los ejecuta [inferllm-core](../inferllm-core) |
| `src/seq2seq.rs` | Lo que la búsqueda necesita de un modelo |
| `src/search.rs` | Búsqueda por haces, con las reglas de transformers |
| `src/translator.rs` | Tokens y lotes |
| `src/cli.rs` | Las opciones de `inferllm-rs translate` |
| `src/document.rs`, `text.rs`, `protect.rs`, `glossary.rs`, `numbers.rs` | Documento, frases, partes protegidas, glosario y números |
| [`../spm`](../spm) | SentencePiece (unigram y BPE), sin dependencias y sin forja: sirve para otros proyectos |

`cargo test -p inferllm-translate -p spm` no descarga nada: usa modelos diminutos y prueba todos los dispositivos visibles, o los de `TRANSLATE_RS_TEST_DEVICES=cpu,cuda:0`. Para repetir las medidas, ver [docs/RESULTADOS.md](docs/RESULTADOS.md).

## Licencias

Todos los modelos permiten uso comercial; OPUS-MT pide atribución: ver [docs/LICENCIAS.md](docs/LICENCIAS.md).
