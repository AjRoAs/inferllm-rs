# translate-rs

Traduce texto **sin conexión**, en Rust puro sobre [forja-rs](../forja-rs). Usa los modelos **OPUS-MT** (Marian): uno por par de idiomas, unos 300 MB cada uno, rápidos en CPU.

- **Misma traducción que transformers**, token a token ([resultados](docs/RESULTADOS.md)).
- **Conserva el documento:** líneas, párrafos, listas, sangrías y bloques de código.
- **No toca** URL, correos, etiquetas HTML, `código`, `{variables}`, @menciones, #etiquetas, nombres de archivo ni las marcas que le digas.
- **Vigila los números:** pasa `1.234,5` a `1,234.5`, corrige los que el modelo copia mal y avisa si falta alguno.

## Empezar

```sh
cargo build --release
scripts/download-models.sh            # es→en y en→es, a ~/.local/share/translate-rs
target/release/translate-rs --from es --to en "Hola, mundo."
```

`forja-rs` tiene que estar al lado, en `../forja-rs`.

## Usar

```sh
translate-rs --from es --to en -i carta.txt -o letter.txt
cat notas.md | translate-rs --from en --to es
translate-rs -f es -t en --keep "Manzana Azul" "Manzana Azul abre hoy."
```

| Opción | Para qué |
|---|---|
| `--keep TÉRMINO` | Marca o nombre que no se traduce. Se puede repetir |
| `--join-lines` | El texto viene cortado a un ancho fijo: une las líneas de cada párrafo |
| `--device cuda:0` | GPU. `--devices` lista las que hay (`gpu:0` es Vulkan, Metal o DX12) |
| `--quant q8_0` | Pesos cuantizados, en cualquier formato de forja: menos memoria y, en CPU, más rápido, con alguna palabra distinta. `--fast` es lo mismo que `--quant q8_0` |
| `--dtype f16` | Tipo de los pesos y de los productos: `f32` (por defecto), `f16` o `bf16` |
| `--model opus-mt-tc-big-en-es` | Otro modelo. El grande en→es traduce mejor y va más lento |
| `--sentences` | Una frase por línea, tal como sale del modelo |

`--help` las lista todas. Los modelos se buscan en `--models`, en `$TRANSLATE_RS_MODELS` o en `~/.local/share/translate-rs`.

**Otros idiomas:** cualquier `opus-mt-XX-YY` de Hugging Face con un solo idioma de destino debería servir si se copia su carpeta. Solo están probados los de español e inglés. Las reglas de números y abreviaturas también son solo de esos dos.

## Como biblioteca

```rust
use translate_rs::{Language, Options, Translator};

let setup = forja::Setup::default(); // dispositivo, tipos y cuantización
let dir = std::path::Path::new("modelos/opus-mt-es-en");
let t = Translator::open(dir, Language::Spanish, Language::English, &setup)?;
let out = t.translate("Hola, mundo.", &Options::default())?;
println!("{}", out.text); // y out.warnings: números que faltan
```

## Cómo protege las cosas

1. Separa el texto en líneas y frases.
2. Cambia cada parte protegida por una marca (`XYZ`) y traduce.
3. Si el modelo pierde la marca, prueba con otra (`[0]`).
4. Si también la pierde, traduce por separado lo que hay alrededor. La frase puede quedar peor, pero **la parte protegida sale siempre intacta**.

Con los números elige, entre las 4 mejores traducciones, la primera que los tiene todos.

## Límites

- **Cada frase va sola:** el modelo no ve la anterior, así que puede equivocarse de género o de sujeto.
- **Marcas:** solo se protegen las de `--keep` y las que llevan ®, ™ o ©. «Manzana Azul» sin `--keep` se traduce.
- **Los números de más no se avisan**, solo los que faltan.
- **Frases de más de 256 tokens** se parten por la puntuación más cercana al centro.
- **Varios idiomas de destino** (`>>spa<<`): sin soporte.

## Piezas

| Archivo | Qué hace |
|---|---|
| `src/marian.rs` | El transformer y la lectura del modelo |
| `src/search.rs` | Búsqueda por haces, con las reglas de transformers |
| `src/translator.rs` | Tokens y lotes |
| `src/document.rs`, `text.rs`, `protect.rs`, `numbers.rs` | Documento, frases, partes protegidas y números |
| `crates/spm` | SentencePiece (unigram y BPE), sin dependencias y sin forja: sirve para otros proyectos |

`cargo test --workspace` no descarga nada: usa modelos diminutos y prueba todos los dispositivos visibles. Para repetir las medidas, ver [docs/RESULTADOS.md](docs/RESULTADOS.md).

## Licencias

Los modelos permiten uso comercial **con atribución**: ver [docs/LICENCIAS.md](docs/LICENCIAS.md).
