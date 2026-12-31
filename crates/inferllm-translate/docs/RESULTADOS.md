# Resultados

**En corto**, para español e inglés:

| Modelo | es→en COMET | en→es COMET | es→en BLEU | en→es BLEU | VRAM (`q8_0`) | Para qué |
|---|---:|---:|---:|---:|---:|---|
| OPUS-MT pequeño | 85,99 | 84,99 | 27,62 | 26,69 | 1,2 GiB | rapidez |
| **Index-Translate 2B** | 87,31 | **87,28** | 29,87 | **29,19** | 3,3 GiB | **calidad**, glosario y contexto |
| Hy-MT2 1.8B | 87,01 | 87,09 | 27,55 | 28,18 | 2,8 GiB | alternativa |
| MADLAD-400 3B | **87,36** | 86,34 | **31,28** | 28,43 | 7,6 GiB | idiomas poco comunes |

- **Elegido Index-Translate frente a Hy-MT2:** gana en COMET, BLEU y chrF en los dos sentidos, y tiene 150 idiomas en vez de 33. La ventaja en COMET es pequeña (0,2 a 0,3).
- **MADLAD-400 gana en es→en**, pero no en en→es, ocupa el doble y no admite contexto.

**Textos:** FLORES-200 `devtest`, 1012 líneas por idioma. **Referencia:** transformers 5.27.1 con PyTorch 2.16.0. Más es mejor en COMET-22, BLEU y chrF; COMET mide el sentido y los otros dos, las palabras en común.

# Index-Translate, Hy-MT2 y MADLAD-400

Medido el 24-12-2026 con forja `61b9a52`, siempre greedy. La calidad y la paridad en `bf16` y `q8_0` se midieron con versiones del mismo día.

## Misma traducción que transformers

**En `f32`, todas idénticas:** mismos tokens de entrada, mismos tokens generados y mismo texto. La referencia es transformers en CPU.

| Modelo | Sentido | CPU | CUDA | Vulkan (RTX) |
|---|---|---|---|---|
| Index-Translate | es→en | **30 de 30** | **30 de 30** | **30 de 30** |
| Index-Translate | en→es | **30 de 30** | **30 de 30** | sin sitio |
| Hy-MT2 | es→en | **100 de 100** | **100 de 100** | **100 de 100** |
| Hy-MT2 | en→es | **30 de 30** | sin sitio | sin sitio |
| MADLAD-400 | es→en y en→es | **30 de 30** cada uno | sin sitio | sin sitio |

«Sin sitio»: la GPU no tenía memoria libre, por otros programas. En Vulkan, MADLAD-400 y los demás se han probado con pesos `q8_0` y con modelos diminutos.

**Con menos precisión, en CUDA, 1012 líneas** contra transformers en `bf16`:

| Modelo | `bf16` es→en | `bf16` en→es | `q8_0` es→en | `q8_0` en→es |
|---|---:|---:|---:|---:|
| Index-Translate | 930 | 926 | 919 | 893 |
| Hy-MT2 | 883 | 884 | 859 | 860 |
| MADLAD-400 | 937 | 918 | 934 | 908 |

**Las que difieren en `bf16` son empates.** `scripts/ties.py` mira, con transformers en `f32`, a cuánto estaban los dos candidatos donde se separan. En las 30 primeras de cada modelo (es→en) son siempre los dos más probables:

| Modelo | Distancia mediana | 90 % por debajo de | Máxima |
|---|---:|---:|---:|
| Index-Translate | 0,042 | 0,115 | 0,163 |
| Hy-MT2 | 0,086 | 0,234 | 0,412 |
| MADLAD-400 | 0,019 | 0,050 | 0,058 |

`bf16` guarda 8 bits: un logit entre 16 y 32 va a saltos de 0,125.

## Calidad

| Salida | es→en BLEU | chrF | COMET-22 | en→es BLEU | chrF | COMET-22 |
|---|---:|---:|---:|---:|---:|---:|
| OPUS-MT pequeño | 27,62 | 58,35 | 85,99 | 26,69 | 55,13 | 84,99 |
| Index-Translate, transformers | 29,87 | 60,37 | 87,31 | 29,19 | 57,09 | 87,28 |
| Index-Translate, translate-rs `bf16` | 29,71 | 60,28 | — | 29,17 | 57,05 | — |
| Index-Translate, translate-rs `q8_0` | 29,79 | 60,32 | 87,31 | 29,11 | 57,02 | 87,24 |
| Hy-MT2, transformers | 27,55 | 59,03 | 87,01 | 28,18 | 56,32 | 87,09 |
| Hy-MT2, translate-rs `bf16` | 27,62 | 59,04 | — | 28,13 | 56,34 | — |
| Hy-MT2, translate-rs `q8_0` | 27,61 | 59,04 | 87,01 | 28,15 | 56,34 | 87,06 |
| MADLAD-400, transformers | 31,28 | 60,90 | 87,36 | 28,43 | 56,50 | 86,34 |
| MADLAD-400, translate-rs `q8_0` | 31,25 | 60,89 | 87,36 | 28,33 | 56,50 | 86,34 |

**`q8_0` no pierde calidad medible:** como mucho 0,1 de BLEU y 0,04 de COMET.

**El GGUF oficial de Hy-MT2 no lleva los pesos publicados en safetensors:** es otro punto del entrenamiento (se llama `Global_Step_300` y sus normas difieren entre un 1 y un 3 %). Estas cifras son de los safetensors. El de Index-Translate sí coincide.

## Idiomas poco comunes, desde el español

200 líneas, en `q8_0`:

| A | MADLAD-400 BLEU | chrF | Index-Translate BLEU | chrF |
|---|---:|---:|---:|---:|
| Catalán | **23,81** | **54,88** | 23,07 | 54,53 |
| Gallego | 21,53 | 53,17 | **22,56** | **54,18** |
| Euskera | **12,48** | **52,64** | 6,61 | 46,33 |
| Guaraní | **6,51** | **33,65** | 1,24 | 20,42 |
| Quechua | 0,55 | 15,12 | 1,74 | 20,61 |

- **Euskera y guaraní:** MADLAD-400, con mucha diferencia. El guaraní es flojo en cualquier caso.
- **Quechua: no usar ninguno.**
- Hy-MT2 no tiene ninguno de los cinco.

## Glosario y contexto

**Glosario:** con cualquier modelo, el término sale siempre con la traducción dada. Lo comprueban las pruebas con modelos que escriben al azar.

**Contexto** (`--context`), en `q8_0`:

| Prueba, es→en | Index-Translate sin | con | Hy-MT2 sin | con |
|---|---:|---:|---:|---:|
| 16 frases que solo aclara la línea anterior (`scripts/context_cases.py`) | 7 | **10** | 7 | **12** |
| FLORES, líneas 401 a 1012, BLEU con 2 líneas de contexto | 29,95 | 30,05 | 27,89 | 27,43 |
| Lo mismo, chrF | 60,19 | 60,13 | 58,96 | 58,27 |

- **Ayuda con pronombres y palabras de dos sentidos** («banco» → «bench»), no en general: en textos corrientes, Index-Translate queda igual y Hy-MT2 pierde algo.
- **Tiene un filtro, y hace falta.** Los dos modelos traducen a veces también la línea de contexto, o solo esa. Sin filtro, Index-Translate bajaba de 29,53 a 27,38 de BLEU en las 400 primeras líneas. Ahora se traduce además sin contexto, y la versión con contexto solo vale si tiene un largo parecido y un 30 % de palabras en común.
- **Por eso cuesta el doble de tiempo.** Los límites se eligieron con esas 400 líneas; la tabla es de las otras 612.

## Velocidad y memoria

> **Medido con la máquina muy ocupada** por otros trabajos (carga de 17 a 89 en 20 hilos) y con la GPU compartida. Las medidas van intercaladas: sirven para comparar a grandes rasgos, no como tiempos absolutos.

Segundos en es→en, **frase a frase**, con 4 hilos, sin contar la carga del modelo. Una raya es una vuelta que no cupo en la GPU o que no se midió. Las filas de OPUS-MT son `f32` donde las demás dicen `bf16`, y se midieron después de las otras, con las mismas frases y 3 vueltas (carga de 30 a 56).

**CPU, 8 frases**, 2 vueltas (carga de 17 a 55):

| Modelo | translate-rs `bf16` | translate-rs `q8_0` | transformers `bf16` | RAM: `bf16` / `q8_0` / transformers |
|---|---|---|---|---|
| OPUS-MT (`f32`, 4 haces) | 11,8 / 11,2 / 3,8 | **8,7 / 3,3 / 2,5** | 42,6 / 13,3 / 8,1 | 0,8 / 0,7 / 1,5 GiB |
| Index-Translate | 68,0 / 52,8 | **36,4 / 30,9** | 103,4 / 65,6 | 4,8 / 3,6 / 4,5 GiB |
| Hy-MT2 | 44,1 / 46,3 | **29,1 / 28,7** | 53,1 / 65,9 | 4,0 / 2,7 / 4,7 GiB |
| MADLAD-400 | 109,1 / 97,2 | **51,3 / 44,8** | 117,7 / 99,3 | 7,0 / 5,2 / 17,4 GiB |

**GPU (RTX 5060 Ti), 16 frases**, 3 vueltas (carga de 27 a 89):

| Modelo | CUDA `bf16` | CUDA `q8_0` | Vulkan `q8_0` | transformers CUDA `bf16` |
|---|---|---|---|---|
| OPUS-MT (`f32`, 4 haces) | 4,3 / 3,8 / 3,4 | — | 10,7 / 9,0 / 9,4 (`f32`) | 39,5 / 6,8 / 8,7 |
| Index-Translate | 27,4 / — / 19,8 | 27,4 / 19,1 / 20,7 | 87,6 / 73,7 / 85,9 | 169,4 / — / 149,1 |
| Hy-MT2 | 16,0 / 7,9 / 8,2 | 7,5 / 9,1 / 12,5 | 34,8 / 32,2 / 59,1 | 84,3 / 83,0 / — |
| MADLAD-400 | — / 10,2 / 14,9 | 9,9 / 10,3 / — | 34,8 / 35,2 / 44,4 | — / 77,8 / 48,3 |

- **OPUS-MT es de 4 a 15 veces más rápido** que los demás en CPU. Por eso sigue siendo el modelo por defecto.
- **CPU:** `q8_0` tarda más o menos la mitad que transformers. En `bf16` la ventaja es de 1 a 1,5 veces.
- **La ventaja en CUDA está inflada por la carga.** transformers lanza muchas operaciones pequeñas desde la CPU, y con la máquina llena espera por ella. No es de esperar tanta diferencia en una máquina libre.
- **Por lotes gana transformers** con Index-Translate y Hy-MT2, que aquí van de uno en uno. Las 1012 líneas: 299 y 332 s en lotes de 8, frente a 665 y 772 s (es→en, `bf16`, en momentos distintos).
- **MADLAD-400 sí va por lotes:** las 1012 líneas tardan entre 33 y 117 s en CUDA `bf16`, según la carga. transformers, en lotes de 8, 388 s.
- **Vulkan** es de 3 a 5 veces más lento que CUDA en la misma tarjeta.

**VRAM máxima** en CUDA, vista por `nvidia-smi`:

| Modelo | `q8_0` | `bf16` | transformers `bf16` |
|---|---:|---:|---:|
| OPUS-MT | 1,2 GiB | 1,1 GiB (`f32`) | sin medir |
| Index-Translate | 3,3 GiB | 4,0 GiB | 3,8 GiB |
| Hy-MT2 | 2,8 GiB | 3,6 GiB | 3,5 GiB |
| MADLAD-400, lotes de 16 | 7,6 GiB | 8,0 GiB | 5,8 GiB (lotes de 8) |

La de transformers es la que cuenta PyTorch, sin lo que ocupa CUDA por su cuenta.

## Sin medir

- Tiempos con la máquina y la GPU libres.
- llama.cpp con los mismos GGUF.
- La calidad de Index-Translate en sus otros idiomas, salvo los cinco de arriba.

## Repetir

Desde `crates/inferllm-translate`:

```sh
uv pip install torch==2.16.0 transformers==5.27.1 sentencepiece sacrebleu safetensors
M=~/.local/share/translate-rs/index-translate-2b
python scripts/reference_llm.py $M es en spa_Latn.devtest ref.jsonl --device cpu --dtype float32 --limit 30
../../target/release/examples/parity $M es en ref.jsonl --device cpu --dtype f32 --out salida.txt
python scripts/ties.py $M ref.jsonl salida.txt
python scripts/score.py eng_Latn.devtest ref.jsonl salida.txt
python scripts/comet_score.py wmt22-comet-da spa_Latn.devtest eng_Latn.devtest salida.txt   # en su propio entorno
python scripts/context_cases.py ../../target/release/inferllm-rs index-translate-2b --quant q8_0
scripts/bench_llm.sh /tmp/parity python $M es en ref.jsonl
```

# OPUS-MT

**Referencia:** transformers 5.27.1 con PyTorch 2.16.0, en `f32`, con la configuración de cada modelo (4 haces). **Textos:** FLORES-200 `devtest`, 1012 líneas por idioma. Medido el 23-12-2026. La identidad de las 200 frases en CPU y CUDA se comprobó con forja `7f7223e`; el resto, con versiones de `main` del mismo día.

## Misma traducción que transformers

Mismos tokens de entrada, mismos tokens generados y mismo texto:

| Modelo | CPU | CUDA | Vulkan (RTX) |
|---|---|---|---|
| opus-mt-es-en | **200 de 200** | **1012 de 1012** | 200 de 200 |
| opus-mt-en-es | **200 de 200** | **1012 de 1012** | 200 de 200 |
| opus-mt-tc-big-en-es | sin medir | 100 de 100 | sin medir |

- La puntuación de cada traducción difiere como mucho en 1e-5.
- Con la Radeon 880M, 64 de 64 en es→en, por Vulkan y por HIP.
- La columna de CPU se compara con transformers en CPU, frase a frase. La de CUDA, con transformers en CUDA en lotes de 16; las dos referencias coinciden en las 200 primeras.
- Es la salida en bruto del modelo (`--sentences`). El modo normal la cambia a propósito: ver abajo.

## Calidad

BLEU y chrF de sacrebleu sobre las 1012 líneas:

| Salida | es→en BLEU | es→en chrF | en→es BLEU | en→es chrF |
|---|---:|---:|---:|---:|
| transformers | 27,62 | 58,35 | 26,69 | 55,13 |
| translate-rs `--sentences` | 27,62 | 58,35 | 26,69 | 55,13 |
| translate-rs, modo normal | 27,64 | 58,42 | 26,75 | 55,17 |
| translate-rs `--fast --sentences` (CPU) | 27,54 | 58,31 | 26,59 | 55,06 |
| opus-mt-tc-big-en-es `--sentences` | — | — | 28,46 | 56,46 |

- **Modo normal:** 133 líneas distintas en es→en y 87 en en→es. Unas solo conservan los espacios finales de la línea; en casi todas las demás, porque separa las frases de una misma línea. Así recupera alguna que el modelo se saltaba al recibirlas juntas.
- **Números, modo normal:** 2 avisos en 2024 líneas, los dos reales: el modelo se saltó «(31 miles)» y «(50 mi)».
- **`--fast`:** 876 y 832 líneas iguales a las de transformers.
- El grande da lo que publica su ficha (28,5).

## Velocidad

> **Medido con la máquina muy ocupada** (carga de 18 a 41 en 20 hilos, por otros trabajos). Sirve para comparar, porque las medidas van intercaladas, pero no como tiempo absoluto: en una máquina libre todo irá más rápido y la ventaja puede ser otra.

Segundos en es→en, 3 vueltas, 4 hilos de CPU (Ryzen de 10 núcleos) o una RTX 5060 Ti. No cuentan la carga del modelo.

| 64 frases | translate-rs | translate-rs `--fast` | transformers | Ventaja en `f32` |
|---|---|---|---|---|
| CPU, lotes de 8 | 12,8 / 11,3 / 12,8 | 8,0 / 6,6 / 7,8 | 63,3 / 58,6 / 40,0 | 3,1 a 5,2 veces |
| CPU, lotes de 1 | 31,9 / 36,2 / 29,6 | 13,5 / 13,4 / 14,0 | 137,5 / 158,5 / 103,3 | 3,5 a 4,4 veces |
| CUDA, lotes de 32 | 1,61 / 1,46 / 0,68 | — | 3,79 / 2,49 / 1,72 | 1,7 a 2,5 veces |
| Vulkan, lotes de 32 | 3,13 / 2,34 / 2,05 | — | — | — |

| 24 frases, una detrás de otra | translate-rs | translate-rs `--fast` | transformers | Ventaja en `f32` |
|---|---|---|---|---|
| CPU | 65,4 / 60,6 / 25,1 | 30,7 / 30,4 / 10,8 | 80,2 / 79,6 / 40,6 | 1,2 a 1,6 veces |

- **De dónde sale la ventaja en CPU:** sobre todo de repartir los lotes entre los hilos. Con una sola frase no hay qué repartir, y se queda en 1,2 a 1,6 veces.
- **`--fast`** gana sobre todo con pocas frases. Cuantizar al abrir tarda más: para una frase corta suelta no compensa (2,5 s en total frente a 1,0 s).
- **Dónde se va el tiempo:** en la capa de salida, de 65.001 tokens. Con 4 haces son 21,5 ms por paso con un hilo, y 7,3 ms en `Q8_0`.

**Memoria máxima** en CPU con 64 frases, 4 hilos y lotes de 8: 1,5 GB en `f32` y 1,4 GB con `--fast`. Una frase suelta, 0,7 GB. transformers llega a 2,9 GB, aunque ese guion también guarda las puntuaciones de cada paso.

## Sin medir

- Tiempos con la máquina libre.
- Otros motores para CPU, como CTranslate2 o Marian con `int8`, que son la competencia de verdad en velocidad.
- Textos largos reales con marcas y etiquetas: solo hay pruebas pequeñas.

## Repetir

Desde `crates/inferllm-translate`:

```sh
uv venv venv && . venv/bin/activate
uv pip install torch==2.16.0 transformers==5.27.1 sentencepiece sacrebleu safetensors
# FLORES-200: https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz
M=~/.local/share/translate-rs/opus-mt-es-en
python scripts/convert_reference.py $M hf/opus-mt-es-en
python scripts/reference.py hf/opus-mt-es-en spa_Latn.devtest ref.jsonl --limit 200
cargo build --release -p inferllm-translate --examples
../../target/release/examples/parity $M es en ref.jsonl --device cpu --out salida.txt
python scripts/score.py eng_Latn.devtest ref.jsonl salida.txt
cp ../../target/release/examples/parity /tmp/parity
scripts/bench.sh /tmp/parity python $M hf/opus-mt-es-en ref.jsonl
```

`convert_reference.py` hace falta porque los `pytorch_model.bin` de los modelos pequeños están en un formato antiguo que PyTorch ya no abre sin ejecutar pickle. El guion lo lee con una lista cerrada de nombres; translate-rs, con el lector de forja, que tampoco ejecuta nada.
