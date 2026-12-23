# Resultados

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

```sh
uv venv venv && . venv/bin/activate
uv pip install torch==2.16.0 transformers==5.27.1 sentencepiece sacrebleu safetensors
# FLORES-200: https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz
M=~/.local/share/translate-rs/opus-mt-es-en
python scripts/convert_reference.py $M hf/opus-mt-es-en
python scripts/reference.py hf/opus-mt-es-en spa_Latn.devtest ref.jsonl --limit 200
cargo build --release --examples
target/release/examples/parity $M ref.jsonl --device cpu --out salida.txt
python scripts/score.py eng_Latn.devtest ref.jsonl salida.txt
cp target/release/examples/parity /tmp/parity
scripts/bench.sh /tmp/parity python $M hf/opus-mt-es-en ref.jsonl
```

`convert_reference.py` hace falta porque los `pytorch_model.bin` de los modelos pequeños están en un formato antiguo que PyTorch ya no abre sin ejecutar pickle. El guion lo lee con una lista cerrada de nombres; translate-rs, con el lector de forja, que tampoco ejecuta nada.
