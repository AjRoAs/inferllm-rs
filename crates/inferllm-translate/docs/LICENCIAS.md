# Licencias

**Todo lo que se usa por defecto permite uso comercial.** Los pesos no están en el repositorio: los baja `scripts/download-models.sh`, en revisiones fijas y con su SHA-256.

## Modelos

| Modelo | Sentido | Licencia en Hugging Face | Licencia que dan sus autores | Qué pide |
|---|---|---|---|---|
| [opus-mt-es-en](https://huggingface.co/Helsinki-NLP/opus-mt-es-en) | es → en | Apache-2.0 | CC-BY 4.0 | Atribución |
| [opus-mt-en-es](https://huggingface.co/Helsinki-NLP/opus-mt-en-es) | en → es | Apache-2.0 | CC-BY 4.0 | Atribución |
| [opus-mt-tc-big-en-es](https://huggingface.co/Helsinki-NLP/opus-mt-tc-big-en-es) (opcional) | en → es | CC-BY 4.0 | CC-BY 4.0 | Atribución |
| [Index-Translate-2B](https://huggingface.co/IndexTeam/Index-Translate-2B) (opcional) | 150 idiomas | Apache-2.0 | Apache-2.0 | Conservar los avisos |
| [Hy-MT2-1.8B](https://huggingface.co/tencent/Hy-MT2-1.8B) (opcional) | 33 idiomas | Apache-2.0 | Apache-2.0, © 2026 Tencent | Conservar los avisos |
| [madlad400-3b-mt](https://huggingface.co/google/madlad400-3b-mt) (opcional) | más de 400 idiomas | Apache-2.0 | Apache-2.0 | Conservar los avisos |

**MADLAD-400 es un modelo de investigación.** Su licencia permite el uso comercial, pero su ficha avisa de que no se ha evaluado para producción.

**Las dos fuentes no coinciden en los pequeños.** Su ficha dice Apache-2.0, pero el [README de OPUS-MT](https://github.com/Helsinki-NLP/Opus-MT) dice que los modelos del Tatoeba Challenge, y estos lo son, están bajo CC-BY 4.0. Cumplir la más exigente, CC-BY 4.0, vale para ambas.

**Datos de entrenamiento:** la recopilación del Tatoeba Challenge se publica bajo CC-BY-NC-SA 4.0. Sus autores publican los modelos con licencia propia, sin esa restricción. Es lo que declaran ellos, no un dictamen legal.

### Atribución

Un producto que distribuya estos modelos tiene que incluir algo así:

> Traducción con modelos OPUS-MT del Language Technology Research Group de la Universidad de Helsinki (Jörg Tiedemann y Santhosh Thottingal, *OPUS-MT – Building open translation services for the World*, EAMT 2020), https://github.com/Helsinki-NLP/Opus-MT, con licencia CC-BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Sin cambios.

Con pesos convertidos o cuantizados y redistribuidos hay que cambiar «Sin cambios» por lo que se haya hecho. `--quant` cuantiza en memoria y no redistribuye nada.

## Dependencias de Rust

Todas permisivas: MIT, Apache-2.0, Zlib, ISC, BSD-2-Clause, Unlicense y Unicode-3.0 (`cargo tree -e normal --prefix none -f '{l} {p}'`). `forja` y los `inferllm-*` son propias. `crates/spm` está escrito para este proyecto y no contiene código de Google.

## Solo para pruebas

- **FLORES-200** (CC-BY-SA 4.0): para medir. No está en el repositorio, ni sus frases en los datos de prueba.
- **transformers, PyTorch, sentencepiece, sacrebleu, unbabel-comet y [wmt22-comet-da](https://huggingface.co/Unbabel/wmt22-comet-da) (Apache-2.0):** referencias, fuera del programa.
- Los modelos diminutos de `tests/data` tienen pesos al azar; los de `crates/spm/tests/data` se entrenaron con la documentación de forja.

## No usar

- **NLLB-200 y SeamlessM4T:** no permiten uso comercial.
- **opus-mt-tc-big-cat_oci_spa-en:** la licencia sirve (CC-BY 4.0), pero los pesos publicados en Hugging Face están mal convertidos. Dan texto sin sentido, también con transformers 5.27.1.
