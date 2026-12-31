# Tareas pendientes de la traducción

Escritas cuando esto era el proyecto translate-rs. Las rutas `src/` son las de este crate.

Foto del 27-12-2026, al dejar el tablero kanban. Nada de esto está en marcha. Las cifras son del día en que se escribió
cada tarea y pueden estar superadas: comprobarlas en el `main` actual antes de empezar.

| Tipo | Tareas |
|---|---|
| Velocidad y memoria | Reserva de memoria de GPU: lo ocioso no debe crecer con el tamaño de los pesos; Index-Translate y Hy-MT2 por lotes |
| Funciones nuevas | Documentos, servidor e intérprete de voz |

## Velocidad y memoria

### Reserva de memoria de GPU: lo ocioso no debe crecer con el tamaño de los pesos

`t_9f256279`

Encontrado en la tarjeta t_bc0a5bc4 del tablero translate-rs (24-12-2026), con forja `61b9a52` y MADLAD-400 3B en cuda:0 (RTX 5060 Ti).

**Problema.** `Pool::keep` (`src/backend/native/mod.rs`) guarda bloques libres hasta `2 * peak_bytes`, y ese pico incluye los pesos. Con un modelo de 5 GiB puede acumular 10 GiB ociosos si los tamaños cambian (lotes que pierden filas, secuencias que crecen). Un bloque solo sirve para su tamaño exacto, así que casi nada se reutiliza.

**Medido.** MADLAD-400 en `q8_0`: 4,66 GiB de pesos y hasta 15,2 GiB vistos en nvidia-smi con lotes de 32. forja lo devuelve si falla una reserva suya, pero otros programas de la GPU se quedan sin sitio mientras tanto.

**Rodeo en translate-rs.** `seq2seq::tidy` llama a `release_memory` cuando hay más de 1 GiB ocioso, y la caché del decodificador crece en tramos de 32 posiciones. Quitar `tidy` cuando esto esté resuelto.

**Ideas a decidir primero.**
- Contar el tope sobre lo que se mueve (pico menos mínimo en uso desde la última limpieza) y no sobre el total.
- Agrupar tamaños en escalones, para que un bloque sirva a tamaños parecidos.
- Mirar si wgpu (`gpu.rs`) tiene el mismo problema; no se ha medido.

**Cuidado.** El factor 2 está ahí porque un entrenamiento liberaba y reservaba todo en cada paso (ver el comentario de `keep`). Medir `examples/mnist` y el entrenamiento que lo motivó, antes y después, intercalado y con un control.

**Hecho cuando:** MADLAD-400 `q8_0` con lotes de 32 y sin `tidy` no pasa de 1,5 veces su pico de uso real; ningún entrenamiento es más lento fuera del ruido; suite verde en todos los dispositivos; docs/BACKENDS.md al día.

Reglas: worktree propio, commit solo de lo propio, integrar en `main` local. Un worker no puede hacer push: escribir «pendiente de subir» en el resumen.

### Index-Translate y Hy-MT2 por lotes

`t_9cf5e086`

Hoy `Translator::hypotheses` pasa a los modelos de lenguaje las frases de una en una (`src/llm.rs`, `Llm::answer`). En textos largos transformers, en lotes de 8, tarda menos de la mitad: 299 s contra 665 s en las 1012 líneas de FLORES-200 es→en con Index-Translate (docs/RESULTADOS.md; máquina cargada y en momentos distintos).

inferllm-rs acaba de añadir varios textos a la vez, también con atención lineal (commit `500ed0d` y anteriores): usarlo aquí. No escribir otro lote propio; lo que falte va en inferllm-rs.

- Mismo texto que de uno en uno en `f32`; en `bf16` y `q8_0`, solo empates (`scripts/ties.py`).
- Respetar `translator.batch` y elegir un valor por defecto midiendo VRAM.
- `--context` traduce cada línea dos veces, con y sin contexto: las dos pueden ir en el mismo lote.
- Medir con `scripts/bench_llm.sh` contra transformers por lotes, intercalado y anotando la carga, y actualizar README (límite «de uno en uno») y docs/RESULTADOS.md.

Reglas: nada atado a un dispositivo ni a `f32`; probar cpu, cuda:0, gpu:0 y gpu:1; worktree propio, commit solo de lo propio, integrar en `main` local. Un worker no puede hacer push: escribir «pendiente de subir» en el resumen.

## Funciones nuevas

### Documentos, servidor e intérprete de voz

`t_7bef4b64`

Traducción de texto sin conexión, en Rust puro sobre forja.

- Traducir Markdown, HTML, SRT y DOCX sin romper el formato. Son archivos no confiables: poner límites y no seguir referencias externas.
- Servidor HTTP local.
- **Intérprete de voz:** transcribe-rs, translate-rs y speak-rs encadenados, por trozos, con la latencia de cada parte medida.
