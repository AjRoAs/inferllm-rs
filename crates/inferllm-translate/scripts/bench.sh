#!/bin/bash
# Tiempos contra transformers, intercalados y con la carga de cada medida.
#
#   scripts/bench.sh PARITY PYTHON MODELO MODELO_HF REFERENCIA.jsonl [HILOS] [VUELTAS] [FRASES]
#
# PARITY es una copia privada de ../../target/release/examples/parity; MODELO_HF, lo que deja
# convert_reference.py. Los tiempos no cuentan la carga del modelo ni la primera ejecución.
set -eu
parity=$1 python=$2 model=$3 hf=$4 reference=$5 threads=${6:-4} rounds=${7:-3} count=${8:-64}
here=$(cd "$(dirname "$0")" && pwd)
text=$(mktemp) out=$(mktemp)
trap 'rm -f "$text" "$out"' EXIT
"$python" -c 'import json,sys
for line in open(sys.argv[1], encoding="utf-8"): print(json.loads(line)["source"])' "$reference" > "$text"
export HF_HUB_OFFLINE=1 OMP_WAIT_POLICY=passive

row() { printf '%-34s carga %5s  %s\n' "$1" "$(cut -d' ' -f1 /proc/loadavg)" "$2"; }
ours() {
    name=$1; shift
    row "$name" "$(RAYON_NUM_THREADS=$threads "$parity" "$model" "" "" "$reference" --limit "$count" "$@" | tail -1 | grep -o '[0-9.]* s (.*tokens/s')"
}
theirs() {
    name=$1; shift
    row "$name" "$("$python" "$here/reference.py" "$hf" "$text" "$out" --limit "$count" --threads "$threads" "$@" 2>&1 | grep -o '[0-9]* frases en .*')"
}
for round in $(seq "$rounds"); do
    echo "vuelta $round, $threads hilos, $count frases"
    # Con --batch 1 translate-rs reparte las frases entre los hilos; así no.
    ours "translate-rs cpu una a una" --one-by-one
    ours "translate-rs cpu una a una --fast" --one-by-one --quant q8_0
    for batch in 1 8; do
        ours "translate-rs cpu lote $batch" --batch $batch
        theirs "transformers cpu lote $batch" --batch $batch
        ours "translate-rs cpu lote $batch --fast" --batch $batch --quant q8_0
    done
    if [ -z "${SOLO_CPU:-}" ]; then
        ours "translate-rs cuda lote 32" --batch 32 --device cuda:0
        theirs "transformers cuda lote 32" --batch 32 --device cuda
        ours "translate-rs vulkan lote 32" --batch 32 --device gpu:0
    fi
done
