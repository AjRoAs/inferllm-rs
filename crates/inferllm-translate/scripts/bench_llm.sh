#!/bin/bash
# Velocidad y memoria de Index-Translate, Hy-MT2 y MADLAD-400 contra transformers, frase a frase e
# intercalados, con la carga de cada medida.
#
#   scripts/bench_llm.sh PARITY PYTHON MODELO ORIGEN DESTINO REFERENCIA.jsonl [HILOS] [VUELTAS] [FRASES]
#
# PARITY es una copia privada de ../../target/release/examples/parity. Los tiempos no cuentan la carga del
# modelo; en translate-rs tampoco las dos primeras frases. DISPOSITIVOS="cpu cuda" elige cuáles.
set -eu
parity=$1 python=$2 model=$3 from=$4 to=$5 reference=$6 threads=${7:-4} rounds=${8:-3} count=${9:-24}
here=$(cd "$(dirname "$0")" && pwd)
text=$(mktemp) out=$(mktemp)
trap 'rm -f "$text" "$out" "$out.time"' EXIT
"$python" -c 'import json,sys
for line in open(sys.argv[1], encoding="utf-8"): print(json.loads(line)["source"])' "$reference" > "$text"
export HF_HUB_OFFLINE=1 OMP_WAIT_POLICY=passive

# measure NOMBRE PATRÓN ORDEN...: lo que casa con PATRÓN, la memoria máxima del proceso y la carga.
measure() {
    local name=$1 pattern=$2 load; shift 2
    load=$(cut -d' ' -f1 /proc/loadavg)
    if /usr/bin/time -f '%M' -o "$out.time" "$@" > "$out" 2>&1; then
        printf '%-30s carga %5s  RAM %5.2f GiB  %s\n' "$name" "$load" \
            "$(awk 'END {print $1 / 1048576}' "$out.time")" "$(grep -oE "$pattern" "$out" | tail -1)"
    else
        printf '%-30s falla: %s\n' "$name" "$(tail -1 "$out" | cut -c1-160)"
    fi
}
ours() { name=$1; shift; measure "translate-rs $name" '[0-9.]+ s \(.*tokens/s' env RAYON_NUM_THREADS="$threads" "$parity" "$model" "$from" "$to" "$reference" --limit "$count" --one-by-one "$@"; }
theirs() { name=$1; shift; measure "transformers $name" '[0-9]+ tokens en .*' "$python" "$here/reference_llm.py" "$model" "$from" "$to" "$text" "$out.jsonl" --limit "$count" --threads "$threads" "$@"; rm -f "$out.jsonl"; }
for round in $(seq "$rounds"); do
    echo "vuelta $round, $threads hilos, $count frases, $(basename "$model")"
    for device in ${DISPOSITIVOS:-cpu cuda vulkan}; do
        case $device in
        cpu)
            ours "cpu bf16" --device cpu --dtype bf16
            theirs "cpu bf16" --device cpu --dtype bfloat16
            ours "cpu q8_0" --device cpu --quant q8_0 ;;
        cuda)
            ours "cuda bf16" --device cuda:0 --dtype bf16
            theirs "cuda bf16" --device cuda --dtype bfloat16
            ours "cuda q8_0" --device cuda:0 --quant q8_0 ;;
        vulkan) ours "vulkan q8_0" --device gpu:0 --quant q8_0 ;;
        esac
    done
done
