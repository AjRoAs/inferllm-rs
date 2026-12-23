#!/bin/sh
# Every comparison of docs/RESULTADOS.md, one file per run in OUT.
# Usage: scripts/compare_all.sh LLAMA_DIR FORJA_LLM MODELS_DIR OUT [DEVICE]
L=$1; B=$2; M=$3; OUT=$4; DEV=${5:-cpu}
PY=${PYTHON:-python3}
mkdir -p "$OUT"
cd "$(dirname "$0")" || exit 1
F32="$M/Qwen3-0.6B-F32.gguf $M/qwen2.5-0.5b-instruct-F32.gguf $M/Llama-3.2-1B-Instruct-F32.gguf"
Q8="$M/Qwen3-0.6B-Q8_0.gguf $M/qwen2.5-0.5b-instruct-q8_0.gguf $M/Llama-3.2-1B-Instruct-Q8_0.gguf"
# shellcheck disable=SC2086
"$PY" compare_llama.py "$L" "$B" $F32 --device "$DEV" --llama-args "-fa off -ctk f32 -ctv f32" > "$OUT/f32-weights-f32-cache-$DEV.txt" 2>&1
# shellcheck disable=SC2086
"$PY" compare_llama.py "$L" "$B" $F32 --device "$DEV" --cache f16 --llama-args "-fa off" > "$OUT/f32-weights-f16-cache-$DEV.txt" 2>&1
# shellcheck disable=SC2086
"$PY" compare_llama.py "$L" "$B" $F32 --device "$DEV" --cache f16 > "$OUT/f32-weights-llama-defaults-$DEV.txt" 2>&1
# shellcheck disable=SC2086
"$PY" compare_llama.py "$L" "$B" $Q8 --device "$DEV" --llama-args "-fa off -ctk f32 -ctv f32" > "$OUT/q8-weights-f32-cache-$DEV.txt" 2>&1
for f in "$OUT"/*-"$DEV".txt; do
  printf '%s: %s same, %s different\n' "$(basename "$f")" "$(grep -c '^  same' "$f")" "$(grep -c '^  DIFF' "$f")"
done
