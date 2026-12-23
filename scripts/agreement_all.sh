#!/bin/sh
# logprob_agreement.py for each Q8_0 model: forja against llama-server with an f32 cache and
# flash attention off, llama-server with its defaults, and the float64 reference.
# Usage: scripts/agreement_all.sh LLAMA_DIR FORJA_LLM MODELS_DIR OUT [N]
L=$1; B=$2; M=$3; OUT=$4; N=${5:-48}
PY=${PYTHON:-python3}
mkdir -p "$OUT"
cd "$(dirname "$0")" || exit 1
for model in Qwen3-0.6B-Q8_0 qwen2.5-0.5b-instruct-q8_0 Llama-3.2-1B-Instruct-Q8_0; do
  "$L/llama-server" -m "$M/$model.gguf" -dev none -ngl 0 -fa off -ctk f32 -ctv f32 --port 18441 -c 4096 -np 1 > "$OUT/server-a.log" 2>&1 &
  a=$!
  "$L/llama-server" -m "$M/$model.gguf" -dev none -ngl 0 --port 18442 -c 4096 -np 1 > "$OUT/server-b.log" 2>&1 &
  b=$!
  for port in 18441 18442; do
    until curl -sf "localhost:$port/health" > /dev/null; do sleep 1; done
  done
  "$PY" logprob_agreement.py "$B" "$M/$model.gguf" http://localhost:18441 http://localhost:18442 -n "$N" --exact > "$OUT/agree-$model.txt" 2>&1
  kill $a $b
  wait $a $b 2> /dev/null
  tail -9 "$OUT/agree-$model.txt"
done
