#!/bin/sh
# Decode speed of inferllm-rs and llama.cpp, interleaved in each round so both see the same load.
# Usage: scripts/speed.sh LLAMA_DIR INFERLLM MODEL [ROUNDS] [N] [FORJA_DEVICES] [LLAMA_DEVICES]
# Devices are space-separated lists: forja ids (cpu cuda:0 ...) and llama.cpp ones (none CUDA0 ...).
L=$1; B=$2; M=$3; ROUNDS=${4:-2}; N=${5:-128}
FD=${6:-cpu}; LD=${7:-none}
P="The capital of France is"
for r in $(seq "$ROUNDS"); do
  for d in $FD; do
    s=$(env -u VK_ICD_FILENAMES "$B" generate -m "$M" -p "$P" -n "$N" --device "$d" --no-display-prompt 2>&1 >/dev/null | grep tokens/s)
    echo "round $r forja $d: ${s##* at }"
  done
  for d in $LD; do
    ngl=99; [ "$d" = none ] && ngl=0
    s=$(env -u VK_ICD_FILENAMES "$L/llama-completion" -m "$M" -p "$P" -n "$N" --temp 0 -dev "$d" -ngl $ngl -no-cnv --no-display-prompt 2>&1 >/dev/null | grep "  eval time")
    echo "round $r llama $d: $(echo "$s" | sed -E 's/.*, +([0-9.]+) tokens per second.*/\1 tokens\/s/')"
  done
done
