#!/bin/bash
# Importance matrices of inferllm-rs and llama.cpp, the same types quantized by both with them, and
# the perplexity of each.
#
# Usage: PYTHON=venv/bin/python scripts/quant_gguf.sh LLAMA_DIR BIN MODEL-F32.gguf CALIBRATION.txt TEST.txt OUT_DIR [DEVICE]
#
# The environment needs numpy and gguf.
set -e
L=$1 B=$2 F=$3 CAL=$4 T=$5 Q=$6 D=${7:-cuda:0}
HERE=$(dirname "$0")
mkdir -p "$Q"
llama() { LD_LIBRARY_PATH=$L "$L/$1" "${@:2}"; }
convert() { "$B" convert -m "$F" -o "$Q/f.gguf" --quant "$1,token_embd=q8_0" --device cpu "${@:2}" > /dev/null 2>&1; }
ppl() { "$B" perplexity -m "$1" -f "$T" --device "$D" 2>&1 | tail -1; }

llama llama-imatrix -m "$F" -dev none -ngl 0 -f "$CAL" -c 512 --chunks 128 -o "$Q/llama.gguf" > "$Q/llama.log" 2>&1
"$B" imatrix -m "$F" -f "$CAL" --chunks 128 -o "$Q/ours.gguf" --device "$D" 2>&1 | tail -1
"$PYTHON" "$HERE/compare_gguf.py" imatrix "$Q/ours.gguf" "$Q/llama.gguf"
echo "f32: $(ppl "$F")"
for pair in Q2_K:q2_k Q3_K_S:q3_k Q4_K_S:q4_k Q5_K_S:q5_k Q6_K:q6_k Q4_0:q4_0 Q4_1:q4_1 Q5_0:q5_0 Q5_1:q5_1 \
  IQ4_NL:iq4_nl IQ4_XS:iq4_xs IQ3_S:iq3_s; do
  theirs=${pair%%:*} ours=${pair##*:}
  echo "== $ours"
  # The embedding has no importances: Q8_0 on both sides.
  llama llama-quantize --pure --token-embedding-type q8_0 --imatrix "$Q/llama.gguf" "$F" "$Q/l.gguf" "$theirs" > "$Q/quantize.log" 2>&1
  convert "$ours" --imatrix "$Q/llama.gguf"
  "$PYTHON" "$HERE/compare_gguf.py" model "$Q/f.gguf" "$Q/l.gguf"
  echo "llama.cpp, its matrix:   $(ppl "$Q/l.gguf")"
  convert "$ours" --imatrix "$Q/ours.gguf"
  echo "inferllm-rs, its matrix: $(ppl "$Q/f.gguf")"
  convert "$ours"
  echo "no matrix:               $(ppl "$Q/f.gguf")"
done
rm -f "$Q/l.gguf" "$Q/f.gguf"
