#!/bin/sh
# Descarga modelos de Hugging Face, en revisiones fijas y con el SHA-256 comprobado.
#
#   scripts/download-models.sh [DIR] [MODELO...]
#
# DIR es por defecto $TRANSLATE_RS_MODELS o ~/.local/share/translate-rs. Sin modelos, baja los dos
# pequeños: opus-mt-es-en y opus-mt-en-es. Los demás son opus-mt-tc-big-en-es,
# index-translate-2b (4,6 GB), hy-mt2-1.8b (4,1 GB) y madlad400-3b-mt (11,8 GB). Licencias: docs/LICENCIAS.md.
set -eu

here=$(cd "$(dirname "$0")" && pwd)
dir=${1:-${TRANSLATE_RS_MODELS:-$HOME/.local/share/translate-rs}}
[ $# -gt 0 ] && shift
[ $# -gt 0 ] || set -- opus-mt-es-en opus-mt-en-es

for model in "$@"; do
    repo=Helsinki-NLP/$model
    files="README.md config.json generation_config.json vocab.json source.spm target.spm pytorch_model.bin"
    case $model in
    opus-mt-es-en) rev=c96e2c5399ebfae4fc43d9669556b9afa74bb69d ;;
    opus-mt-en-es) rev=5bc4493d463cf000c1f0b50f8d56886a392ed4ab ;;
    opus-mt-tc-big-en-es) rev=8f4d4924189681076e9c642b2fd85278d793fd4d ;;
    index-translate-2b)
        repo=IndexTeam/Index-Translate-2B rev=9bc08445315723eb9b77d1b93505915eb03c3f01
        files="README.md config.json generation_config.json tokenizer.json tokenizer_config.json model.safetensors" ;;
    hy-mt2-1.8b)
        repo=tencent/Hy-MT2-1.8B rev=2518b5470cae9c6752518a7b2d2cdbebcde2e622
        files="README.md LICENSE.txt config.json generation_config.json chat_template.jinja tokenizer.json tokenizer_config.json model.safetensors" ;;
    madlad400-3b-mt)
        repo=google/madlad400-3b-mt rev=fa184c675da0b5c9e1c8694fccd4e12e2d422094
        files="README.md config.json generation_config.json spiece.model model.safetensors" ;;
    *) echo "modelo desconocido: $model" >&2; exit 1 ;;
    esac
    mkdir -p "$dir/$model"
    for file in $files; do
        [ -s "$dir/$model/$file" ] && continue
        echo "$model/$file"
        curl -fL --retry 3 -sS -o "$dir/$model/$file.part" \
            "https://huggingface.co/$repo/resolve/$rev/$file"
        mv "$dir/$model/$file.part" "$dir/$model/$file"
    done
    grep "  $model/" "$here/models.sha256" | (cd "$dir" && sha256sum -c --quiet -)
done
echo "modelos en $dir"
