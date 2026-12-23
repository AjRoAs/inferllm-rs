#!/bin/sh
# Descarga modelos OPUS-MT de Hugging Face, en revisiones fijas y con el SHA-256 comprobado.
#
#   scripts/download-models.sh [DIR] [MODELO...]
#
# DIR es por defecto $TRANSLATE_RS_MODELS o ~/.local/share/translate-rs. Sin modelos, baja los dos
# pequeños: opus-mt-es-en y opus-mt-en-es. Licencias: docs/LICENCIAS.md.
set -eu

here=$(cd "$(dirname "$0")" && pwd)
dir=${1:-${TRANSLATE_RS_MODELS:-$HOME/.local/share/translate-rs}}
[ $# -gt 0 ] && shift
[ $# -gt 0 ] || set -- opus-mt-es-en opus-mt-en-es

for model in "$@"; do
    case $model in
    opus-mt-es-en) rev=c96e2c5399ebfae4fc43d9669556b9afa74bb69d ;;
    opus-mt-en-es) rev=5bc4493d463cf000c1f0b50f8d56886a392ed4ab ;;
    opus-mt-tc-big-en-es) rev=8f4d4924189681076e9c642b2fd85278d793fd4d ;;
    opus-mt-tc-big-cat_oci_spa-en) rev=bf61da0ad53492bb780ec0b2c52981b9c95332e9 ;;
    *) echo "modelo desconocido: $model" >&2; exit 1 ;;
    esac
    mkdir -p "$dir/$model"
    for file in README.md config.json generation_config.json vocab.json source.spm target.spm pytorch_model.bin; do
        [ -s "$dir/$model/$file" ] && continue
        echo "$model/$file"
        curl -fL --retry 3 -sS -o "$dir/$model/$file.part" \
            "https://huggingface.co/Helsinki-NLP/$model/resolve/$rev/$file"
        mv "$dir/$model/$file.part" "$dir/$model/$file"
    done
    grep "  $model/" "$here/models.sha256" | (cd "$dir" && sha256sum -c --quiet -)
done
echo "modelos en $dir"
