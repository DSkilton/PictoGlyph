#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export PICTOGLYPH_RESEARCH_ROOT="${PICTOGLYPH_RESEARCH_ROOT:-/srv/research/PictoGlyph/research}"
export GPUQ="${GPUQ:-/mnt/e/ml/projects/gpu-queue}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ $# -eq 0 ]]; then set -- status; fi
if [[ "$1" == test || "$1" == run ]]; then
    [[ $# -eq 1 ]] || { echo "Unexpected arguments." >&2; exit 1; }
    for package in pg_scaling pg_expert_memory; do
        CUDA_VISIBLE_DEVICES="" python -B -m unittest discover -s "pictoglyphml/experiments/$package/tests"
    done
    if [[ "$1" == test ]]; then exit 0; fi
fi
if [[ "$PICTOGLYPH_RESEARCH_ROOT" == /srv/research/* ]] && ! mountpoint -q /srv/research; then
    echo "Mount /srv/research first." >&2
    exit 1
fi
if [[ "$PICTOGLYPH_RESEARCH_ROOT" == /srv/research/* && "$GPUQ" == /mnt/e/* ]]; then
    export PICTOGLYPH_MODEL_ROOT="${PICTOGLYPH_MODEL_ROOT:-/mnt/e/ml/models/PictoGlyph}"
fi
if [[ "$1" == recall ]]; then
    shift
    exec python -B -m pictoglyphml.experiments.pg_scaling.recall --scope "${PG_EXPERT_SCOPE:-core}" "$@"
fi
exec python -B -u -m pictoglyphml.experiments.pg_scaling "$@"
