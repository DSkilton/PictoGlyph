#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export PICTOGLYPH_RESEARCH_ROOT="${PICTOGLYPH_RESEARCH_ROOT:-/srv/research/PictoGlyph/research}"
export GPUQ="${GPUQ:-/mnt/e/ml/projects/gpu-queue}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
module=pictoglyphml.experiments.pg_experts
if [[ "${1:-}" != test && "$PICTOGLYPH_RESEARCH_ROOT" == /srv/research/* ]] && ! mountpoint -q /srv/research; then
    echo "Mount /srv/research first." >&2
    exit 1
fi
check_expert_suite() {
    CUDA_VISIBLE_DEVICES="" python -B -m unittest discover -s pictoglyphml/experiments/pg_experts/tests
}
compare_image_experts() {
    local previous seed out
    previous="$(bash tools/queue_resnet.sh results)"
    for seed in 119 17 42; do
        out="$previous-visual-p147"
        if [[ "$seed" != 119 ]]; then out="$out-s$seed"; fi
        CUDA_VISIBLE_DEVICES="" python -B -u -m "$module.visual" --previous "$previous" --output "$out" --seed "$seed"
    done
}
if [[ $# -eq 0 ]]; then set -- status; fi
case "$1" in
    all|run|images|test)
        [[ $# -eq 1 ]] || { echo "Unexpected arguments." >&2; exit 1; }
        if [[ "$1" != images ]]; then check_expert_suite; fi
        if [[ "$1" == all || "$1" == run ]]; then python -B -u -m "$module" run; fi
        if [[ "$1" == all || "$1" == images ]]; then compare_image_experts; fi
        ;;
    status|results|complete|pilot) exec python -B -u -m "$module" "$@" ;;
    *) echo "Choose all, run, images, test, status, results, complete or pilot." >&2; exit 1 ;;
esac
