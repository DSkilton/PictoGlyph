#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export PICTOGLYPH_RESEARCH_ROOT="${PICTOGLYPH_RESEARCH_ROOT:-/srv/research/PictoGlyph/research}"
export GPUQ="${GPUQ:-/mnt/e/ml/projects/gpu-queue}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
module=pictoglyphml.experiments.pg_resnet_research
control="$PICTOGLYPH_RESEARCH_ROOT/post-submission/image-queue-p116-p131"

if [[ "$PICTOGLYPH_RESEARCH_ROOT" == /srv/research/* ]] && ! mountpoint -q /srv/research; then
    echo "Mount /srv/research first." >&2
    exit 1
fi

if [[ $# -eq 0 ]]; then set -- status; fi
case "$1" in
    run)
        [[ $# -eq 1 && -f "$control/batch.json" ]] || { echo "Use run with the existing P116–P131 batch." >&2; exit 1; }
        log="$(mktemp "$control/resnet.XXXXXXXX.log")"
        nohup bash tools/queue_resnet.sh _prepare >>"$log" 2>&1 </dev/null &
        pid=$!
        echo "Launcher PID $pid"
        echo "Log $log"
        echo "Ctrl+C stops watching the log. Keep WSL and the PC awake."
        tail --pid="$pid" -n 30 -f "$log"
        wait "$pid"
        ;;
    _prepare)
        echo "Checking P132–P139 on temporary CPU fixtures"
        CUDA_VISIBLE_DEVICES="" python -B -m unittest discover -s pictoglyphml/experiments/pg_resnet_research/tests
        exec python -B -u -m "$module" run
        ;;
    status|results|predict|complete)
        exec python -B -u -m "$module" "$@"
        ;;
    *)
        echo "Choose run, status [--verify], results, predict or complete." >&2
        exit 1
        ;;
esac
