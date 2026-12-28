#!/usr/bin/env bash
set -euo pipefail
umask 077

cd "$(dirname "$0")/.."
export PICTOGLYPH_RESEARCH_ROOT="${PICTOGLYPH_RESEARCH_ROOT:-/srv/research/PictoGlyph/research}"
export GPUQ="${GPUQ:-/mnt/e/ml/projects/gpu-queue}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
control="$PICTOGLYPH_RESEARCH_ROOT/post-submission/image-queue-p116-p131"

if [[ "$PICTOGLYPH_RESEARCH_ROOT" == /srv/research/* ]] && ! mountpoint -q /srv/research; then
    echo "Mount /srv/research first." >&2
    exit 1
fi

case "${1:-prepare}" in
    prepare)
        python -B -c 'import numpy, PIL, torch, pyarrow, yaml'
        python -B "$GPUQ" status
        echo "Checking the launcher with temporary CPU fixtures. This does not submit GPU jobs."
        CUDA_VISIBLE_DEVICES="" python -B -m unittest tools.test_image_plans tools.test_image_controls tools.test_image_catalogue tools.test_queue_images
        python -B -u -m tools.queue_images prepare --with-p115
        ;;
    run)
        if [[ "$#" -ne 2 || "$2" != "--local-academic" ]]; then
            echo "Run prepare first. Use run --local-academic to confirm private training and scoring of the included sources." >&2
            exit 1
        fi
        [[ -f "$control/batch.json" ]] || { echo "Run prepare first." >&2; exit 1; }
        python -B -u -m tools.queue_images prepare --with-p115
        log="$(mktemp "$control/launcher.XXXXXXXX.log")"
        nohup python -B -u -m tools.queue_images run --with-p115 --local-academic --follow >>"$log" 2>&1 </dev/null &
        pid=$!
        echo "Launcher PID $pid"
        echo "Log $log"
        echo "Use Ctrl+C to stop watching the log. The launcher and GPU queue continue."
        tail -n 30 --pid="$pid" -f "$log"
        wait "$pid"
        ;;
    status)
        python -B -u -m tools.queue_images status
        ;;
    *)
        echo "Use prepare, run --local-academic or status." >&2
        exit 1
        ;;
esac
