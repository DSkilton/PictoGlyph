#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export GPUQ="${GPUQ:-/mnt/e/ml/projects/gpu-queue}"
export PICTOGLYPH_RESEARCH_ROOT="${PICTOGLYPH_RESEARCH_ROOT:-/srv/research/PictoGlyph/research}"
export PICTOGLYPH_MODEL_ROOT="${PICTOGLYPH_MODEL_ROOT:-/mnt/e/ml/models/PictoGlyph}"
export PG_EXPERT_SCOPE=core
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset SCOPE132
base="$PICTOGLYPH_RESEARCH_ROOT/post-submission"
if ! mountpoint -q /srv/research || ! mountpoint -q /mnt/e || [[ ! -f "$base/image-queue-p116-p131/batch.json" ]]; then
    echo "Check /srv/research, /mnt/e and the original image batch." >&2
    exit 1
fi
if [[ $# != 1 || ! "$1" =~ ^[1-9][0-9]*$ ]]; then
    echo "Pass the original failed job number, for example 116." >&2
    exit 1
fi
if [[ ! -f "$GPUQ/gpuq/session.py" || ! -f "$GPUQ/gpuq/guard_cli.py" ]]; then
    echo "Check the GPUQ directory and its safety guard." >&2
    exit 1
fi
echo "Checking recovery and sequencing on isolated CPU fixtures"
CUDA_VISIBLE_DEVICES="" python -B -m unittest --buffer tools.test_resnet_resume tools.test_p151_stages tools.test_queue_through_p151
log="$(mktemp "$base/recovery-$1-p151.XXXXXXXX.log")"
nohup python -B -u -m tools.queue_through_p151 "$1" >>"$log" 2>&1 </dev/null &
pid=$!
echo "Launcher PID $pid"
echo "Log $log"
echo "Ctrl+C stops watching. Keep WSL awake and stay on this branch."
tail --pid="$pid" -n +1 -f "$log"
wait "$pid"
