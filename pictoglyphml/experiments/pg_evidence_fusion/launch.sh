#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$(realpath "$0")")/../../.."
if (( $# < 2 || $# > 3 )); then
    echo 'Usage: bash launch.sh OUTPUT INTEGRATED [GPU_QUEUE_DIR]' >&2
    exit 2
fi
out=$(realpath -m "$1")
prior=$(realpath -e "$2")
queue=${3:-/mnt/e/ml/projects/gpu-queue}
root=$(dirname "$(dirname "$prior")")
if [[ "$root" == /srv/research/* || "$out" == /srv/research/* ]]; then
    mountpoint -q /srv/research || { echo 'Research mount unavailable' >&2; exit 1; }
fi
[[ -f "$prior/summary.json" && -f "$prior/run.json" && "$out/" != "$prior/"* ]] || { echo 'Check the input and output directories' >&2; exit 1; }
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
module=pictoglyphml.experiments.pg_evidence_fusion
mkdir "$out"
nohup python -B -u -m "$module" text --integrated "$prior" --output "$out/text" --research-root "$root" --offline >"$out/text.log" 2>&1 </dev/null &
pid=$!
printf '%s\n' "$pid" >"$out/text.pid"
printf 'Text worker %s  %s/text.log\n' "$pid" "$out"
printf 'CPU report  %s/text/index.html\nGPU report  %s/images/index.html\n' "$out" "$out"
python -B -u -m "$module.submit" --queue "$queue" --integrated "$prior" --output "$out/images"
if command -v wslpath >/dev/null; then
    wslpath -w "$out" || true
fi
