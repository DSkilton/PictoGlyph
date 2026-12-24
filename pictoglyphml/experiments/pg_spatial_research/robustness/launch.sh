#!/usr/bin/env bash
set -euo pipefail
umask 077

if (( $# < 2 )); then
    printf 'Usage: bash launch.sh OUTPUT (--recognition RUN --release-sha256 SHA [--context-runs PRIOR] | --resume)\n' >&2
    exit 2
fi

out=$(realpath -m -- "$1")
shift
if [[ ! -d "$(dirname -- "$out")" ]]; then
    printf 'Check the mount and parent folder for %s\n' "$out" >&2
    exit 1
fi
if [[ $1 == --resume ]]; then
    if [[ ! -f "$out/run.json" || -e "$out/PAUSE" ]]; then
        printf 'Resume requires run.json and no PAUSE marker under %s\n' "$out" >&2
        exit 1
    fi
elif [[ -e "$out" ]]; then
    printf 'Output exists. Check %s/progress.json or use --resume.\n' "$out" >&2
    exit 1
fi

exec 9>> "$out.launch.lock"
if ! flock -n 9; then
    printf 'This experiment is already running in %s\n' "$out" >&2
    exit 1
fi
repo=$(cd "$(dirname -- "$0")/../../../.." && pwd)
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
log=$(mktemp "$out.XXXXXXXX.log")
nohup python -P -B -u -m pictoglyphml.experiments.pg_spatial_research.robustness \
    --output "$out" "$@" > "$log" 2>&1 < /dev/null &
pid=$!
printf 'PID %s\nLog %s\nOutput %s\n' "$pid" "$log" "$out"
tail -n +1 --pid="$pid" -f "$log"
wait "$pid"
if [[ -f "$out/index.html" ]] && command -v wslpath >/dev/null; then
    wslpath -w "$out/index.html"
fi
