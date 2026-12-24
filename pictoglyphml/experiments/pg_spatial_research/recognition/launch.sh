#!/usr/bin/env bash
set -euo pipefail
umask 077

if (( $# < 2 )); then
    printf 'Usage: bash launch.sh OUTPUT (--nca QUEUE --classifier CLASSIFIER [options] | --resume)\n' >&2
    exit 2
fi

out=$(realpath -m -- "$1")
shift
cd "$(dirname -- "$0")/../../../.."
if [[ ! -d "$(dirname -- "$out")" ]]; then
    printf 'Check the mount and parent of %s\n' "$out" >&2
    exit 1
fi
if [[ $1 == --resume ]]; then
    if [[ ! -f "$out/run.json" || -e "$out/PAUSE" ]]; then
        printf 'Resume requires run.json and no PAUSE marker under %s\n' "$out" >&2
        exit 1
    fi
elif [[ -e "$out" ]]; then
    printf 'Choose a new directory or use --resume for %s\n' "$out" >&2
    exit 1
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
log=$(mktemp "$out.XXXXXXXX.log")
nohup python -B -u -m pictoglyphml.experiments.pg_spatial_research.recognition \
    --output "$out" "$@" > "$log" 2>&1 < /dev/null &
pid=$!
printf 'PID %s\nLog %s\nReport %s/index.html\n' "$pid" "$log" "$out"
tail -n +1 --pid="$pid" -f "$log"
wait "$pid"
if [[ -f "$out/index.html" ]] && command -v wslpath >/dev/null; then
    wslpath -w "$out/index.html"
fi
