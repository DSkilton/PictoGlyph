#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$(realpath "$0")")/../../.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if (( $# < 1 )); then
    printf 'Usage: bash launch.sh OUTPUT [--resume] [--offline] [--sources sicily lire hiragana]\n' >&2
    exit 2
fi
out=$(realpath -m "$1")
shift
if [[ "$out" == /srv/research/* ]]; then
    mountpoint -q /srv/research || { echo "Research mount is absent" >&2; exit 1; }
fi
mkdir -p "$(dirname "$out")"
log=$(mktemp "$out.XXXXXXXX.log")
nohup python -B -u -m pictoglyphml.experiments.pg_contextual_research --output "$out" "$@" >"$log" 2>&1 </dev/null &
pid=$!
printf 'Worker %s\nLog %s\nReport %s/index.html\n' "$pid" "$log" "$out"
tail --pid="$pid" -n +1 -f "$log"
wait "$pid"
if command -v wslpath >/dev/null; then
    wslpath -w "$out/index.html" || true
fi
