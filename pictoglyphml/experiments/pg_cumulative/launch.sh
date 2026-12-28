#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$(realpath "$0")")/../../.."
out=${1:?Usage: bash launch.sh OUTPUT --previous P91_P98_OUTPUT [--resume]}
shift
printf 'Study directory %s\n' "$out"
python -B -u -m pictoglyphml.experiments.pg_cumulative submit --output "$out" "$@"
if command -v wslpath >/dev/null; then
    wslpath -w "$out/index.html"
fi
