#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$(realpath "$0")")/../../.."
out=${1:?Usage: bash launch.sh OUTPUT [--library LIBRARY] [--graph P99] [--resume]}
shift
printf 'Study directory %s\n' "$out"
python -B -u -m pictoglyphml.experiments.pg_image_library submit --output "$out" "$@"
if command -v wslpath >/dev/null; then
    wslpath -w "$out/result/index.html"
fi
