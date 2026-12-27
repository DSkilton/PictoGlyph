#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$(realpath "$0")")/../../.."
out=${1:?Usage: bash launch.sh OUTPUT --previous P43-P50_FOLDER [--offline] [--resume]}
shift
printf 'Study directory %s\n' "$out"
python -B -u -m pictoglyphml.experiments.pg_discovery_research submit --output "$out" "$@"
if command -v wslpath >/dev/null; then
    wslpath -w "$out/index.html"
fi
