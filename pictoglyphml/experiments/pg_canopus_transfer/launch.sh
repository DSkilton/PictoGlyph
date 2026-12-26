#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
base="${PICTOGLYPH_RESEARCH_ROOT:-/srv/research/PictoGlyph/research}/post-submission"
if [[ "$base" == /srv/research/* ]] && ! mountpoint -q /srv/research; then
    echo "Research drive is not mounted" >&2
    exit 1
fi
input=${ROSETTA_OUT:-"$base/rosetta-20261226-115950"}
output=${CANOPUS_OUT:-"$base/canopus-$(date +%Y%m%d-%H%M%S)"}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "Study directory $output"
python -B -u -m pictoglyphml.experiments.pg_canopus_transfer --rosetta "$input" --output "$output" "$@"
if command -v wslpath >/dev/null; then
    wslpath -w "$output/index.html"
fi
