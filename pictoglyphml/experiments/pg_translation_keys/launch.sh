#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."

root=${PICTOGLYPH_RESEARCH_ROOT:-/srv/research/PictoGlyph/research}
if [[ "$root" == /srv/research/* ]]; then
    mountpoint -q /srv/research || { echo 'Missing research mount' >&2; exit 1; }
fi
[[ -d "$root" ]] || { echo "Missing research directory $root" >&2; exit 1; }
base=${GRAPH:-"$root/annotations/knowledge-graph-20261216-114355/knowledge-graph.sqlite3"}
output=${OUT_KEYS:-"$root/post-submission/translation-keys-$(date +%Y%m%d-%H%M%S)"}
options=()
if [[ -f "$base" ]]; then
    expected=${GRAPH_SHA:-$(sha256sum "$base" | cut -d' ' -f1)}
    echo "Copying $base · $expected"
    options=(--database "$base" --sha256 "$expected")
elif [[ -n "${GRAPH:-}" || -n "${GRAPH_SHA:-}" || -e "$base" ]]; then
    echo "Cannot read requested graph $base" >&2
    exit 1
else
    echo "No default graph found. Building the standalone reference graph."
fi
python -B -m pictoglyphml.experiments.pg_translation_keys --output "$output" "${options[@]}"
if command -v wslpath >/dev/null; then
    wslpath -w "$output/index.html"
fi
