#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$(realpath "$0")")/../../.."
root=${PICTOGLYPH_RESEARCH_ROOT:-/srv/research/PictoGlyph/research}
base="$root/post-submission"
case "$root" in
    /srv/research|/srv/research/*) mountpoint -q /srv/research || { echo "Mount /srv/research first." >&2; exit 1; } ;;
esac
out=${1:-"$base/knowledge-$(date +%Y%m%d-%H%M%S)"}
if (( $# )); then shift; fi
test -d "$base" && test ! -e "$out" || { echo "Check the research root and use a fresh output directory." >&2; exit 1; }
mod=pictoglyphml.experiments.pg_cumulative
if [[ ${1:-} == --fetch ]]; then
    shift
    python -B -u -m "$mod.catalogues" --root "$root" --fetch-maya --fetch-corpora
fi
extras=()
if [[ -n ${GRAPH:-} ]]; then
    extras+=(--sqlite "$GRAPH")
fi
iso=${ISO639:-/usr/share/iso-codes/json/iso_639-3.json}
if [[ -f "$iso" ]]; then
    extras+=(--languages "$iso")
else
    echo "No ISO 639-3 file found. Only source languages will be included." >&2
fi
python -B -u -m "$mod" graph --root "$root" --output "$out" --unicode "${extras[@]}" "$@"
if command -v wslpath >/dev/null; then
    wslpath -w "$out/index.html"
fi
