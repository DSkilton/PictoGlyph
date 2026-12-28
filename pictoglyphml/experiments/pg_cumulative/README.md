# PictoGlyph · Cumulative knowledge

P99 combines the available sources into an offline, searchable 3D atlas and a local SQLite index. P100–P106 test how well earlier sign models retain and reuse evidence. The atlas can be built on its own. Keep the outputs on the research drive. The project code contains no bundled research data.

## Build the atlas from WSL

Run these commands in the existing checkout on the cumulative knowledge branch. Finish any studies that rely on a different checkout before changing branch.

```bash
cd /mnt/e/ml/projects/pictoglyph
conda activate pictoglyph
export PICTOGLYPH_RESEARCH_ROOT=/srv/research/PictoGlyph/research
export BASE="$PICTOGLYPH_RESEARCH_ROOT/post-submission"
export LAB=pictoglyphml/experiments/pg_cumulative
export GRAPH="$BASE/translation-keys-20261226-112106/knowledge-graph.sqlite3"
export KNOWLEDGE="$BASE/knowledge-$(date +%Y%m%d-%H%M%S)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

mountpoint -q /srv/research &&
test -f "$GRAPH" &&
python -B -m unittest discover -s "$LAB/tests" -v &&
bash "$LAB/atlas.sh" "$KNOWLEDGE" --fetch
```

Open the printed path in Windows File Explorer with **Win + E**. Paste it in the address bar. You can print it again with `wslpath -w "$KNOWLEDGE/index.html"`. No web server, remote fonts or account are required. Large snapshots need a desktop browser with enough memory. The HTML includes the underlying records, so keep it private.

- The first build verifies existing caches and fetches missing pinned P57/P58, Rosetta and Maya inputs. Omit `--fetch` to use available files offline. See [catalogues](catalogues.md). A partial build lists missing panels in the manifest.
- The wrapper reads the original [SQLite snapshot](snapshot.md) if GRAPH is set. Run `unset GRAPH` for a build without that database. An explicitly selected missing or unsafe database stops the build.
- The wrapper enables the [Unicode reference](unicode_index.md) using FontTools. It adds the local ISO 639-3 language list if available at `/usr/share/iso-codes/json/iso_639-3.json` or the path in ISO639. Ubuntu's iso-codes package supplies the file. Language references include a class and code. A same_label link only records a spelling match.
- To include an earlier trusted standalone atlas containing the graphs JSON block, append `--atlas "$BASE/atlas-20261228-121946.html"` to the wrapper command. This is optional. It imports supported research, discovery, Rosetta and reference panels. The old HTML is parsed as text. Archived graphs carry their own provenance and are not treated as verified model runs.
- For a compact offline build with the study graphs and core catalogues, use the following command. Every rebuild takes a fresh destination.

```bash
python -B -m pictoglyphml.experiments.pg_cumulative graph \
  --root "$PICTOGLYPH_RESEARCH_ROOT" --output "$BASE/compact-$(date +%Y%m%d-%H%M%S)"
```

## Try these paths

| Question | In the atlas |
| --- | --- |
| What is recorded in Demotic? | Choose **Demotic**, then **Records**. Search for **nti**, open the word and filter its connections by **editorial**. The alignments can be many-to-many. |
| What is known about a particular sign? | Search **AB81**. Expand **Evidence and sources**, open the source objects and try **Two hops**. Compare the catalogue ID, the encoded character and the surrounding objects. |
| Which signs occur on the objects from one site? | Choose **Linear A**, switch the category to **Site or place**, choose **Haghia Triada**, then **Signs on matching objects**. The list ranks signs by distinct objects. Matching objects appear first in the connections panel. |
| Where is the conflicting evidence? | Select **Evidence for or against**. Compare supporting, challenging and inconclusive observations, then trace their origins. |
| How do I compare studies? | Select **Source or study**, or choose **Experiment** and narrow by **Training selection**. Open a score and follow the links back to the saved fit. |
| Can I browse all language codes? | Choose **Language** and type into **Filter groups**. A language reference can have no linked script. |

The graph renders a sample with exact counts. Records pages cover the entire filtered set. Drag to rotate, pinch or scroll to zoom, hover for a label and select a dot for details. The side panel lists all direct edges, including those outside your current filters. Filter those links or page down to see more. **Back** retraces a selection. **Reset view** clears all filters. Each new category adds a condition. Remove a chip to broaden the view. Missing fields stay visible under **Not recorded**. A record with several descriptions may match multiple groups.

## What accumulates

Every build scans saved studies directly under post-submission. It reads supported P28/P29, P75–P98 evidence graphs and complete pNN-pNN-* development plans with matching receipts and artifact checksums. The manifest shows which sources were available and which candidate studies were skipped. Earlier runs without compatible evidence exports need their own adapters. The builder does not scrape arbitrary reports, raw image folders, notebooks or submission directories.

- Stable node IDs and directed (source, relationship, target) keys merge repeated evidence. Distinct source descriptions, scores and link attributes survive. Shared objects do not become independent replications by reappearing in several studies. Distinct IDs can still refer to the same physical object in different catalogues.
- Linear A catalogue labels connect matching subjects and patterns when there is one matching sign or sequence ID. This preserves the difference between an editorial label, an observation and a proposed reading. Grouping by place never establishes a sign's origin.
- The read-only input studies and checkpoints remain the source of truth. The SQLite registry contains node, description, edge, evidence, provenance, run, artifact and manifest tables. The snapshot includes file hashes, without copying training weights into the page. Keep the original run directories. Each new build scans them again, without modifying older snapshots.
- Inspect `manifest.json` and `checksums.json`. Scores and validation observations are for comparison. The registry is excluded from the model inputs. See [retention protocol](learning.md) for the training-only evidence and control experiments.

## Optional GPU study

The graph runs on CPU. The seven model studies use gpuq with one job per phase and four matched arms each. Use the same Conda environment as the complete P91–P98 study. These commands locate the newest candidate with P97 weights. The launcher checks its sources, code, cohort and all saved results before fitting. To choose a particular run, set OUT98 to that original path.

```bash
export GPUQ=/mnt/e/ml/projects/gpu-queue
export OUT98="$(find "$BASE" -mindepth 3 -maxdepth 3 -type f -path '*/p91-p98-*/P97-full/p97-parent.npz' -printf '%h\n' | sort -r | head -1 | sed 's|/P97-full$||')"
printf 'P97 source %s\n' "$OUT98"
```

If no complete P97 run exists, the earlier pair-only study cannot supply weights. In that case run this once and wait for **32/32** with successful jobs.

```bash
export OUT98="$BASE/p91-p98-$(date +%Y%m%d-%H%M%S)"
bash pictoglyphml/experiments/pg_pattern_research/launch.sh "$OUT98" --scope all
python -B -m pictoglyphml.experiments.pg_pattern_research status --output "$OUT98"
```

With a complete parent, run the following commands.

```bash
export OUT106="$BASE/p100-p106-$(date +%Y%m%d-%H%M%S)"
mountpoint -q /srv/research &&
test -f "$OUT98/P97-full/p97-parent.npz" &&
python -B "$GPUQ" status &&
bash "$LAB/launch.sh" "$OUT106" --previous "$OUT98"
```

Keep the checkout in place while these run. Check progress with the same OUT106 path.

```bash
python -B -m pictoglyphml.experiments.pg_cumulative status --output "$OUT106"
cat "$OUT106/highlights.csv"
wslpath -w "$OUT106/index.html"
```

Expect 28 verified results and seven successful jobs. To retry interrupted work use `bash "$LAB/launch.sh" "$OUT106" --resume`. For a separate local CPU check use `python -B -m pictoglyphml.experiments.pg_cumulative public-check --research-root "$PICTOGLYPH_RESEARCH_ROOT" --previous "$OUT98" --output "$BASE/p100-p106-cpu-$(date +%Y%m%d-%H%M%S)"`. Rebuild the atlas in a fresh directory after completion to include the new study. Nothing is automatically deployed.
