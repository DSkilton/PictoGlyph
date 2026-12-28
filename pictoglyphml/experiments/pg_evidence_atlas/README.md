# PictoGlyph · Evidence atlas

Explore saved research graphs in one offline HTML file. The builder reads local snapshots without changing the original runs, GPU queue, production database or model weights.

## Build and open in WSL

From the PictoGlyph checkout, use the existing research environment. The command below includes completed studies and the [anonymous Linear A pair search](leads.md).

```bash
conda activate pictoglyph
export PICTOGLYPH_RESEARCH_ROOT=/srv/research/PictoGlyph/research
export ATLAS="$PICTOGLYPH_RESEARCH_ROOT/post-submission/atlas-$(date +%Y%m%d-%H%M%S).html"

mountpoint -q /srv/research &&
python -B -m pictoglyphml.experiments.pg_evidence_atlas \
  --root "$PICTOGLYPH_RESEARCH_ROOT" --discover --output "$ATLAS" &&
wslpath -w "$ATLAS"
```

Open the HTML in a browser. Each build needs a fresh filename in an existing directory. If the P58 SigLA cache is missing, omit `--discover`. To explore just the bundled translation-key catalogue, supply only `--output`.

## Explore the evidence

Pick a graph in the sidebar. Drag to orbit, zoom with the wheel or buttons, and hover to identify a node. Select it and follow a link to inspect the next node. **Back** retraces a step and **Reset view** restores the overview. Try searching for **KU-RO** or **HT 118**.

**Compare** matches stable node IDs and types, checking the corpus when supplied on both sides. A shared label alone is insufficient. Different studies may measure different things on the same tablet. A missing edge may simply reflect a different research question, filter or sample. A node's location in the layout has no chronological or geographic meaning.

## Sources and limits

| Option | What it reads |
| --- | --- |
| `--root DIR` | Looks under `DIR/post-submission` for P75–P82, P83–P90 and P91–P98 evidence graphs, older graph JSON exports and Rosetta summaries. It checks completed research graphs against their saved plans and checksummed results. Check the terminal for skipped sources and rebuild after active runs finish. |
| `--discover` | Uses the pinned `discovery-cache-v1/sigla-corpus.json` under `post-submission` for an offline CPU search. It freezes candidate pairs before checking validation. Recurrence alone cannot determine meaning. |
| `--include FILE` | Adds a graph JSON file or completed Rosetta `summary.json` explicitly. Rosetta views use saved P28 section overlaps and P29 contextual neighbours. Repeat the flag for more files. |
| `--sqlite FILE` | Adds a read-only excerpt of a stable PictoGlyph `knowledge-graph.sqlite3` export. Use `--search "Rosetta Stone"` to start at matching nodes and `--limit 1200` to cap links per excerpt. The allowed range is 1–10,000. Both incoming and outgoing links are followed. Active WAL or journal files block export. |

A graph JSON needs unique string node IDs, labels and types. Each edge needs a source, target and relation or type. The builder accepts regular JSON files up to 24 MiB and graphs with up to 25,000 nodes and 80,000 edges each. Identical ordered node and edge payloads appear once. Browser imports are useful for quick inspection. Use the builder with original run directories when provenance verification matters.

**Keep exports private.** The HTML embeds the included graphs. Only use trusted, permitted files. Separately supplied JSON can include arbitrary metadata. SQLite excerpts restrict displayed fields but may include reserved annotations. Use them for inspection only. Check rights, privacy and split boundaries before sharing or reusing evidence.

## Reusing what PictoGlyph has learned

1. Preserve each source run with its plan, input fingerprints, checkpoints where produced, audits, scores and checksums. Keep the original directories in place. The atlas is a view of that evidence.
2. Use the graph to find a claim, related objects, counterexamples and alternative explanations. Count a physical tablet once when both faces or repeated runs support the same claim.
3. Freeze a proposed rule before testing on fresh objects. Keep validation evidence out of training labels and features. Record failed replications alongside successful ones.
4. For compatible specialist training, the existing training workflow supports a checked parent checkpoint and explicitly reviewed training feedback. A new run must opt in. Building or browsing the atlas never trains a model.

Paste the Windows path printed by wslpath into File Explorer. This also works when launching explorer.exe from WSL is unavailable.

See the [P91–P98 studies](../pg_pattern_research/README.md) for a wider search and a controlled way to measure whether reusing old evidence helps.

## Maintenance

The viewer has three scripts. `model.js` indexes nodes, relationships and snapshot differences. `space.js` controls the 3D layout, projection and pointer gestures. `app.js` owns navigation, search and local imports. The compiler bundles these with CSS and JSON in one file. It makes no calls to external services. Generation of the full atlas uses the Python research environment. Viewing the HTML requires only a modern browser.

Run the tests in the repository root. The second command uses Node's built-in test runner, with no npm packages required.

```bash
LAB=pictoglyphml/experiments/pg_evidence_atlas
python -B -m unittest discover -s "$LAB/tests" -v
node --test "$LAB/tests/viewer.test.js"
```
