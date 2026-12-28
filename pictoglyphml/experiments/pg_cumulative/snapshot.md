# Including a PictoGlyph SQLite snapshot

Use an existing, stable export of the PictoGlyph knowledge graph. The December translation keys export includes the earlier graph plus the multilingual reference catalogue. Select one snapshot containing the evidence you want to see. Omit `--sqlite` to build from the other local sources alone.

From the PictoGlyph checkout in the active environment, run

```bash
export PICTOGLYPH_RESEARCH_ROOT=/srv/research/PictoGlyph/research
BASE="$PICTOGLYPH_RESEARCH_ROOT/post-submission"
SNAPSHOT="$BASE/translation-keys-20261226-112106/knowledge-graph.sqlite3"
DEST="$BASE/cumulative-$(date +%Y%m%d-%H%M%S)"

mountpoint -q /srv/research &&
test -f "$SNAPSHOT" &&
python -B -m pictoglyphml.experiments.pg_cumulative graph \
  --output "$DEST" --sqlite "$SNAPSHOT"
```

This local graph build needs no GPU. Use a closed database without a live journal, WAL, triggers or symlinks. The importer opens the snapshot read-only and rejects dangling links or a change in file identity, size or modification time during the scan. It checks every input node and edge without limiting the graph to a sample. It indexes identifiers and metadata relationships in memory and streams the graph into the new registry.

## Reading the filters

- **Script** describes the writing system. **Language** depends on a recorded language assertion. The Rosetta Stone links to three scripts and two languages. Follow an individual version for the particular pairing.
- **Material, representation, place and time** come from recorded properties or assertions. An observation can inherit its manuscript's facets via `OCCURS_IN`. Multiple values remain visible. A manuscript's date describes the record or edition. It cannot establish when the sign originated.
- **Unicode** entries may link to catalogue signs via `same_codepoint`. This means only that their encodings match. A candidate mapping from a publisher label retains its provisional status. Script extensions remain separate edges.
- **Provenance** for this input is `Knowledge graph`. Existing translation key identities are reused after checking their kind and label. Other nodes retain separate, namespaced identities even if their labels coincide.

## Checking coverage

Open `index.html` locally. In `manifest.json`, the `snapshot` section records the source SHA-256, accepted node and edge rows, skipped rows and additional encoding bridges. The overall totals count distinct graph nodes and relationships after shared identities are combined. These include manuscripts, sources, scores and metadata as well as symbols.

Only use trusted development or reference exports. The projection excludes flagged private or reserved records, unsupported splits, review nodes and their affected links. It limits displayed properties, omits raw notebook content, paths, reviewer fields and evidence prose, and masks unsafe identifiers. These checks rely on the source marking its partitions correctly. Keep the graph private. Import does not grant rights to redistribute, train on the data or evaluate the reserved test set.
