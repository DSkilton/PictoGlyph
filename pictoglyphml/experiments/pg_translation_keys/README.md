# PictoGlyph translation keys

This reference layer adds multilingual texts and evidence about writing systems to a **new** SQLite snapshot. It uses only the Python 3.11 standard library, runs offline on the CPU and leaves the source export, split assignments, model graphs and training approvals untouched.

## Run it

From the repository root in WSL, with the pictoglyph environment active, run

```bash
LAB=pictoglyphml/experiments/pg_translation_keys
python -B -m unittest discover -s "$LAB/tests" -v &&
bash "$LAB/launch.sh"
```

The launcher uses `PICTOGLYPH_RESEARCH_ROOT` (default `/srv/research/PictoGlyph/research`) and looks for `annotations/knowledge-graph-20261216-114355/knowledge-graph.sqlite3`. It prints a Windows path to the explorer if wslpath is available. When the default database is absent, the launcher explicitly announces a standalone build. Set `GRAPH` to require a particular existing snapshot. Set `GRAPH_SHA` to an independently recorded SHA-256 to check its identity. Without that value the launcher computes the current file hash to detect changes while copying. Set `OUT_KEYS` to choose an unused destination directory.

For a standalone build anywhere, run

```bash
python -B -m pictoglyphml.experiments.pg_translation_keys --output ./keys-reference
```

For an explicit extension of a private, stable export, run

```bash
python -B -m pictoglyphml.experiments.pg_translation_keys --output "$OUT_KEYS" --database "$GRAPH" --sha256 "$GRAPH_SHA"
```

### What you get

* `index.html` is a self-contained interactive explorer. Start at the Rosetta Stone, select Ancient Greek, open the Cippi of Malta and follow Phoenician to Karatepe. The source links open external institutional pages only when selected.
* `graph.json` and the explorer contain only the new reference layer. No original annotations enter these files.
* `knowledge-graph.sqlite3` holds the full result. **Keep any extended database private** because a copied graph may include reserved annotations. Candidate links to earlier records appear only in this database.
* `summary.json` gives the source and result hashes, counts and number of candidate matches. Zero matches means the reference layer is separate inside the same snapshot.

Use an unmodified source export for each build. The importer refuses an existing destination, a database with an active journal, WAL or triggers, and a snapshot already carrying this layer. The source tables must follow the PictoGlyph viewer schema `node(id,kind,properties)` and `edge(source,target,relation,properties)` with optional edge ID. Allow enough disk space for a copy of the source database and its journal. Only unique, same-type ID or label matches across script, language and artefact nodes get a `candidate_match` edge. These are unreviewed hints. Existing nodes retain their original IDs and properties.

## Evidence model

The eight focus entries are Egyptian hieroglyphs, cuneiform, historical Chinese writing, Linear B, the Coptic alphabet, the Phoenician alphabet, Maya hieroglyphs and Indus signs. Other scripts appear where a text requires them. The Indus entry connects to a documented seal and leaves the language open. A language stage and a script have separate identities. For instance, Coptic is a late stage of Egyptian, with a writing system based on Greek letters and additional Demotic signs.

Each artefact has one node per recorded text or language version. Follow `has_version → written_in` for its script, and `has_version → in_language` for its language. Use the same version node for both. The direct `uses_script` and `attests_language` relations support navigation. Combining all languages on an object with all scripts on that object would create spurious readings. A grouped witness such as the Cippi counts once. Separate placements of the same language version at Behistun also count once.

| Record | Language coverage | Scope |
| --- | --- | --- |
| Rosetta Stone, EA24 | Egyptian and Ancient Greek | Three script versions, acquisition ID rosetta-bm |
| Canopus Decree | Egyptian and Ancient Greek | Separate decree from the same series |
| Behistun | Old Persian, Elamite, Babylonian | Accounts with differences between versions |
| Cippi of Malta | Ancient Greek and Phoenician | Two pillars grouped as one bilingual witness |
| Karatepe-Aslantaş | Phoenician and Luwian | Bilingual inscription |
| Letoon | Lycian, Ancient Greek, Aramaic | The Aramaic portion is a summary |
| K.3118 | Sumerian and Akkadian | Bilingual incantations in cuneiform |
| Greek–Sahidic Psalter | Greek and Sahidic Coptic | Bilingual manuscript |
| Pyrgi | Etruscan and Phoenician | Related dedications, comparison only |
| Xi’an | Chinese and Syriac | Shared monument, comparison only |

The last two records use `has_text`, with no translation-key type. All links are source-backed reference assertions. The catalogue contains no machine-usable sign alignments, translations of unknown signs, training examples or inferred contact events. Dates and locations describe the record or its context, without asserting where a script originated. The eight keys are aids to comparison and vary in how closely their texts correspond.

To inspect the Rosetta pairings using SQLite, run this query against the result

```sql
SELECT v.id, json_extract(v.properties,'$.label') AS section,
       json_extract(s.properties,'$.label') AS script,
       json_extract(l.properties,'$.label') AS language
FROM edge a
JOIN node v ON a.target=v.id
JOIN edge w ON w.source=v.id AND w.relation='written_in'
JOIN node s ON s.id=w.target
JOIN edge t ON t.source=v.id AND t.relation='in_language'
JOIN node l ON l.id=t.target
WHERE a.source='pgkeys:artefact:rosetta-bm' AND a.relation='has_version'
ORDER BY v.id;
```

For review of connections to existing records, use the existing read-only viewer against the extended local snapshot. This optional step requires the multimodal lab dependencies. Keep its output private.

```bash
DB="$OUT_KEYS/knowledge-graph.sqlite3"
python -B -m pictoglyphml.experiments.pg_multimodal_lab sqlite-graph \
    --database "$DB" --sha256 "$(sha256sum "$DB" | cut -d' ' -f1)" \
    --focus pgkeys:artefact:rosetta-bm --output "$OUT_KEYS/rosetta-neighbours"
```

To add another record, edit `catalogue.json`, link institutional sources, declare each section’s role and script–language pair, and test the pairings before regenerating the snapshot.
