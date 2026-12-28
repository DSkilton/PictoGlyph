# Reference inventories in the cumulative graph

The graph command reads local sources offline. It works with a partial library. Look under `catalogues.missing` in `manifest.json` for unavailable panels. An incorrect digest on a complete panel or an invalid explicit Maya input stops the build.

To add all eight optional public-source panels to an existing private research root, run the following from the PictoGlyph checkout before building the graph.

```bash
python -B -m pictoglyphml.experiments.pg_cumulative.catalogues \
  --root "$PICTOGLYPH_RESEARCH_ROOT" --fetch-corpora --fetch-maya
```

Use either switch on its own to stage just that group. The first reuses the [six P57/P58 panels](../pg_discovery_research/sources.md) under `post-submission/discovery-cache-v1` and a pinned `rosetta-*/ugarit.zip`. Missing sources download once. The second fetches one Parquet table of Maya sign metadata. The small Maya and any new Ugarit files live in `post-submission/catalogues-v1`. The fetcher checks existing files and leaves them in place. The Maya Parquet reader needs PyArrow.

## Reading the graph

| Source | What you can inspect | Boundaries |
| --- | --- | --- |
| Unicode | Assigned characters in selected ranges including Hiragana, Greek, Coptic and Egyptian hieroglyphs | A named code point alone says nothing about its frequency or date. The runtime Unicode version appears in the manifest. |
| SigLA | 332 sign IDs on 418 parent objects, with unambiguous site, period and object type where available | Only A and AB series with an exact integer match can link to the corresponding Unicode identifier. A reading is never borrowed from Linear B. |
| DĀMOS | 73 transcribed syllabograms on 1,970 parent records | A syllabogram is one source unit, regardless of its length in Latin letters. |
| Digitised CISI subset | 172 catalogue IDs on 174 Indus objects, with a limited set of recorded motifs | No language assignment, reading or translation. |
| Coptic Scriptorium | 31 letter types on 59 documents | Uses the training and development partitions with the P57 exclusions. |
| SAAo and Ancient Egyptian Sentences | 218 cuneiform sign types on 211 tablets and 361 Egyptian hieroglyph types on 717 text IDs | Observation counts refer to the filtered editions. Several text IDs may refer to one tomb. |
| Digital Rosetta Stone Project | 243 hieroglyphic Egyptian, 400 Demotic Egyptian and 635 Greek word forms with 5,252 editorial alignment pairs | Egyptian forms are transliterated words. There is no direct Demotic sign inventory in this edition. |
| Bonn TWKM | 1,098 sign numbers in the pinned table | Identifiers only. Individual signs do not acquire a language, meaning, image or inferred date. |

Counts above use the pinned source files. A `contains_sign` link stores the number of occurrences on that retained parent. A Unicode character may have several descriptions, each carrying its own provenance. Distinct representations can represent the same sign, so a node count is not an estimate of alphabet size. A missing font may display a box for an encoded character. Use the code point and name to identify it.

The [Digital Rosetta Stone Project edition and credits](../pg_rosetta_research/README.md) apply. The graph reads the strict ancient streams, omits English and bracketed material and counts reciprocal word links once. Alignment pairs can be many-to-many. A Greek base-letter link uses Unicode canonical decomposition. These are editorial references, separate from learned predictions.

The [Bonn TWKM catalogue](https://classicmayan.org/portal/signcatalog) is available via the [pinned tadad metadata snapshot](https://huggingface.co/datasets/tadad/twkm-maya-glyphs/tree/73fe9da1d975a5f1e588c7d42c952dfda53cefd0). The optional `graph --maya PATH` input can instead select a completed PictoGlyph `maya_twkm_adapter` directory or a local TWKM source directory containing `data/signs/train-00000-of-00001.parquet`. The adapter report must match its own checksums. A user-selected source directory is a local edition, checked for schema and unique sign IDs and identified by its own digest. The automatic download is checked against the pinned digest.

Keep the graph and cached files private for local noncommercial research. Preserve the source credits and rights notices in the linked documentation. No whole-database licence for TWKM is assumed. The registry combines development observations and editorial references for inspection. Do not feed it into a model as a training set or use the same editorial links as both input and evaluation answers.
