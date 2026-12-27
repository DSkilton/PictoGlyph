# P57 · Egyptian hieroglyphs in tomb texts

The source is Simon D. Schweitzer's [Ancient Egyptian Sentences](https://github.com/simondschweitzer/aes/tree/35276d2527cca1a055e31ed5f6683e777717170f), [BBAW tomb inscriptions](https://github.com/simondschweitzer/aes/blob/35276d2527cca1a055e31ed5f6683e777717170f/files/aes/_aes_bbawgrabinschriften.json), transformed from AED-TEI and the [January 2018 database extract](https://nbn-resolving.org/urn:nbn:de:kobv:b4-opus4-29190). Editors in this subcorpus include Stefan Grunert and Adelheid Burkhardt. The retained sentences credit Stefan Grunert. See the [full contributor credits and data dictionary](https://github.com/simondschweitzer/aes/blob/35276d2527cca1a055e31ed5f6683e777717170f/README.md). The source and derived sign sequences use [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Retain these credits, licence and modification details with any permitted reuse.

## Conversion and checks

Use the publisher's sentence and token order. Require a parent text ID, consecutive word positions, a single nonempty line label and complete Unicode hieroglyphic coding throughout each sentence. Exclude sentences with editorial damage, uncertainty or intervention markers matched by `UNCERTAIN` in [egypt.py](egypt.py). Check that the number of signs in each coded word matches the number of Gardiner codes. A sentence with a missing encoding contributes no transitions.

Decode numeric entities in `hiero_unicode` to individual signs, preserving repetitions. Each sentence forms a separate run, including transitions between words. The reading order reflects an editorial encoding of a two-dimensional inscription. Transliteration, language annotations, names, dates and translations supply no prediction features.

Keep one copy of each sequence within a parent. Discard all copies when the same full sentence occurs in several parents. The pinned file contains 18,255 sentence records. Filtering and deduplication leave 1,352 runs, 12,059 signs and 361 distinct sign values in 717 parent texts. The development split holds out 143 texts and uses the remaining 574 for full training. The selected arms sample training texts only.

These are text IDs. Multiple texts can come from a single tomb, and formulaic overlap can survive the exact check. Results measure recovery of missing encoded signs across texts. They cannot establish transfer across archaeological objects, recovery of a damaged photograph or translation.
