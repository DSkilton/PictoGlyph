# Data and provenance for P51–P58

Use this study for local noncommercial research. No corpus, manuscript image or study result is bundled with the branch. The seven pinned files for six additional panels total 95,369,468 bytes. The launcher downloads them once to `post-submission/discovery-cache-v1`. See [sources.py](sources.py) for exact URLs, byte sizes and SHA-256 digests. The study records hashes, group counts, training draws and validation identities in `plan.json`. All queue workers then operate offline. Corrupt or incomplete cached files fail validation.

## Existing inputs

- P51–P56 use the existing I.Sicily cache and [pinned extraction rules](../pg_contextual_research/isicily.py). Adapted Greek transcriptions from Jonathan Prag and contributing editors, University of Oxford, [I.Sicily](https://doi.org/10.5281/zenodo.2556743), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). A missing snapshot downloads once. The same font checks apply as in P43–P50.
- Local P51, P52 and P55 also use the approved LiRE Latin pilot and its review files from `releases/lire-pilot-v1-approved`. Aliases stay in the approved components.
- Local P54 checks the existing Hiragana manifest, reviewed context and release layout, then reuses the four matching P46 archives. It checks the P43–P50 plan and P46 result digests, cohort order, image identities, labels and membership indices. The original image files stay in place. Jibo-labelled classical Hiragana from Zeng, Chau and Atkins, with NIJL and CODH, [source](https://doi.org/10.20676/00000340), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

## Additional ordered sources

Counts below are groups after extraction and duplicate filtering. The three selected arms use the same number of parents and can select different records. Validation remains fixed. Separate models run for each source.

| Phase | Panel | Each selected | Full training | Validation | Group |
| --- | --- | ---: | ---: | ---: | --- |
| P57 | [Egyptian hieroglyphs](egypt.md) | 144 | 574 | 143 | Parent text in AES |
| P57 | Coptic | 13 | 51 | 8 | UD document |
| P57 | Linear B | 394 | 1,576 | 394 | DĀMOS record by Trismegistos ID |
| P57 | [Cuneiform](cuneiform.md) | 42 | 169 | 42 | SAAo tablet |
| P58 | Linear A | 84 | 334 | 84 | SigLA shelfmark stem |
| P58 | Indus | 35 | 139 | 35 | CISI object in the digitised subset |

The loaders keep the first whole record for an exact duplicate flattened sign stream, including reversed copies in the Indus subset. They reject identical copies across supplied splits. A short coincidentally identical text can therefore be omitted. Repeated phrases, related texts and similar objects can still remain. For sources without a supplied partition, sort the retained groups by the length-prefixed SHA-256 fingerprint of `discovery-v1` and the namespaced parent ID. Set aside the first rounded fifth as development validation. Coptic uses the publisher's training and development partitions instead. For each panel, the [shared sampling procedure](../pg_integrated_research/design.py) draws only from training groups. The actual number of scored signs depends on surviving contiguous runs, window length and the method.

### Coptic

[Universal Dependencies Coptic Scriptorium](https://github.com/UniversalDependencies/UD_Coptic-Scriptorium/tree/bbb6546254a1d34b90952ea4a7173d15b6b2bb5b) and [Coptic Scriptorium](https://copticscriptorium.org/), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Use the train and dev files only. Omit documents prefixed `sahidica.`. Extract Coptic letters from sentence text, lowercase and omit combining marks. Split at nonletters. Ignore translations, grammar, lemmas and POS. Related passages or works can span documents.

### Linear B

[DĀMOS](https://damos.hf.uio.no/), F. Aurora, University of Oslo. See Aurora (2015), *DAMOS (Database of Mycenaean at Oslo). Annotating a fragmentarily attested language*, Procedia 198, pp. 21–31. [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Use the [pyaegean v2 extract](https://github.com/ryanpavlicek/pyaegean/releases/tag/damos-corpus-v2). Keep intact hyphenated words matching the conservative syllabogram allowlist. Each syllable token is one editorial unit. Ignore numbers, uncertain spellings, damaged fragments, unrecognised forms and ideograms. No letters within a syllabogram are used as features. The sample is biased towards intact words.

### Linear A

[SigLA](https://sigla.phis.me/), E. Salgarella and S. Castellan (2020), [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), via the [pyaegean v4 extract](https://github.com/ryanpavlicek/pyaegean/releases/tag/sigla-corpus-v4). Use series A and AB plus catalogue number, in attestation order. Blanks, missing numbers and unsupported series end a run. Group sides and suffixes by the prefix and first catalogue number, preserving separate sequences. Catalogue ordering, joins and existing editorial distinctions can affect results. No reading, image, word gloss, site or period enters prediction.

### Indus

[Michael Carlson's work-in-progress CISI digitisation](https://github.com/mayig/indus-valley-script-corpus/tree/ad2f1e218a34b8c33c57de0d6cb8d99272765bbb), copyright 2024 Michael Carlson, [MIT notice](https://github.com/mayig/indus-valley-script-corpus/blob/ad2f1e218a34b8c33c57de0d6cb8d99272765bbb/LICENSE). Based on the *Corpus of Indus Seals and Inscriptions* by A. Parpola et al. Preserve the notice with any copies. Only the small digitised subset is included. The 179 object files yield 176 with retained signs and 174 after duplicate checks. Use P numbers in supplied order and separate objects, sides and lines. Break at damage, uncertainty and unknown codes. The ordering convention is an input assumption. No direction or reading is inferred.

For each edition, retain its source credits and applicable licence terms with any permitted reuse of adapted material. See the dedicated [Egyptian](egypt.md) and [cuneiform](cuneiform.md) notes for their filters and credits. Automated parsing does not authorise redistribution or production use.

## Optional local panels

Demotic and Phoenician remain `BLOCKED_DATA` by default. Existing aligned word translations do not establish individual sign order. No configuration is required to run the other sources.

If a separately reviewed edition becomes available, the local GPU workflow recognises `post-submission/discovery-inputs-v1/demotic.json` or `phoenician.json` and the corresponding `.sha256` file containing only its verified hex digest. The public CPU check ignores these files. Use an actual approval record with these fields.

| Field | Required content |
| --- | --- |
| `script`, `unit` | Matching filename stem and `sign` |
| `source`, `licence`, `reviewer` | Edition reference, applicable rights and reviewer |
| `approved_local_research`, `reserved_excluded`, `overlap_reviewed` | Boolean attestations from the review |
| `objects` | One record per parent, including all aliases and sides together |
| Each object | Unique string `group`, `split` of `train` or `validation`, `ordered` true, `sequences` as nonempty arrays of sign IDs with breaks at gaps |

A checksum binds a review to a file. It cannot verify the scholarly review itself. New or changed inputs require a fresh output. No test records, unreviewed library candidates or CATMuS lines enter these studies.
