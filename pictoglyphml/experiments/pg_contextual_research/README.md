# PictoGlyph · contextual experiments P5–P10

This separate research package studies documented sign occurrences. It does not update the production knowledge graph, import the QA library, approve manuscripts, or open a reserved test partition for modelling. It needs Python 3.11+, NumPy, SciPy, scikit-learn, Bash and GNU coreutils. The existing pictoglyph environment includes these. All models run on the CPU.

## Start in WSL

From this checkout with the pictoglyph Conda environment active, run

```bash
export BASE=/srv/research/PictoGlyph/research/post-submission
export OUT="$BASE/contextual-$(date +%Y%m%d-%H%M%S)"
export LAB=pictoglyphml/experiments/pg_contextual_research
mountpoint -q /srv/research &&
python -B -m unittest discover -s "$LAB/tests" -v &&
bash "$LAB/launch.sh" "$OUT"
```

The launcher prints the PID, a unique log next to the result folder, and the report path. It tails until the worker exits. To detach from the log use Ctrl+C. Keep WSL running. To inspect the same run in another shell, restore OUT to the exact printed folder. Do not use a fresh timestamp to resume.

```bash
cat "$OUT/summary.csv"
wslpath -w "$OUT/index.html"
bash "$LAB/launch.sh" "$OUT" --resume
```

A resume requires identical code, Python and numerical library versions, source list, root and seed. It checks source pins and completed file checksums. An interrupted corpus starts over in a fresh temporary directory. Successful corpora are reused. An error in one input leaves the others runnable. The launcher returns a nonzero status if a source fails. Check summary.json for individual source errors and study coverage. FINISHED means the runner finished. Check each phase for BLOCKED_DATA, PARTIAL or NOT_APPLICABLE. A lock prevents duplicate workers in the same folder.

For the public-only comparison use a new output and add `--sources sicily`. To run without fetching anything new use `--sources lire hiragana`. Keep the source list the same when resuming. After first download `--offline` requires the verified archive. Use `--cache DIRECTORY` for a different archive cache and `--research-root DIRECTORY` to relocate the local inputs. The default seed is 17. No upload, access token, new database or GPU is needed.

## P5 · consolidation and provenance

The default root is /srv/research/PictoGlyph/research. Each group keeps a typed context, evidence reference, split, sign counts, known date range and place basis in catalogue.jsonl. Missing and conflicting values stay unknown. The training models for each corpus are independent. The Greek–Latin comparison uses separate profiles. Do not merge the records as independent populations or as identity matches.

| Input | Evidence and restrictions |
| --- | --- |
| [I.Sicily](https://github.com/ISicily/ISicily/tree/baab6679196e9281716de86af73a26c43d681041) | University of Oxford, Jonathan Prag and contributing editors, [archived project](https://doi.org/10.5281/zenodo.2556743). Public ZIP about 24 MiB. Check all 5,136 inscription XML files before parsing. Compute SHA-256 over sorted filenames with a NUL separator and each raw SHA-256 digest. Keep only XML editions carrying [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). No photographs used. Editors and record IDs in catalogue.jsonl. |
| [LiRE](https://doi.org/10.5281/zenodo.7577788) | Local releases/lire-pilot-v1-approved/{sequences.jsonl,approval.json,review.json}. Check the release and approval pins plus all attestations and review hash. Keep approved Latin editorial character order and original duplicate components. Province labels refer to catalogue context. |
| [Hiragana](https://doi.org/10.5281/zenodo.18765466) | M. R. Zeng, H. Chau and P. S. Atkins. Jibo-labelled classical hiragana. [NIJL and others, processed by CODH](https://doi.org/10.20676/00000340). CC BY-SA 4.0. Check releases/hiragana-v1-approved/manifest.csv and annotations/hiragana-context/context-approved.csv against exact SHA-256 pins. Only approved development variant counts and reviewed edition context, no images or assumed sign order. |
| CATMuS and large image library | Excluded. CATMuS still needs item-specific decisions. Image QA conveys no rights or training approval. |

The cached I.Sicily archive lives under post-submission/contextual-cache. A corrupt cache fails closed. Keep the old archive and specify a new cache path to download again. Study outputs remain local. Do not redistribute private release data.

The I.Sicily extraction keeps primary Greek editions and separately studies editions labelled scx-Grek or xly-Grek with matching Latin transliterations. The local Greek case-folding normalises final sigma and removes combining marks. Boundaries include punctuation, whitespace, tagged words, gaps, line changes, uncertain or supplied text, place names and numbers. The extractor skips editorial expansions and regularised alternatives in letter sequences. It cannot identify all implicit clues in the remaining text. Catalogue locality uses a referenced modern place name under origPlace. Dates require an ordered Julian interval. Low-certainty markers and conflicting component labels are excluded where checked. Date evidence can include lettering or internal content, so recovering a recorded date is not an independent dating method.

Group retained records transitively using shared catalogue IDs, inventory numbers scoped to a repository, identical normalised letters or a shared single-deletion signature for 10–512 letters. This is a conservative, incomplete near-duplicate screen. Exclude mixed-language components. Assign groups by a fixed hash of the component ID modulo five, with one bucket for validation. Keep publisher releases on their original splits. A group need not correspond to a single physical object. The comparison is exploratory and uses no publisher benchmark scores.

## Models and controls

* **P6** fits a low-rank factorisation of the train-only sign–group graph using truncated SVD of normalised log counts. The rank is half the smaller dimension, capped at 32. Sign types need support from two groups, with an 8,192-type cap. Hide every instance of each sampled type, up to 64 per held-out group. Rank alternatives using the remaining signs. Unseen types score zero. Skip groups with no alternative. Compare group-mean reciprocal rank with training prevalence and shuffled training incidence. Typed graph edges, learned factors and validation predictions are saved separately.
* **P7** fits separate ridge decoders on those frozen sign features to predict a withheld interval midpoint or catalogue locality. No ID, place, date, source, material or sequence ordering enters the features. Score years outside the interval (zero inside), midpoint error and place accuracy. Compare training priors and 32 training label permutations. Bootstrap gains resample validation groups. Place classes need two training examples. Unseen validation classes count as misses.
* **P8** predicts the next character from its left neighbour and a masked character from both immediate neighbours. A smoothed conditional model backs off to the training unigram with weight five. Compare a unigram and shuffled training segments. Report exact unseen-segment subsets separately. For the additional known-context task combine neighbour probabilities with place, material and 200-year period distributions, each smoothed towards the neighbour model with weight ten. Use a period only when both endpoints are in the same bin. Compare single fields, absent metadata and a seeded whole-profile shuffle. Group bootstrap bounds describe a mean of group gains, distinct from pooled accuracy. These results use known metadata only in the contextual task.
* **P9** learns Greek-script to Latin-script character correspondences on a small equal-segment-length transliteration subset. The positive control assumes positional alignment. A separate Greek and Latin comparison proposes structural neighbours using left/right entropy and repeat rates, then tests rank stability in independent groups. It is sensitive to tokenisation and editorial conventions. Time contrasts use the training median interval midpoint. Exclude intervals touching the cut. Rank up to ten changes in average group-level sign share on training groups, then check direction in validation and 100 shuffled assignments. Frequency changes do not establish language contact, borrowing or descent.
* **P10** reports the top three readings for a deterministic sample of at most 100 masked queries, with training witnesses, competing evidence, probabilities and a decision. Scores cover all eligible masked positions. Suggest only an unambiguous leader with model probability at least 0.5 and direct evidence from two training groups. The report includes coverage and 10-bin calibration error. This rule uses the neighbours-only model. A separate Greek task ranks simple editorial abbreviation expansions from training attestations, using one vote per group and expansion plus matches on material, locality and overlapping dates. Vote shares are descriptive. Compare with no context and 32 training-profile shuffles. These experiments evaluate transcribed signs and editorial choices, not semantic ground truth, translation or decipherment.

## Outputs

Open index.html locally. Expand evidence examples to inspect alternative readings. summary.csv reports compact comparisons, with accuracy stored as fractions. summary.json includes inference coverage, baselines, uncertainty, errors and source identities. run.json records software versions and code hashes. Each corpus has results.json with checksums and the applicable catalogue, graph factors, predictions, temporal contrasts and evidence files. Inspect exposures and samples before interpreting changes. This package deliberately makes no chronological claims for undated data and no sequence predictions for unordered images.
