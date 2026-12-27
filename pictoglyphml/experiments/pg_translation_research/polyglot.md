# P37 and P38 · Word alignment in known passage pairs

These experiments measure whether PictoGlyph can find the corresponding word in a supplied translation of a passage. Each direction gets its own score. The two directions reuse the same annotations. Keep these results separate from the provisional Demotic–Greek probes on Canopus.

## P37 · Direct alignments

| Gold standard | Strict word links |
| --- | ---: |
| Ancient Greek ↔ Latin | 1,071 |
| Ancient Greek ↔ English | 2,338 |
| Ancient Greek ↔ Brazilian Portuguese | 1,557 |
| Total | 4,966 |

A link must be marked sure (`S`) with exactly one neighbour at **each** end, counting even possible links (`P`) and punctuation when checking ambiguity. Both tokens must contain letters after normalisation. Repeated identical passage pairs contribute only links shared by every copy. This restricts evaluation to relatively unambiguous word occurrences. Multiword correspondences and complete passage translation are beyond this benchmark.

The `direct` model reuses the P32 encoder. It case-folds each token, applies NFKD and retains letters. Character 1–3 gram TF–IDF and vocabulary are fitted on distinct linked training forms per language. Two 48-dimensional linear projections learn from link frequencies using a symmetric contrastive loss over training forms, 40 AdamW updates and seed 931. Each candidate receives eight times the cosine similarity. The forward and reverse directions use the same matrix.

The `position` baseline penalises the absolute difference between relative token centres by a factor of five. Positions include all whitespace tokens, including punctuation. The `chance` control ties all letter-bearing candidates. The `direct_position` score adds position to the learned similarity. The `shuffled_position` control uses the same architecture and position term after permuting the training partners.

## P38 · Can Greek help relate English and Portuguese?

Use Greek passages occurring exactly once in each of the English and Portuguese datasets. When the same Greek position has a strict link to each translation, it defines one English–Portuguese pair. This produces 787 derived correspondences. Their evidence comes from P37. Treat the result as a consistency check because the English–Portuguese pair lacks an independent annotation.

For every held passage, the model sees the three texts and ranks every eligible candidate before using the links to score. The three models train on the same training triples. The direct model learns English–Portuguese. Two others learn English–Greek and Greek–Portuguese. For each English and Portuguese candidate pair, `pivot` takes the best mean similarity through **any** supported Greek position. The reference Greek index remains hidden. The `rotated_pivot_position` control rotates supported Greek positions in the second leg by half the supported count, rounded down. Repetition or a single supported word can leave some paths unchanged.

Compare `pivot_position` with the rotated control and `direct_position`. The `fusion_position` method averages direct and pivot similarity where both are supported and adds the same position term once. A useful pivot should improve on an already strong direct model.

## Comparison and audit

Passages sharing either normalised text are kept together transitively across languages. The three development folds split the sorted group identifiers. Each group is held once. Full uses all remaining groups. Each selected arm samples half the remaining groups with its own seed. The same split is used across P37 and P38. Similar passages, excerpts and other passages by the same author can still occur across folds.

Top-1 and top-3 share credit at ties. Unsupported tokens cannot win learned rankings. Abstentions stay in the denominator as misses. Equal-group top-1 gives each scored group the same weight. The training count is the mean number of training links per fold. The number of evaluated links is identical across arms for each direction.

- `folds.json` records the global group assignments and source rows used by each model.
- `predictions.jsonl` records zero-based source rows, whitespace token indices, group, fold, winners and credits. Canonical index order is Greek then translation for P37, English then Portuguese then Greek for P38. The two P38 row numbers refer to the English and Portuguese files respectively. Reverse queries retain the canonical index order. Winners use the target passage of the named direction. The chance control omits its all-way winners to save space.

## Sources

Palladino, Shamsian, Yousef, Wright, d’Orange Ferreira and dos Reis (2023), [Translation Alignment for Ancient Greek](https://doi.org/10.5334/johd.131). The [pinned Ugarit archive](https://github.com/UgaritAlignment/Alignment-Gold-Standards/tree/71ecd92479ae7025a6d3a3b340edf14ffe148281) carries [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The experiments filter, normalise and join the original annotations as described above. The three source records are [Greek–Latin](https://doi.org/10.5281/zenodo.7981085), [Greek–English](https://doi.org/10.5281/zenodo.7362097) and [Greek–Portuguese](https://doi.org/10.5281/zenodo.7981097).
