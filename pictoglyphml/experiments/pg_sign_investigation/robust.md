# P59 and P60 · Order and position on new objects

Use each [source's own transcription and parent boundaries](../pg_discovery_research/sources.md). Fit every corpus and training sample separately. A parent may be a tablet, an inscription group, a text or an entire document. A run may be an editorial word, a line or a fragment between gaps. These choices influence both tests. Compare methods **within the same source and panel**.

## P59 · Can the neighbours recover a hidden sign?

Repeat the [P51 window test](../pg_discovery_research/order.md). Starting at the beginning of each run, take disjoint groups of four signs and drop incomplete tails. In `A B C D`, ask for B given A and C, then C given B and D. Score both positions on the same development parents for every method and training size. Never join fragments.

| Method | What the model sees in training |
| --- | --- |
| `context` | Adjacent transitions inside each complete window |
| `shuffled` | The same signs in each window, independently reordered |
| `slot_shuffle` | Signs redistributed across windows independently for each of the four slots |
| `position_length` | Interior slot, quarter of the original run and original length capped at 16 |
| `frequency` | Overall sign counts in the retained windows |

For each candidate, combine the two directional conditional probabilities and divide by the training frequency. Each conditional receives one extra observation distributed by training frequency. An unknown neighbour supplies that frequency. The position control counts answers at matching positions, falling back to overall frequency for an empty cell. The shuffle controls average credit over 19 independent training draws each. The within-window seed 5101 matches P51. The slot seed is 5902.

An answer outside the fitted inventory scores zero. Tied answers split credit at the top-one or top-three boundary. `top1` weights queries equally. `equal_group_top1` gives each contributing validation parent one vote.

### How much depends on repeated patterns?

Each file records the training coverage, the excluded parent IDs and the unchanged evaluation fingerprint.

| File ending | Training exclusion |
| --- | --- |
| `-robust.json` | None beyond the existing source rules |
| `-exact.json` | Remove a whole training parent if any window equals a validation window |
| `-guarded.json` | Also remove parents if a window differs at only one aligned slot |

The latter two use validation transcriptions **only to screen the split before fitting**. Compute exclusions from the full development partition, freeze them for all training sizes and never select a rule using prediction scores. These are conservative sensitivity checks. They can remove common chance matches and much of the evidence. They only detect aligned four-sign windows, so a shifted or longer formula can escape the filter.

Check `train.groups_with_windows` and `train.complete_windows` before interpreting any drop. In the public run the strict Greek filter left only 19 of 1,810 parents with windows. Every Coptic training document shared at least one exact window with validation. Where a filter leaves no usable training panel, the result is `BLOCKED_DATA`.

When a filter removes parents and the model can still fit, `size_control` draws 19 comparison samples from the original arm without overlap screening. Within each stratum of parents contributing the same number of windows, sample as many parents as survived the filter, without replacement. This matches both the number of contributing parents and the window count. Each draw refits its own vocabulary and ordered model. Check `mean_top1`, individual draws and `invalid_draws`. Vocabulary and text composition can still differ.

### Which queries drive the result?

The `subsets` entries compare each validation case with the **full training panel after that panel's exclusions**. The resulting masks stay fixed even for smaller training samples. Only the scoring step uses these labels.

| Metric | Queries counted |
| --- | --- |
| `unseen_formula_top1` | The complete ordered four-sign window is absent |
| `unseen_triple_top1` | The ordered left, target and right triple is absent from both interior positions |
| `non_dominant_top1` | The target is outside the most frequent sign or tied set of most frequent signs |
| `rare_top1` | The target occurs one to five times in the reference training windows |

An empty subset is unavailable. An unseen target remains a miss in any applicable subset. See `modal_train_share` and `unseen_targets` for the fitted sample's concentration and coverage.

### Could a mechanical system also succeed?

`synthetic-checksum-robust.json` uses independent artificial records. Two uniform random digits from 0 through 10 each receive a deterministic check symbol. The four slots contain the first digit, its check, the second digit and its check, each with a separate symbol inventory. The checks add 3 or 5 modulo 11. Seed 5904 generates one record per Greek parent, using only the cohort sizes and membership. No real signs enter this control. A strong order gain is possible in a system with no language.

## P60 · Do signs favour a position?

In runs of at least two signs, record each training sign's initial, interior and final counts. A singleton has no positional choice, so omit it. For a run of length L, a uniformly placed occurrence has probabilities `1/L`, `(L−2)/L` and `1/L`. Sum these expectations for each sign and position across its training occurrences.

- `role_profile` multiplies the run-length probabilities by the sign's training ratio `(observed + 1) / (expected + 1)`. Unseen signs use a ratio of one.
- `length_only` uses the run-length probabilities alone.
- `shuffled` refits the profile on 19 independent reorderings within training runs, using seed 6001.

The prediction sees the sign ID and run length. Only the scorer sees the actual validation position. `balanced_accuracy` averages top-one recall equally across represented positions. Check ordinary accuracy as well. Long runs naturally favour interior guesses. In `-roles.json`, inspect `profiles` for sign counts, expected counts, relative preferences and support across distinct training parents. Inspect `scores` for recall at each position on new parents.

A recurring initial or final sign might reflect conventional formatting, a recurring name, catalogue order or the editor's segmentation. These tests cannot establish grammatical classes, reading direction, sound or meaning.

## Reading uncertainty

For P59 open `subsets.all.paired_top1` or the corresponding subset. For P60 open `paired_balanced_accuracy`. Each gain subtracts the named control from the ordered or role model. The 95% percentile interval resamples whole validation parents with replacement 999 times, using the same parent draws for both methods and seed 5903. Multiply by 100 for percentage points.

Intervals condition on the fitted models and the realised shuffle draws. They do not capture training uncertainty or adjust for multiple comparisons. With one parent the interval is unavailable. For balanced accuracy, omit resamples missing a represented class and report the usable draw count. A small parent count limits what even a narrow interval can establish.
