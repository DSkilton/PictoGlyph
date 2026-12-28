# P97 · Can PictoGlyph retain earlier evidence?

P97 is a controlled development experiment with a new, small model trained on anonymous SigLA sign IDs. It tests whether two ways of carrying information forward help on a masked sign task. Prior reports, attributed readings, validation answers and the wider research graph stay outside the training index.

## How to read the comparison

The first training batch contains Haghia Triada tablets. The second contains tablets from other recorded sites. This order simulates adding a new source. It says nothing about historical order. Both validation panels stay separate from training and are scored after the models and index are fixed.

| Method in the report | Model | Retrieval at prediction time |
|---|---|---|
| `frozen_parent` | First batch alone | Off |
| `fresh` | Second batch alone | Off |
| `retrieval` | Same as fresh | First batch |
| `checkpoint` | First model adapted to the second batch | Off |
| `both` | Same as checkpoint | First batch |
| `pooled` | Both batches mixed from the start | Off |

Read `equal_parent_top1` first. Each tablet has one vote even when it has many signs. The secondary `top1` weights positions equally. In `linear-a-memory-old`, compare the checkpoint against the frozen parent to measure forgetting, then compare both against the checkpoint to see what retrieval restores. In `linear-a-memory-new`, check whether either form of memory helps over fresh training. Check pooled performance on both panels before deciding whether to retain a new model.

- Selected arms change the available training parents. They share the full arm's evaluation panels and do not constitute independent replications.
- The two domains have different amounts of data and sign coverage. Compare methods within each panel. An apparent transfer gain could include the benefit of knowing a larger vocabulary.
- The paired intervals in `p97.json` are exploratory 95% percentile intervals over 1,999 resamples of validation parents, with seed 9704. They describe variability across the available parents only. Shared formulae, related hands, training variation and multiple comparisons can limit interpretation.

## Reproducible fit

1. Apply the existing development split. Reject reserved, unordered, repeated or aliased parents. Group exact and near copies transitively over whole token strings in both orientations. Use exact matches below five signs and allow the larger of one edit or a tenth of the longer length rounded down otherwise. Exclude training families touching validation and retain one eligible training parent per remaining family by catalogue ID. Record exclusions, including unknown sites and short runs. This decontamination step uses complete strings before masking. It cannot exclude every shared fragment or undocumented alias.
2. Hide one interior sign at a time inside a single intact run. Encode the adjacent signs in separate one-hot slots with a bias. Unknown neighbours contribute zero. The linear softmax model uses a vocabulary drawn from its own training examples. Unseen targets count as misses and top ties receive fractional credit.
3. Train with 48 Adam updates at 0.05 and 128 examples per update, sampling a parent uniformly then a position uniformly, with replacement. Use seed 9701 for the first domain and 9702 for the second. Save, hash, verify and reload both the first model and its training cases before transfer. Copy matching input and output weights, initialise new entries at zero and start a fresh optimiser.
4. Use identical second-domain updates for fresh and adapted fits. The adapted run also has the earlier fit. The pooled baseline starts from zero and shuffles the same total 96 batches of examples using seed 9703. This matches sampled examples and update counts across the two-domain training strategies. Runtime and retrieval costs can differ.
5. Retrieve only exact left and right sign matches from the frozen first-domain training index. Each matching parent has equal weight, divided over its matching occurrences. Blend 25% retrieval with 75% model probability. Without a match the model votes alone.

## What to keep

Keep each private arm directory with the study plan, input checksums and verified output manifest. Every arm builds its own compatible parent model. No existing PictoGlyph model is overwritten.

| File in the arm | What it preserves |
|---|---|
| `p97.json` | Training parents, omissions, lineage, artifact hashes, settings, coverage and paired comparisons |
| `p97-parent.npz`, `p97-fresh.npz`, `p97-checkpoint.npz`, `p97-pooled.npz` | Fitted weights, ordered vocabulary, source lineage and the model schema |
| `p97-memory.json` | First-domain training cases in parent, zero-based run, zero-based position, left, right, target order |
| `p97-predictions.jsonl` | Validation query, predicted ties, target for scoring and IDs of retrieved training parents |

For a future study, first check the source permissions, split, parent and near-copy exclusions, schema, vocabulary and hashes again. Store the evaluation audit separately from training retrieval. A measured association is a hypothesis for later testing. Reusing a prediction as an independent label would make that test circular.
