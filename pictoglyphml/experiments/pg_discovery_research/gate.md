# P56 · When should a clue carry more weight?

The first study revisits P50 on artificially damaged printed Greek. The second revisits the **visible** marked spans in P48. Both use the pinned I.Sicily snapshot and their original development groups. The two models learn independently. No local GPU result from an earlier study is a training input.

## How the weights are learnt

Within each training sample, sort group IDs by a seeded fingerprint and distribute whole groups round-robin into three folds. For every fold, fit the evidence models on the other folds. Collect votes on the omitted groups. A sign or category absent from that fold's training vocabulary cannot calibrate its weights. The fit files record the eligible counts. At least two usable folds and two distinct calibration targets are required.

Two versions use these same out-of-fold votes.

- **Static** learns one multiplier per clue.
- **Adaptive** predicts a different set of multipliers for each query. It sees each clue's best-versus-second gap, its score range, and which pairs of clues have the same unique first choice. No letter identity, target, group ID or raw catalogue field enters this decision.

For both versions, a multiplier is twice the sigmoid of a linear score, giving 1 at initialisation and a range from 0 to 2. The static score uses only an intercept. For the adaptive version use log(1 + gap), then log(1 + range) in clue order, followed by unique pairs in combination order. Standardise all features using eligible training rows, with a standard deviation floor of 0.1 and a clipping range of ±4. Fit using 80 full-batch Adam steps at learning rate 0.05. Minimise mean cross-entropy plus 0.002 times the sum of squared coefficients. Category calibration gives each represented target class equal total weight.

Refit the evidence models on the entire training sample. Freeze the calibration before scoring the unchanged validation panel. The selected arms use only their own training groups and repeat the full fitting process. Missing target classes score zero on validation, and ties receive fractional credit. A blocked comparison indicates insufficient eligible calibration support.

## P50 reading comparison

Use [P50's simulation and voting rules](../pg_symbol_research/appearance.md). The five clues are pixels, adjacent letters, period, locality and material. Add their weighted contributions to the log training frequency, which always has weight 1. Unknown historical fields contribute zero. Calibration sees the training typeface. The final validation typeface is different. The Greek images are simulated and cannot establish success on historical photographs.

Primary endpoint is top-one recovery with the adaptive weights versus P50's unchanged combined score. Also compare adaptive against **static** to distinguish the benefit of adjusting individual queries from recalibrating all clues once. The image-plus-neighbours control omits all historical fields. Check top-three and equal-group top-one alongside the pooled mean.

- `gate-examples.html` shows the first three examples per outcome in saved order. The candidates follow the adaptive ranking. Contributions include the multipliers and sum to the total before rounding.
- `sicily-greek-gate.npz` stores the original IDs, truth indices, classes, group indices, top candidates and first-choice credits. Its `contributions` array gives prior, five weighted clues and total for each adaptive top-three choice. The weights and votes express the fitted decision rule. They do not establish a cause or a calibrated probability.
- `sicily-greek-gate.json` records cohort membership, validation fingerprint and support. `gate-fit.json` records the fold membership, coefficients and feature scaling.

## P48 category comparison

Use [P48's editorial labels and features](../pg_symbol_research/language.md). The word is visible. Learn weights over two independent classifiers for spelling and surrounding text, adding their weighted logits. An empty or unsupported feature vector contributes zero. If both are unavailable the gate abstains for zero credit. Compare balanced accuracy with the spelling-only classifier. Also check the original P48 classifier trained on concatenated features, the context-only classifier and each method's top-one accuracy. Scores can be sensitive to rare categories and the chosen training sample.

`category-gate.jsonl` records query IDs, category decisions, tied winners and the two adaptive weights for each case. `category-gate-fit.json` records the calibration parameters. Neither study treats nearby positions in one inscription as independent replications.

I.Sicily Greek editions adapted from Jonathan Prag and contributing editors, University of Oxford, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Retain the [source attribution](https://doi.org/10.5281/zenodo.2556743) and edition IDs with any permitted reuse.
