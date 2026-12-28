# P95 · Blind quantity rules

Which anonymous markers regularly occur with a simple numerical relationship? This development check uses the same pinned SigLA physical parents and normalised GORILA tablet entries as the earlier account studies. It needs no additional download. Use the full study option `--scope all` to include P95.

## What enters the search

Use a run of at least two consecutive, readable entries on a single face with the same qualifier sequence. Each entry needs a marker and a positive amount. Gaps, unreadable entries, changed qualifiers and face boundaries end a run. Two absent qualifiers can match. These unmarked entries have **unknown units**. Even identical qualifiers cannot prove that quantities refer to the same goods.

For each position after the first, test these fixed predictions using exact rational arithmetic.

| Rule | Prediction for the current amount |
| --- | --- |
| `repeat` | Previous amount |
| `double` | Twice the previous amount |
| `difference` | Absolute difference of the two preceding amounts |
| `subtotal` | Sum of all earlier amounts in this run |

The last two require at least two preceding amounts. Each marker is an opaque integer during fitting. A separate control omits the marker and instead uses the current position and run length. The audit reveals catalogue labels after scoring. Reading the labels makes results interpretable, but the parser still depends on editorial segmentation and numeral interpretations.

## Selection and checks

Count a physical parent once per rule if **any** eligible occurrence matches exactly. Use 999 shuffles of amounts inside each run. Every shuffle retains the markers, positions, length and amount inventory. It supplies the same shuffled list to all rules. Centre each candidate's support using all 1,000 arrangements, including the observed one. Compare it with the largest centred support in each shuffle across every eligible marker–rule and position–rule combination. The adjusted `p_max` includes a one-draw correction, with minimum 0.001.

For each marker and each position control separately, nominate the unique largest positive excess among rules matching on at least two training parents. Ties abstain. Nomination is exploratory and does not depend on a significance threshold. Freeze the decisions before examining the common validation panel. Repeat the joint maximum comparison across all frozen nominations on the held parents. A nomination without opportunities contributes no evidence.

## Reading the output

Each `P95-<arm>/p95.json` contains the full `training_search`, the locked `validation_search`, and row-level `training` and `validation` records. For each applicable prediction, `difference` is the recorded amount minus the prediction. The row lists every preceding amount even when a rule uses only the last one or two. Inspect failed and successful cases together.

The headline score is the fraction of **all eligible validation parents** with an exact event from a nominated marker rule. Abstentions remain in the denominator. A score of zero with `covered = 0` means the rule set made no applicable prediction. Compare the fraction with the mean over validation shuffles using those same nominations. The `nominated` and `position_only` summaries each include coverage, hit counts, a one-sided permutation probability for the fixed rule set and a paired 95% parent bootstrap interval for the gain over shuffling when there are opportunities. The two methods may have different coverage. A parent with multiple opportunities can have both hits and failures.

The test can find an association within edited lists. It cannot identify the original unit, infer a translation, or independently confirm hypotheses already investigated on these objects.
