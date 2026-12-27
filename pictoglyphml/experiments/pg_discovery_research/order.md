# P51–P52 · Order and sign groups

The experiments fit I.Sicily Greek and the approved LiRE Latin pilot separately. Each selected sample and the full development arm learn from their own training groups. A symbol receives an integer ID in order of first occurrence. The methods see repetitions, order and run breaks. They do not read the character shape, sound, translation or catalogue metadata. P57 and P58 reuse both methods without the known-alphabet scoring step.

## P51 · Does order help inside equally long windows?

Take non-overlapping blocks of four signs from the start of each existing run. Leave out incomplete tails. Never concatenate runs. Hide each of the two interior signs separately. Keep the validation queries unchanged for every method and arm.

| Training method | Evidence retained |
| --- | --- |
| `context` | Adjacent transitions within complete windows |
| `shuffled` | Same four signs per window, randomly reordered independently |
| `global_shuffle` | Same overall counts and window boundaries, signs redistributed across windows |
| `frequency` | Relative frequencies in the retained windows |
| `same_signs_native_links` | Restore transitions between retained windows in the same run |
| `native` | All signs and transitions in the original runs, including short runs and tails |

The primary comparison is top-one recovery for `context` versus `shuffled`. A positive difference supports predictive information in local order beyond the contents of each window. Pre-existing editorial segmentation still affects which windows survive. Compare methods within a corpus. The retained panel can be much smaller than P49.

Use the [P49](../pg_symbol_research/blind.py) directional adjacent counts with one pseudo-observation distributed according to training frequency. Multiply the two conditional votes for each candidate and divide by its prior frequency. An unknown neighbour votes the prior. Unseen answers count as misses. Ties receive fractional credit, including ties at the top-three boundary. The equal-group metric averages top-one credit within each validation group before taking the mean.

P51, P57 and P58 average window recovery over 19 training shuffles per control. In P51 only, also score the P49 two-way split of training profiles against the reference classes of the known letters present in validation. This comparison requires complete training coverage of those letters and at least two per class. Report adjusted Rand agreement and how often each of 99 shuffles per control also recovers the split exactly. A split that survives local reordering could reflect which signs occur together. It gives little evidence that their original order was necessary.

Inspect `<source>-windows.json` for length distributions, omitted signs, query counts, group scores and individual control draws.

## P52 · How many groups does the evidence support?

Return to the original runs. Use all runs in each training group containing at least one interior query. Each profile concatenates the square roots of the left and right conditional distributions. Build a hierarchy by average linkage on Euclidean profile distances. Two rules choose where to cut this tree.

1. **Predictive grouping** (`discovered`). Split whole training groups deterministically into three folds. For each fold relearn the vocabulary and tree on the other two. Try one through 32 groups, bounded by the smallest fitted vocabulary. Pool transitions between groups of signs. Redistribute a group's probability to its members in proportion to their training frequencies. Score the log probability improvement over sign frequency on the omitted fold. Unknown answers give zero improvement. Average within each omitted training group, then weight those groups equally. Pick the smallest count within one standard error of the best mean and refit on the full arm. This is a selection heuristic. The overlapping fits preclude interpreting the standard errors as independent replications.
2. **Profile separation** (`silhouette`). On training alone, search from two to the smaller of 32 and the vocabulary size minus one. Average the silhouette scores of individual signs weighted by training frequency. Singleton signs score zero. Allow one group with score zero. Require the winning score to exceed the maximum across 19 globally shuffled training sets, each with the same search. Otherwise return one group. This conservative screen can miss structure, especially with rare signs.

The search ceiling of 32 is exploratory. An earlier development check reached a smaller cap of 12. Examine both curves and the `at_search_limit` flags. A predictive count close to the vocabulary size means little compression. One group from the separation screen means this screen found insufficient evidence to split. Neither count establishes a linguistic inventory.

On untouched outer validation queries compare `discovered` against `frequency`, then against individual signs (`unpooled`), the separation rule and one end-to-end training shuffle (`global_shuffle`). The latter preserves corpus counts and run lengths and repeats predictive selection. The `groups` metric is the chosen count, with `n` referring to the associated validation panel. The `<source>-groups.json` file records membership, selection curves, shuffle maxima and group scores. Fold-pair adjusted Rand agreement is diagnostic only and excludes degenerate partitions on shared types.

Both studies require distinct ordered development groups and 2–2,048 training types for the relevant fit. P51 needs complete windows on both sides. Its extra native comparison is omitted if the original vocabulary exceeds the cap. P52 needs three eligible training groups and at least one validation interior query. Insufficient support blocks the affected comparison. Only training data select the group count. Neither experiment attempts to decipher the symbols.
