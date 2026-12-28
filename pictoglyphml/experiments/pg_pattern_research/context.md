# P92 and P94 · Context checks on Linear A

P91 supplies each arm's frozen motifs. The fixed question lists below let us compare the entire procedure across arms. The motifs themselves can differ. Neither study assigns readings or translations.

## P92 · Sequence roles

Enumerate every two to five sign window inside a continuous SigLA run. A break ends a run, regardless of whether a divider, damaged position or unsupported sign caused it. Face boundaries also end runs. Positions describe starts, interiors, ends and entire runs. They do not identify intentional word dividers.

Only after nomination, inspect editorial word indices. A window with any missing index is unknown and stays in the descriptive profile only. A window with distinct indices crosses words. A window with one index continuing beyond its edge is part of a longer word. Otherwise, score it as an entire indexed word. This is an editorial convention.

On all indexed windows predict whether each is an entire word. Start from the training proportion for that length, then refine by position, then by nominated sequence and object type when available. Each step uses two prior votes, starting from 0.5. The matched comparison substitutes a non-nominated training motif of equal length and object type with the closest number of supporting training parents, within a factor of two. Both matched methods fall back to the position estimate where no peer exists. Ties use catalogue order. The score is one minus binary Brier loss.

Inspect the role counts, controls, coverage, predictions on nominated windows and paired comparisons in `p92.json`. Most windows may receive identical predictions, so check matched support before interpreting gains.

## P94 · Can metadata help complete a motif?

Predict every successor with at least one preceding sign in the same run. Use the longest visible suffix that matches a frozen motif minus its final sign. Count all training successors for that prefix, even when they would not complete a nominated pattern. Use one distribution per supporting parent and two training unigram votes. A missing prefix or unsupported context receives the unigram distribution. Opportunities and exact completions in `p94.json` use the same longest prefix rule.

The combined method weights donors by one plus the count of shared known fields and normalises weights to mean one. Fields are site, coarse period, object type and a unique matching site-specific GORILA scribe attribution. Missing metadata casts no vote. No material field or precise date intervals are available. Compare text alone, each field individually, each omission and 39 deterministic shuffles of whole training metadata vectors within power-of-two token-count bands. The shuffled score averages losses across draws.

Score one minus half the multiclass Brier loss. Unseen successors receive zero target probability. Top choices in the audit use catalogue order for ties and are illustrative only.

For sensitivity to new sites and hands, refit the inventory and unrestricted bigrams separately for each known held level, removing that level and unknowns from training. Exclude the held field from scoring. This avoids using a shortlist exposed to the excluded level. It tests bigram transfer, not independent replication of the motif search. Fewer than two outside training parents for any level or fewer than two held levels with donor support blocks the comparison. The reported training count is the available pool. See `transfers` for exact per-level counts.

## Reading the estimates

Both scores average first within parent and then equally over eligible validation parents. The reported n counts parents. A 1,000-draw paired parent bootstrap in each audit describes uncertainty conditional on this split and its fitted models. It does not correct for searches across hypotheses, repeated templates across tablets or sensitivity to other corpora. Treat small differences spanning zero as inconclusive.
