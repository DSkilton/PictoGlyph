# P79 and P80 · Sequence endings

Both phases reuse the earlier development objects. P71 and P72 prompted the Indus question after inspection of these same held objects. Even a rare pattern in the following checks would be an exploratory lead requiring new inscriptions. Catalogue order is used throughout. A retained sequence can be a fragment and its last recorded sign may never have been a word ending.

## P79 · Does P122–P385 recur more than expected?

Input comes from the P58 partial CISI digitisation. Damage, uncertainty, changes of line and face boundaries interrupt runs. The P58 parent split also removes exact duplicate or reversed whole-object sequences.

* **Target.** Fix P122–P385 in advance for this reanalysis. Among validation objects with at least one retained run of three or more signs, count each object ending at least one such run with this pair once. Divide by the number of eligible objects. This statistic is identical across training sizes by design.
* **Training search.** Select all pairs ending retained runs of length two or greater on at least two distinct training objects. Count validation objects with at least one such ending on a run of three or more signs. The target only enters this search when it qualifies. An empty search yields zero. The size of this list can change with training size. Compare each rate with its own shuffled control.
* **Matched control.** Group validation objects by the sorted lengths of their eligible runs. For each of 1,999 random draws, permute whole objects’ vectors of penultimate signs among those with identical length signatures. Pair equal-length runs in catalogue order. This fixes lengths, all first and final signs, and overall sign frequencies within each length. Singleton strata stay fixed. The audit records the number of slots that changed donor.
* **Sensitivity check.** Independently permute the interior of each validation run, equivalently drawing a penultimate sign uniformly from its interior positions. First and last signs remain fixed. This keeps the same signs on each object. A three-sign run cannot vary under this check.

The audit in `p79-indus-terminals.json` records both controls for each training-selected pair and the fixed lead. The upper tail uses one plus the number of draws at least as large as the observed object count, divided by 2,000. For `max_tail`, compare that same count with the largest object count for **any** terminal pair in each draw, including pairs absent from training. The correction concerns the search across terminal pairs only. Inspect `variable` before interpreting a tail, as constant statistics are uninformative. Parent support and maxima use batched tensor operations.

When each eligible validation object supplies one run, `exact_target_blocks` also gives the exact single-pair conditional distribution. Within each length, the number of P122 slots paired with final P385 follows a hypergeometric distribution with the two position counts fixed. Convolve these distributions across lengths. With multiple runs on an object the calculation is omitted because the parent-block draws have different dependencies. The exact tail does not adjust for searching many endings.

The `standalone_train` list separates exact two-sign runs from the broader terminal search. `overlap` marks parents sharing both the ending pattern and the P324 opening. The two graph observations for a shared run use the same object and validation run number. Treat them as a single source.

## P80 · Can a recurring pattern predict a hidden closing sign?

The input panels use SigLA intact syllabic groups, DĀMOS intact syllabic words, retained Indus runs and normalized GORILA accounting lists. For a list, use the first label of each entry in a complete P67 run. Changes of qualifier, new faces, gaps and invalid amounts interrupt a run. Only sequences of at least three signs or labels qualify.

For each held sequence, hide its last sign or label. Remove all training sequences with the identical visible remainder. Count training parents for each possible answer, giving a parent at most one vote per answer, to form the frequency baseline. Learn rules using three possible clues.

1. The opening sign or label.
2. The sign or label immediately before the gap.
3. Both together.

A clue can vote for an answer if their joint pattern remains on at least two distinct training objects and two different visible remainders. For each active clue, add two pseudo-observations distributed by the frequency baseline and normalize. Sum the active clue distributions with equal weights before ranking. With no active clues, use the frequency baseline. With no remaining training examples, abstain. A missing answer earns zero and tied winners share credit. All validation questions remain in the denominator. The panels score first-choice accuracy per question, so a tablet can supply several dependent observations.

Each `p80-*.json` retains all discovered training rules, the number of questions with active clues, winners and reference answers. The graph illustrates the five most widely supported training rules per panel, ordered by training parents, distinct visible remainders and finally cue and answer for reproducible display. Each is checked wherever the cue applies and survives identical-remainder exclusion. Different rules may describe the same observation. These patterns can reflect formulaic writing, copying, common signs or editorial conventions. A grammatical role or administrative interpretation requires additional evidence.
