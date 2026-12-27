# P49 · What does sign order reveal?

The input consists of ordered runs from I.Sicily Greek, with an independent local comparison on the approved LiRE Latin pilot. Preserve the existing sequence boundaries. These reflect editorial decisions and carry information. Each training sample gets integer identifiers in order of first appearance. Fitting sees those integers and boundaries. It receives no Unicode values, script or class labels, meanings, source identifiers, dates or locations. No sequence crosses a run or group boundary.

## Missing sign

Count adjacent pairs on the training runs. Estimate each sign’s left and right neighbour distributions, adding one pseudo-observation distributed according to the training frequencies. For a hidden position, multiply the distribution predicted by the left sign by that predicted by the right sign and divide by the prior. This corrects for counting the prior twice under a conditional independence approximation. A missing neighbour vote falls back to the prior. A sign absent from training gets zero credit.

Each validation query hides one interior sign and supplies both immediate neighbours. Queries overlap. Report top-1, top-3 with fractional tie credit and top-1 averaged equally over represented groups. The frequency baseline ignores order. The within-run shuffle preserves each run's sign counts. The global shuffle preserves corpus counts and run lengths. Validation input is identical for all controls. The recovery file records per-group top-1 and unseen counts.

## Does a familiar distinction emerge?

The exploratory structure check uses each training sign’s two neighbour distributions. Concatenate their square roots and compute cosine similarities. The scoring reference uses the 24 basic Greek letters. Latin uses A, E, O and a conservative subset of consonants. It omits ambiguous I, U, V and Y as well as J and W. This is a written-letter convention. It does not establish the pronunciation of a historical occurrence.

- **Pair AUC** asks how often two letters in the same reference category are more similar than two in different categories. Ties receive half credit. Compare with absolute differences in log frequency and with 199 assignments of the same number of vowel labels to random letters. Pairs share signs. They cannot be treated as independent observations.
- **Two-group split** is a follow-up to the pair ranking. Before opening reference classes, centre the training similarities, weight by training frequency and split at zero along the leading axis. Two groups are specified in advance of this split. The algorithm supplies no names for them. Adjusted Rand compares with the reference while ignoring the ordering of the two groups. One means exact agreement, zero denotes chance-adjusted agreement.
- Run 99 additional permutations each within runs and across the corpus. The first preserves the identities of the letters occurring together in a run. The second also breaks that association. The raw draws and reference labels are in the pairs JSON file. These are descriptive controls, not independent training datasets.
- The structural panel scores reference types represented in validation only after fitting. It blocks if a required type is absent from training or either class has fewer than two types. The missing-sign panel retains all queries, including unsupported positions.

The structural result is descriptive of an alphabet already present in training. The held-out prediction concerns new occurrences, not a new writing system. A clean partition alone cannot prove that the model learnt an alphabet, its semantics, a translation or a script's ancestry.
