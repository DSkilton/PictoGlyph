# P138 · Which evidence helps recover a missing sign?

This study reopens both P123 sequence arms and their original training and validation partitions. It verifies the source digest, training inventories, vocabulary order, model settings, question counts and replayed count controls. Neither neural encoder trains again. Preserve the P123 output alongside the new study.

There are ten separate inventories. Linear A, Linear B, Indus, Coptic, Egyptian tomb signs, cuneiform and Sicilian Greek contain signs or letters. The three Rosetta streams contain editorial words. The source inventory is given. A gap must have at least one intact token on each side, and the reader can use up to four per side. Each gap is a separate question. The hidden value does not enter its own prediction. Neighbouring questions can overlap. Unseen answers count as misses, and equal-ranked candidates share credit.

## Reading the comparisons

Each row in `scores.csv` identifies its arm, inventory and method. `full/all` and `selected/all` pool every scored position. Their `equal_script_top1` also gives each of the ten streams a single vote. The original parent-group hash defines the selected quarter. Both arms see the same validation positions.

| Method | Evidence | Paired comparison |
| --- | --- | --- |
| frequency | Training gap targets | — |
| left_counts, both_counts | P123 local counts at increasing context widths | frequency |
| gru | Frozen P123 past-only model | left_counts |
| bigru | Frozen P123 bidirectional model | both_counts |
| blend | 75% both_counts plus 25% bigru | both_counts |
| blend_site, blend_period, blend_object_type, blend_motif | One recorded field added to the blend | blend |
| blend_metadata | All matching fields added to the blend | blend |
| blend_shuffled | Mean credit over 32 shuffled training metadata assignments | blend |

The fixed mixture is a development hypothesis motivated by the prior P123 results. The study never picks a weight by evaluating validation answers. There is no independent test of a selected winner here.

For each field value, the training evidence counts intact gap targets in matching training parents. It adds 32 prior observations distributed like the corpus target frequencies. The resulting probability divided by the prior is a lift, clipped to 0.25–4. The blend is multiplied by the fourth root of the geometric mean of matching lifts and renormalised. Missing and unseen field values are neutral, as are tokens with no training target occurrences. A shuffle moves each training parent's whole metadata tuple together within its stream. It preserves the list of tuples, but long and short documents can change the number of tokens associated with a field. Validation metadata stays fixed. The shuffled row averages the separate scores of the permutations.

The phase metrics include metadata support by field, unsupported targets and paired net credit. `intervals_pp` contains 95% Bayesian bootstrap intervals in percentage points for the neural blend vs counts, metadata vs the blend and real vs shuffled metadata. Each of 2,000 replicates weights whole validation parents with independent exponential draws. Rosetta editions of a section move together. These intervals condition on the saved models, metadata permutations and available parent records. They do not address seed variation, multiple comparisons or possible dependence between different artefacts.

## P139 · Reuse a gap reader

Call `pg_resnet_research.sequence.predict(stage, previous, corpus, left, right, arm="full", metadata=None, k=5)` with the verified P138 stage and original P123 directory. Supply a list of one to four tokens per side in reading order. Optional keys are `site`, `period`, `object_type` and `motif`, expressed in the same vocabulary as the source catalogue.

The stage stores the training reference in `sequence.pt` and points to the original neural checkpoint by its SHA-256 digest. No validation text or targets are copied into the reference. Use only trusted local checkpoints. Scores are uncalibrated, and candidate fields expose local counts as probabilities, BiGRU scores, metadata multipliers and tie sizes. When all context is unfamiliar the result flags it. A predicted catalogue symbol establishes neither meaning nor a verified link from an image classifier's local class.
