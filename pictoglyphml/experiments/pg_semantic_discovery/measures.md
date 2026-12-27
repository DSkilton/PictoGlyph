# P69–P70 · Quantities and possible item labels

These panels ask which markers warrant review. They use existing P59–P66 development sources and parent splits. All arms keep the same validation objects, including occurrences of markers missing from the training sample.

| Panel | Training evidence | Validation question |
| --- | --- | --- |
| P69 · Linear A | Fractional component following a label | Does this label accompany another fractional amount? |
| P69 · Linear B | A label and integer immediately after another label and integer | Does the label recur in this second position? |
| P70 · Linear A | A sign directly before a recorded fraction | Does the edition classify its other occurrences as logograms? |

## P69 · Measurement clues

**Linear A.** Match normalized GORILA tablet entries to retained SigLA parents by the P63 shelfmark rule. Require one or more intact labels followed by one positive integer, one proper fraction or both. Normalize Unicode fractions before matching. Exclude approximations, unresolved signs, multiple amounts, dividers and damaged entries. Keep the last label before the amount. The target records a fractional component as written in the edition. The analysis makes no conversion between units.

**Linear B.** Use retained DĀMOS objects. For each intact label followed by a positive integer, check whether another intact label and integer immediately precede it on the same line. For example, in `X 4 Y 2`, Y occupies the second position. A gap, punctuation or damage breaks the connection. A negative means no intact adjacent pair was observed. This pattern can reflect a subunit or a succession of different goods, people or other countable items. It does not identify unit values.

## P70 · Possible item signs

Use SigLA tablet faces. Each retained occurrence has a catalogue ID and a syllable or logogram annotation. Pool these two classes together in training. The training signal is a fraction immediately following the occurrence on the same face in catalogue order. SigLA does not include all integer amounts. No search skips blank attestations. The audit records face offsets, with row set to 1 for the single stream of each face.

The held-out target uses the editor’s logogram classification. This is a broader role than commodity. A logogram may stand for a person, a product or another concept. Publication conventions could influence both fractional placement and logogram classification. Even a highly ranked sign with repeated support needs independent evidence to associate it with a specific good.

## Reading the evidence

The model encodes markers as arbitrary IDs by first occurrence. It uses no translation, spelling, numeric ID value or reading as a predictor. Calculate each marker's positive rate within each training object and average the rates with two pseudo-objects at the training occurrence prevalence. Markers on fewer than two training objects receive that prevalence. P70 scores refer to fractional associations and cannot be interpreted as probabilities of a logogram.

Average precision ranks validation occurrences, entering tied scores together. Compare with three controls.

- `shuffled` averages 99 refits after shuffling the training outcomes separately within each object. This preserves marker frequencies and each parent’s number of positives. Single-class parents remain unchanged.
- `frequency` assigns one constant score, so average precision equals validation prevalence.
- `popularity` ranks by the number of distinct training objects containing a marker.

A panel needs two or more distinct objects per class in both training and validation. Multiple occurrences on one object may be dependent. The GPU worker computes the grouped profiles and refits together in PyTorch. Extraction and tie-aware scoring use the CPU.

Open the per-arm JSON file named after each panel, such as `p70-linear-a-logograms.json`. The `candidates` list requires positive evidence on at least two training objects. `candidate_checks` includes absent markers and counterexamples in the same order. Positive and negative parent counts can overlap. The `training` and `validation` tables retain case locations and positive flags. P69 includes the recorded amount for review. Source names in these tables can themselves contain editorial interpretations. Keep these adaptations local for noncommercial research with the source credits in the study plan.
