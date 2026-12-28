# P96 · Transfer and formula controls

Does the same search find repeatable sign order on three independent development panels? Run it on Linear B first as a known-script comparison, then separately on Linear A and the Indus corpus. Only the procedure transfers. No cross-script sign mapping, reading, translation or learned weight passes between panels.

## Screening

Use the checksum-pinned DĀMOS, SigLA and CISI extracts from P57 and P58. Preserve their existing partitions. The DĀMOS reader supplies syllable sequences inside accepted words, SigLA supplies runs of catalogue signs, and the CISI extract breaks runs at uncertain, damaged and line boundaries. These editorial differences affect the chance of finding repetitions.

Before training selection takes effect, form connected groups across the complete development parent list for each script. Join parents that share a six-sign string inside an intact run in either orientation. Also join normalized SigLA aliases and close whole-object sequences in either orientation. The latter screen flattens runs for exclusion only. It requires exact matches below five signs and otherwise allows one edit or one tenth of the longer length rounded down, whichever is greater. An index looks for an intact piece among one more non-overlapping pieces than the edit budget. A full edit-distance check confirms each proposed near match.

Keep one representative per group by catalogue ID, preferring a validation representative over training. For selected arms, keep that representative only if it belongs to the original arm. This prevents a second version of a validation object returning as training and keeps selected training nested in full training. Screening uses complete strings for exclusion. It can remove unrelated formulaic records and miss shorter shared fragments or unrecorded aliases. The full audit records multi-parent families and retained IDs.

## Comparisons

Assign opaque codes independently in each arm and script. Training codes are fixed before encoding validation, and held-only signs never enter the training dictionary. Each search uses the P91 ranking rule for lengths two to five, including ties. The scoring unit is a validation parent containing at least one nominated sequence. Parents with no usable opportunity remain in the denominator.

| Method | What changes |
|---|---|
| `ordered` | Nominate on the original training runs. Measure coverage on intact validation runs. |
| `shuffled` | Keep these nominations. Average validation coverage over 99 within-run permutations. |
| `rotated` | Keep these nominations. Move the first sign of each validation run to its end. This preserves cyclic order and changes the run boundaries. |
| `scrambled` | Scramble each training and validation run independently before starting. Nominate again from scratch and score that scramble. A stable parent seed keeps the validation permutation the same across arms. |
| `scrambled_expected` | Compare this second shortlist with another 99 within-run validation permutations. |

Read the ordered versus shuffled coverage first. Rotation shows how much is sensitive to the endpoints. The double scramble is one negative-control dataset for each script, so the number of surviving patterns is a diagnostic. It cannot estimate a general false-positive rate.

In `p96.json`, look under `scripts` for each panel, its training code dictionary and its `ordered`, `rotated` and `scrambled` audits. Each records individual nominations and source parents. For the ordered and scrambled searches, `passes` counts nominations whose validation excess clears the maximum-over-shortlist permutation screen at p ≤ 0.05. The minimum attainable p is 0.01. The correction applies separately to each shortlist, without adjustment across scripts or arms. Shared development objects, formula screening and small panels limit the conclusions. A stable pattern alone cannot establish meaning or historical contact.
