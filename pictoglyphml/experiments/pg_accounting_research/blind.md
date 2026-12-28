# Subtotals and blind marker discovery

## P87 · Can the subtotals and the final amount both be checked?

`p87-hierarchy.json` records every eligible pair. A strict run consists of adjacent labelled quantities with identical qualifiers. A missing or unparsable row or a change of qualifier ends the run. Whole amounts and explicit proper fractions use exact rational arithmetic. A blank qualifier leaves the unit unknown.

For each amount immediately following a different label, look for an earlier occurrence of that label in the same run. Also check both final positions on the corresponding A face when evaluating a B face. The A run must reach its last row and have matching qualifiers. Each eligible pair gets its own record, even when it fails.

* **Direct** adds the two repeated-label amounts.
* **Including tail** also counts the single trailing A entry if present. Both rules coincide on same-face pairs.
* **Components** check each subtotal against its preceding compatible rows. For the second subtotal on one face, start after the first subtotal. Fewer than two input rows leave that check unknown. In the graph a combined claim needs both components and the final sum to agree.

The order control gives each amount in a proposed equation an equal chance to occupy the result slot. It counts the share of slots that yield an exact identity. The table reports equal-object means over all pairs and over each face type, with fewer than two eligible validation objects marked `BLOCKED_DATA`. These fixed rules use identical validation data in all four arms. Repetition across arms contributes no new observations.

HT 122 motivated this check after earlier inspection. Its recorded subtotals 31 and 65 give 96. Including the trailing KU-DA entry of 1 gives the recorded 97. The two strict visible prefixes give 16 and 15. This leaves the components unresolved. A single cross-face fit cannot establish the function of KU-DA or an accounting convention.

## P90 · Would an anonymous search nominate the same marker?

Read `p90-blind.json` first. The program writes this ranking from training rows before scanning validation. Opaque IDs reflect first encounter within an arm. A marker receives one vote per distinct training object containing at least one exact match for that family. The rank equals one plus the number of markers with more votes. Equal support retains ties. All candidates with at least two votes advance. A singleton remains exploratory. Only after testing the frozen selection does each family file reveal spellings, training witnesses, validation checks and contradictions.

| Family | Inputs to each equation |
| --- | --- |
| strict | All earlier quantities in the same strict run |
| broad | A contiguous prefix allowing internal word dividers and ignoring qualifiers. Mixed units can produce misleading matches. |
| repeated | Entries sharing one repeated label in a mixed strict prefix |
| other | The complementary entries in that same prefix |
| hierarchy | P87 pairs including any trailing A entry |

All input sets require at least two quantities. Each possible closing row is tested. Repeated and other retain every eligible partition, so multiple checks can include a given row. The marker being ranked is always the closing row's first label. The program uses token equality, recorded order and quantities. It has no preferred spelling or supplied translation. These are targeted arithmetic hypotheses inspired by earlier analyses of this corpus. An anonymous replay measures rediscovery under those assumptions.

The score is the fraction of eligible cases both triggered and exact, averaged with equal weight per validation object. Unseen and unselected IDs always contribute zero. Zero can therefore reflect total abstention. Check `triggered` and `verified` alongside the score. Fewer than two eligible objects in either split block a comparison. The shuffle control repeats selection with 999 permutations of training closing IDs within run-final status and qualifier strata. The order control keeps the actual triggers and averages over all result slots. Neither control establishes a translation or a significance level. Overlapping cases and the five searches share evidence. Independent replication requires new objects.

For the strict and broad rules, the anonymous audit also reports the largest number of matching training tablets achieved by **any** single marker under each of those 999 shuffles. This checks how often searching over many markers yields a lead as large as the observed leader. It only accounts for the search within that rule. Each candidate also lists the supporting tablets left when identical-amount inputs are set aside. This is a diagnostic for simple tallies and does not alter the frozen selection.
