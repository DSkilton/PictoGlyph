# P85 and P86 · Testing the arithmetic behind KU-RO

Both studies use the P75 compatible prefix on the same development tablets. A prefix is the run of at least two eligible entries with matching qualifiers before KU-RO. Each physical tablet stays on one side of the split. The selected arms change the training tablets only. The six discrepancies motivated these questions, so this is an exploratory reanalysis of familiar cases.

## P85 · Can the fraction signs explain the differences?

Read whole numbers from the Aegean number glyphs. Use the edited rows to locate the quantities and check agreement on integer parts and the presence of a fraction. Count the raw signs A707, A704 and A732 separately. Assign each any of the eleven positive proper twelfths, allowing equal values and imposing no relationship between signs. This gives 1,331 trial assignments. Twelfths are a modelling choice. Values outside the grid remain possible.

For each equation, subtract the written total from the inputs. The stored `whole` plus the dot product of `coefficients` and the proposed fractions must be zero. Run the original prefix and a second rule allowing one preceding compatible row with a divider. Keep every assignment tied for the highest fraction of exact training equations, weighting tablets equally. With no fractional training equations, retain the entire grid and mark the fit as absent. On each held equation calculate the share of retained assignments that balance, then average over equations. Compare with all assignments and the fixed edition values of ½, ¼ and ¾ in the sign order above. These shares measure compatibility under the trial grid. They have no probabilistic interpretation for the ancient readings.

The audit in `p85-fractions.json` records the equations, assignment counts, possible numerators for each sign and raw U+1076B markers. Marginal values can depend on each other. Inspect the equations before combining any of them.

| Tablet | Constraint in the pinned data | Limit on interpretation |
| --- | --- | --- |
| HT104 | Two A707 signs must make one unit. | This single training tablet fixes A707 at ½ in the full and selected-17 arms. The other two arms have no training equations. |
| HT13 | One net A707 must equal zero. | No positive fraction fits. Row 2 contains U+1076B markers that warrant checking against the original. |
| HT9a | Including the divided row leaves twice A707 plus A704 equal to two units. A732 cancels. | 55 assignments fit before training. None of those fit HT104. The original shorter prefix cannot balance on this grid. |

## P86 · Can we reconstruct a hidden amount?

Keep every eligible list regardless of its original balance. Hide one component at a time and subtract all other components from the written total. Separately hide the total once per list and sum the components. Work in exact rational numbers using the edition's quantities. A non-positive reconstructed amount is an abstention scored as a miss. Compare with the most common visible component and the most common training amount of the corresponding kind. Split credit evenly across tied modes. Average credit first within each tablet, then equally across tablets.

The audit in `p86-masked.json` shows the visible amounts, predictions, hidden truth, credit, coverage and estimates after omitting each tablet. Balance is checked after prediction. The balanced and unbalanced subsets are diagnostics only. The original eight validation lists come from six physical tablets. Each listed amount in a balanced list follows algebraically from the others, so 13 recovered entries in two lists provide two arithmetic checks. The 39 masks in the six mismatching lists all fail under the same rule. Multiple masks from one list cannot supply independent evidence. This experiment simulates hiding readable quantities. It cannot establish the contents of damaged or missing rows.
