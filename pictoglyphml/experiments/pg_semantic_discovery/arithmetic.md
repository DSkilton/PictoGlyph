# P67 and P68 | Arithmetic hypotheses

Use the normalized Linear A rows and SigLA tablet groups from [P63](../pg_sign_investigation/aegean.md). Keep the adapted records local. Both faces stay together. The edition supplies grouping and numerical values. We assign integer IDs by first occurrence to every label. Only identity, row order and the recorded amounts enter candidate selection. Names reappear in the audit for inspection. The translation field is never read. Earlier work informed these experiments, including the example of HT 122. All results are exploratory.

## How a check works

- Accept a label followed by a positive integer, a printed proper fraction or both. Compute with exact rational numbers. This extends the integer-only P63 rule. The normalized fractions already reflect editorial interpretations.
- Any additional labels before the amount must match exactly throughout a run. A change, separator, bare number, gap, uncertain sign or malformed amount breaks the run. A blank qualifier leaves the unit unknown. Even identical qualifiers cannot establish comparable units.
- **P67** checks each run prefix of at least three rows. Does the last amount equal the sum of all earlier amounts? Each prefix starts at the beginning of the run.
- **P68** checks every consecutive triple in the given order. Does the first amount minus the second equal the third? Keep negative predictions and misses. A match alone cannot distinguish a balance, a shortfall or a coincidental arrangement.

## Reading the scores

**Exact** measures the fraction of all validation checks satisfying the rule. Under a uniform reordering of the same amounts, the distinguished slot must hold half the sum. The permuted score averages that exact probability. This is a fixed structural check across all four arms. Overlapping windows are dependent.

**Verified fraction** measures the fraction of *all* validation checks where the final label had exact matches on at least two distinct training tablets and the arithmetic holds again. This is a yield measure. No qualifying labels gives zero yield. The audit includes the number triggered so marker-specific success can be checked separately. Keep single-tablet observations as leads. Block scoring with fewer than two eligible validation tablets and block the learned comparison with fewer than two eligible training tablets.

The shuffled control averages 999 refits with training labels reassigned among checks within each qualifier and run-final status. This preserves label frequencies in those strata. The control can be identical where assignments are constrained. The GPU worker batches label matches and distinct-tablet checks across these draws. The parser and rational arithmetic run on the CPU. These comparisons are descriptive.

## Inspecting the evidence

Open `p67-linear-a-totals.json` and `p68-linear-a-balances.json` inside each arm.

- `training` and `validation` record all eligible checks with source row, amounts, expected value, signed difference (observed minus expected) and metadata.
- `candidates` gives the number of independent objects with a match, including a sensitivity check counting only varied inputs. For each scribe and site, `supported_elsewhere_n` counts validation checks with a known value and at least two training hits on different tablets outside that value. This diagnostic excludes training tablets with unknown attribution among eligible checks. `supported_elsewhere_exact` counts matching cases in this subset.
- P67's `hierarchy` is a separate follow-up. The subtotal pass resets after every frozen candidate and tests blocks containing at least two preceding amounts. A grand-total proposal requires one occurrence of the same candidate near the end of side a and in the penultimate position on side b, matching qualifiers and intact tails. Add the two candidate amounts and any single intervening final entry on a, then check the final amount on b. The two proposed subtotals can each fail their own checks. Inspect those misses before interpreting any grand-total match.
