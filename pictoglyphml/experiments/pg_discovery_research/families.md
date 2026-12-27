# P53 and P54 · What do visual families tell us?

Both experiments follow the [P46 clustering procedure](../pg_symbol_research/appearance.md). Shape assignments are frozen before training labels name the families. Validation readings enter scoring only. The Greek panel has one case for each interior sign of a visible run in the I.Sicily editions. We simulate damage on modern printed letters with 90% pixel concealment and Gaussian noise. The validation typeface differs from the training typeface. A result here applies to this simulation.

## P53 · Reading damaged letters with the help of neighbours

Compare **combined** with **visual** for each held position. The visual model counts training letters in the assigned family and adds five pseudo-observations distributed like the overall training letters. The sequence model looks at the two immediately adjacent letters within that run. It adds five observations based on the two one-sided counts, themselves smoothed with five observations from the training frequency.

The combined score adds the log frequency of a letter once, then its visual and sequence log ratios relative to this frequency. These are ranking scores. Correlated clues can count the same evidence twice. Also compare the unsmoothed P46 family vote, the sequence model by itself, and a control that permutes whole neighbour pairs within each training inscription using seed 5317. The unordered Hiragana release cannot supply these neighbours.

Open `evidence.html` for the first three available improvements, declines and ties in validation order. Each table breaks down the three leading choices. The tile shows the family centre. `sicily-greek-fusion.npz` includes those votes and the visible neighbours for every case.

## P54 · Do two different shape families support the same reading?

This applies separately to the simulated Greek panel and the approved local Hiragana manuscript crops. For the latter, the study reuses the verified P46 cluster assignments, centres and crop identifiers for the corresponding arm. It checks them against the approved manifest and saved validation identity without rereading the image collection. The public run omits that panel.

Each shape centre points to its closest **different** centre by cosine similarity. This step sees no letters. Exact ties use the first centre in saved order. For each held image, **linked** predicts with the training labels of the linked family alone. A high score means a different visual family often supports the same reading.

- **shuffled_links** randomly relabels the whole graph using seed 5417, preserving its structure. One draw can be noisy.
- **uniform_other** gives the exact expected score if each centre points uniformly to any other centre. This average over possible links has no single predicted label.
- **own** uses just the assigned family. **frequency** uses the overall training counts.

Open `evidence.html` for candidate pairs ordered by visual similarity. Each card shows the centres, contributing group counts and example training identifiers. Cross-group agreement is the fraction of all pairs of training occurrences from the two families, drawn from different groups, that share a label. This diagnostic weights large groups more heavily. The held-out scores provide a separate check. `*-links.json` records the pair counts and links, including reciprocal links. Damage, typeface, stroke variation or clustering can all separate shapes that share a label. Expert review is still needed to identify a written variant.

Both phases retain unknown validation letters as misses and award fractional credit for tied ranks. Equal-group top-one averages over groups with cases. Each panel's JSON contains the group lists and validation fingerprint. Load NPZ files with `allow_pickle=False`. Stable display ordering can show one choice from a tie. Results cannot establish meaning or a shared historical origin.

I.Sicily editions adapted from Jonathan Prag and contributing editors, University of Oxford, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Retain [source attribution](https://doi.org/10.5281/zenodo.2556743) and edition identifiers.
