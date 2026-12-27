# P55 · Do place and time help predict the next sign?

Use ordered I.Sicily Greek and, separately, the local approved LIRE Latin pilot. An eligible group needs a valid date interval, a documented locality or province and at least one pair of adjacent signs. Exclude broad Greek labels Sicily, Sicilia and Malta. Every pair stays inside its visible sequence. At each position we show the preceding sign and hide the next one. A sign can be the answer in one case and a visible clue in another. These cases are dependent.

For each validation group, only training groups ending **strictly before** the earliest possible validation date can vote. The calendar runs directly from 1 BCE to 1 CE. Endpoints at zero are excluded. Each contributing training group has a transition table normalised to unit mass so a long inscription cannot dominate by length alone.

| Method | Weight per eligible training group |
| --- | --- |
| previous | Equal weight |
| time | Halve the weight every 150 years of separation |
| place | Triple the weight for the same catalogue locality or province |
| combined | Multiply the time and place weights |
| shuffled | Permute combined weights among eligible earlier groups with seed 5517 |
| frequency | Equal weight, ignoring the preceding sign |

For each method scale the weights to mean one and add the weighted transition tables. For the given preceding sign add one pseudo-observation distributed like the weighted marginal of following signs. This also gives a fallback for an unseen preceding sign. Empty histories abstain for zero credit. Unseen answers receive zero, and tied positive scores share credit at the cut-off. The fixed validation panel includes cases with no history. Equal-group top-one averages each group's mean credit.

Compare **combined** with **previous**, then with **time** and **place** individually. Temporal contrast requires different lags and geographic contrast requires both local and other evidence. Combined and shuffled comparisons require both contrasts within the same validation group. Methods with fewer than two informative groups are marked blocked. This is a support check, not a statistical significance test.

- `*-audit.jsonl` gives each held group's history count, same-place count, closest time gap, contrast flags, scores and the leading options for each visible preceding sign. An empty choice list indicates abstention.
- `*-periods.jsonl` lists training groups and their eight most common transitions by place and 200-year period, weighted equally per group. This descriptive table excludes records spanning period boundaries. Forecasts use the original intervals.

The locality or province describes the catalogued inscription. Changes in the surviving record or text type can alter the observed frequencies. Any predictive gain needs further evidence before interpreting it as historical spread.

I.Sicily editions adapted from Jonathan Prag and contributing editors, University of Oxford, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Retain [source attribution](https://doi.org/10.5281/zenodo.2556743) and edition identifiers.
