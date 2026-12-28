# What the Linear A pilot found

The pilot asks one question. Which two signs occur side by side, in that order, on more objects than we would expect if we shuffled the signs within each continuous run?

We chose the question and the comparison. The program chose the sign pairs. It ranked **AB81 → AB2** first among 1,824 observed pairs. Only after scoring did we look up the catalogue labels and find **KU → RO**. The pilot had no information about sums or totals. It cannot tell us what the pair means.

## Reading the graph

Choose **Linear A · Blind pair search**. A pattern links to its two signs and to every parent object that supports it. Each parent counts once per pair, even if a pair appears on both faces or repeats in a list. The catalogue's word boundaries provide a separate check after scoring.

| Catalogue labels | Training objects (shuffled mean) | Validation objects (shuffled mean) | Objects with an indexed two-sign word |
|---|---:|---:|---:|
| KU → RO | 19 (5.22) | 9 (1.57) | 27 of 28 |
| SA → RA₂ | 14 (1.19) | 4 (0.88) | 17 of 18 |
| A → DU | 12 (2.90) | 3 (0.95) | 8 of 15 |
| A707 → A704, two fractions | 12 (4.25) | 6 (1.57) | 0 of 18 |
| TA → NA | 10 (2.76) | 5 (0.92) | 1 of 15 |
| KI → RO | 10 (2.93) | 2 (1.07) | 11 of 12 |
| DA → RE | 8 (1.83) | 1 (0.68) | 5 of 9 |
| RU → MA | 8 (1.84) | 1 (0.32) | 2 of 9 |

SA → RA₂ is a good candidate for inspecting whole words. TA → NA shows why that check matters. The pair recurs on five validation objects, yet only one of its fifteen supporting objects gives it a complete indexed word. Investigate longer forms and neighbouring words before assigning a role.

## Does a pair recur at other sites?

After fixing the ranks, the pilot looks up the catalogue site. One opportunity means the parent contains a continuous run with both signs, in either order. For a repeated sign the run must contain two copies. This is a descriptive check across training and validation together.

| Pair | Haghia Triada | Other sites combined | Number of sites with the pair |
|---|---:|---:|---:|
| KU → RO | 26/33 | 2/5 | 3 |
| SA → RA₂ | 18/20 | 0/1 | 1 |
| A → DU | 7/10 | 8/9 | 6 |

Only one outside object, from Zakros, contained both SA and RA₂ within a run. There is too little evidence to infer a site restriction. A → DU has better coverage for testing cross-site recurrence, though only eight of its fifteen cases include a complete two-sign word. Neither check supplies a translation.

In the atlas, choose the pair and open **Site check** for the denominators. Choose **Two hops** to reach the sites via the supporting objects. Objects that only provide opportunities are counted in the site check and omitted from the links.

## How the comparison works

1. Reuse P58's checksum-verified SigLA transcription, exact-copy removal and parent split. There are 334 training objects and 84 validation objects. The parser keeps A and AB catalogue signs and breaks runs at missing or unsupported entries and face boundaries. Editorial word boundaries do not break runs.
2. Replace the 277 training sign IDs with integers in order of first encounter. Search every adjacent ordered pair, including repeated signs and numerical marks. Training sees no readings, translations or labelled roles.
3. Shuffle each run 999 times, preserving its sign inventory and length. The score is the number of supporting objects minus the mean for the other 999 orderings. Repeat that calculation symmetrically for each shuffle, treating the observed order as one of its comparisons. Integer calculations multiply this difference by 999 to keep ties exact.
4. Compare each observed score with the **maximum** across the entire search in each shuffled training corpus, even for pairs absent from the observed order. Keep the top eight positive scores and any ties at the cutoff. Freeze the list before checking validation recurrence.
5. Repeat the shuffle comparison separately on validation with the list fixed. Each validation maximum covers only the frozen list. Unseen signs stay in place in the observed data and move with their runs during shuffling. Reveal catalogue labels and editorial boundaries afterwards.

An entry of **0/999** means none of these shuffled searches reached the observed excess. The smallest Monte Carlo probability estimate with the usual plus-one correction is 0.001. The comparison controls the search for ordered pairs under this shuffle rule. It does not control prior decisions about corpora or which question to ask.

Several earlier studies used these same development objects. Similar scribal conventions, copied lists or objects from a single site could produce a strong pattern. A useful follow-up would withhold whole sites and groups of similar documents, then check if the same pairs recur. No reserved test data were evaluated.

## Reproducing the pilot

Run the atlas builder with `--discover` and `--root` pointing at the research directory containing `post-submission/discovery-cache-v1/sigla-corpus.json`. It uses the P58 cache offline and NumPy shuffle seeds 9101 and 9102.

Source data from E. Salgarella and S. Castellan, [SigLA via pyaegean](https://github.com/ryanpavlicek/pyaegean/releases/tag/sigla-corpus-v4), [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The graph is a derived selection of catalogue IDs, attestations, labels and new comparison scores for local noncommercial research.
