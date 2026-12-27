# P43–P45 · Forecasting letter use from time, place and coastal links

Each question hides every letter of a Greek inscription group. Given the catalogue context, predict how frequently each letter occurs. An example prediction might assign α a share of 0.2 and β a share of 0.8. If the inscription actually contains equal parts α and β, the overlap is 0.2 + 0.5 = 0.7.

Each training group contributes its own normalised letter counts. The method averages them using the weights below, then sums the smaller of the predicted and observed shares for each letter. Higher `profile_overlap` is better. Scores run from 0 to 1. The final average gives each validation group equal weight. This statistic describes the overlap of two distributions. It does not measure whether individual symbols were read in the right order.

## Reading the tables

The selected samples use one quarter of training groups before filtering, with seeds 17, 42 and 73. Full uses all eligible training groups. All arms hold the same validation cases fixed. The pinned [I.Sicily edition](https://doi.org/10.5281/zenodo.2556743) groups related inscriptions by catalogue identifiers and textual similarity before splitting. Training and validation groups and edition identifiers are disjoint. These experiments use visible, normalised Greek letters, excluding supplied or uncertain readings under the shared extraction rules. No letter in the held text contributes to the forecast.

- `train_n` counts eligible training groups before selecting references for each query. `n` includes every eligible validation group.
- A letter unseen in eligible references has zero predicted probability. A query with no references contributes zero overlap to all methods. A query with no meaningful difference between weights remains in the denominator.
- `contrast_coverage` is the proportion with potentially different reference weights. With fewer than two such groups, the corresponding profile scores are blocked. A small sample remains exploratory even if the computation succeeds.
- Rotated controls cyclically move weights among eligible references once in deterministic order. They are diagnostic checks, not sampling distributions or significance tests.
- Each dataset's JSONL file contains the group, recorded interval and locality, reference and coverage details, observed counts, predicted shares and scores. Within a forecast, weights depend only on catalogue or route information. Scoring uses observed counts afterwards.

## P43 · Do recent inscriptions predict letter use better?

Only groups whose latest possible year strictly precedes the query's earliest year can vote. The calendar treats 1 BCE and 1 CE as adjacent years and excludes ambiguous year-zero endpoints. The nearest possible gap between the two intervals determines the weight.

| Method | Contribution per earlier group |
| --- | --- |
| all_past | Equal weight |
| recent_past | Halve weight for every 150 years of separation |
| rotated_time | Rotate the recency weights among the same earlier groups |

The `evidence.html` heatmap and `training-attestations.jsonl` show the fraction of training groups containing each letter within 200-year periods. The visualisation omits intervals crossing period boundaries. The forecast retains those intervals. This tracks changes in recorded usage. Normalised letters provide no direct evidence of changes in glyph shape.

## P44 · Do geographically close inscriptions help?

Each query requires a catalogue locality and one consistent origin coordinate across its editions. Island-wide labels are excluded. A training group must overlap the query's date interval, have a different locality name and have different coordinates. Groups at the same coordinates share one site's weight.

| Method | Contribution per site |
| --- | --- |
| all_sites | Equal weight |
| nearby | Halve weight for every 50 km of great-circle separation |
| rotated_space | Rotate the distance weights among eligible sites |

The training heatmap covers dated groups with accepted localities and coordinates across all periods. Catalogue origins can be uncertain. Preservation, text length, date-range width, formulae, genre and editorial conventions can affect both the map and the measured overlap. The analysis cannot establish where a sign first arose or the direction it spread.

## P45 · Do modelled coastal links add information beyond distance?

Reuse the [ORBIS v2](https://github.com/emeeks/orbis_v2/tree/65881112a6e5246d0bf3a90ac22dad7a2728cc2d) coastal graph and P14b city mapping. Only inscriptions dated entirely within 100–300 CE are eligible. Siracusa, Messina, Marsala, Palermo and Agrigento require the corresponding ancient place reference and an origin coordinate within 5 km of the ORBIS site for every edition. The same date-overlap and distinct-site requirements apply as in P44.

| Method | Contribution per eligible site |
| --- | --- |
| distance | Use the 50 km distance weighting |
| distance_route | Double the distance weight for directly linked coastal sites |
| rotated_route | Rotate the direct-link indicator while retaining true distances |

The route contrast needs both linked and unlinked sites. A secondary comparison pairs each directly linked site with the closest unlinked alternative in log distance, within a distance factor of 1.5. Each matched pair receives equal weight. A control site may be reused. The forecast compares linked sites alone with these matched controls alone. The matched comparison has its own coverage threshold. A modelled link cannot establish direct trade, migration or actual cultural influence.

## Provenance

I.Sicily, Jonathan Prag and contributing editors, University of Oxford, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Editions normalised, grouped and summarised. ORBIS v2, Elijah Meeks (2013), MIT. The verified cached ORBIS folder retains the licence. Keep all outputs local for non-commercial research.
