# Where else does this sign pattern occur?

Look up parallels in the original training material without starting a job or changing any predictions. Run from the repository root in the PictoGlyph environment with the source caches mounted.

```bash
python -B -m pictoglyphml.experiments.pg_scaling.recall \
  --scope core --job full-s17 --corpus linear-a --left AB81 --right AB6
```

Use `--scope pilot` for the three public streams or `--scope extended` for the additional LiRE study. Supply one to four signs per side in reading order. Use `--job selected-s17` to limit the lookup to the matching selected training parents.

## Example from the Linear A training partition

The immediate neighbours AB81 and AB6 surround five different signs across nine occurrences.

| Sign | Occurrences | Distinct source parents |
| --- | ---: | ---: |
| AB73 | 4 | 3 |
| AB56 | 2 | 2 |
| AB27 | 1 | 1 |
| AB53 | 1 | 1 |
| AB79 | 1 | 1 |

AB73 occurs in HT 54, HT Wc 3014 and ZA 10. AB56 occurs in HT 119 and HT 47. The count reader favours AB73 while the training transition graph favours AB56. The graph scores each side separately, so two individually strong links can outweigh direct matches. This is an illustrative training query, with no independent answer or inferred meaning.

* **statistical** ranks the count reader's top five candidates with ties, reports their graph scores and lists the graph leaders. Scores can remain positive with zero direct matches because each reader uses other evidence.
* **routed** shows the P146 soft mixture and each expert's contribution if the requested reader has finished and passed verification. It remains null until then. A mismatched or corrupt study raises an error.
* **training_parallels** lists every observed filling between the immediate neighbours within an intact training run. It counts occurrences and distinct parents separately. Up to three examples per sign come from different parents, with complete context matches first. Run and position are one-based offsets in the processed sequences. These offsets may differ from a museum's line numbers.

The lookup reads pinned records locally. No validation answer contributes to the ranking or support counts. The parallels provide material to inspect independently of the neural reader. No examples are written back into the graph or used for fitting.
