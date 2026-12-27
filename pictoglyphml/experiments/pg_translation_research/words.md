# Reading the word and phrase results

## P35 · Canopus

All seven P32 methods rank occurrences inside a supplied passage pair. DG means Demotic Egyptian to Ancient Greek. GD reverses the same correspondences. The 23-section selected samples and the 46-section full arm train on Rosetta only. Canopus provides no training links. A prediction tied at first or at the cut-off receives fractional credit. An unsupported answer scores zero, including abstentions.

| Panel | Pairs | Interpretation |
| --- | ---: | --- |
| original | 29 | Original P32 provisional proposals |
| direct | 46 | New proposals with a more direct correspondence |
| contextual | 17 | New, more interpretive proposals |
| new | 63 | Direct and contextual combined |
| all | 92 | Original and new combined |

The counts overlap. Each pair is a pair of token positions. Forms and passages can repeat. The 63 additions were proposed by AI in the P32 review kit from the passages, lemmas and glosses. All 92 need independent checking. Confidence tags are judgements. Rows drawn from TLA lack manuscript identifiers and the passage mapping remains provisional. Tanis is a parallel witness to the same decree. Only the Kôm el-Hisn Greek witness is scored.

Use a copy of review.csv and review.html for review without model scores. The HTML highlights the proposals, so a fully independent first reading should use only the source passages. Reconcile independent readers' alternatives and uncertain or multi-token cases before treating any new annotation as confirmed. Keep edited review copies outside the run directory. Never use the scores to choose which proposed answers to keep.

The separate evidence.html and word-probes.jsonl include predictions. In exposure.csv the pair_linked column indicates a normalised pair among the training links. Each word may have occurred elsewhere separately. The membership changes by arm, so these are descriptive slices. word-audit.json records training sections.

## P36 · Rosetta

Each of three folds holds out a contiguous block of the 46 parallel sections. Selected arms train on half of the remaining sections. Full uses all remaining sections. Source span boundaries and the matching target section are supplied. The model ranks every target window of one through eight tokens in that section, without seeing the target boundaries. The 302 complete reciprocal groups are contiguous in the strict filtered edition. The 112 one-to-one groups and 190 groups containing multiple tokens on at least one side are reported separately. The multi panel combines one-to-many, many-to-one and many-to-many.

The projection learns from normalised phrase pairs in training sections. Structure combines relative midpoint distance and log length ratio. The controls include equal scores, position alone, structure alone and shuffled training links with structure. Top-1 and top-3 require exact target positions and lengths. Token F1 measures overlap in token positions, averaged across tied first choices. The training count is a mean section count across folds. See phrase-audit.json for exact counts and phrase-predictions.jsonl for zero-based start and length. The equal-score control ties every window and omits the redundant list of leaders.

## Sources and reuse

The P32 review kit supplied canopus-additions.csv unchanged. Proposed annotations and adapted position tables follow [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Keep private review and predictions local. For the inherited edition checks and caveats see [Canopus](../pg_canopus_transfer/README.md) and [Rosetta](../pg_rosetta_research/README.md).

- [Digital Rosetta Stone Project, Hensel, Naether and Yousef, Ugarit edition](https://github.com/digitalRosettaStoneProject/Ugarit-XML-Files/tree/fa4c3961c27656b6177f594bd66024313beb6b27)
- [Vittmann, Schweitzer, AV Altägyptisches Wörterbuch and AV Wortschatz der ägyptischen Sprache, TLA Demotic v18 premium](https://huggingface.co/datasets/thesaurus-linguae-aegyptiae/tla-demotic-v18-premium)
- [I.PHI, Sommerschield, Assael et al., Packard Humanities Institute via GBaker](https://huggingface.co/datasets/GBaker/I.PHI)
- [Spiegelberg 1922, pp. 66–76](https://archive.org/details/derdemotischetex00spie)
