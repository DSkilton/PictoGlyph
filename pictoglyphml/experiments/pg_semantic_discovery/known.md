# P74 · Can anonymous neighbours recover a known relationship?

P74 compares distinct word forms. It asks whether two forms used in similar surroundings tend to share an independently supplied category. Scoring uses held-out documents from the same P57 development splits. No reserved test data is used. This is a check on distributional evidence only. It does not verify an arithmetic hypothesis, decode a word or transfer a Linear B value into Linear A.

## Linear B

The corpus is [DĀMOS](https://damos.hf.uio.no/) via the pinned pyaegean snapshot. The document cohort is inherited from P57, so tablets with no eligible syllabogram sequences there remain outside this study. P74 returns to the surviving documents to include logograms. It treats each simple transcribed group as one opaque token, replaces positive integers with a single placeholder, and breaks runs at unrecognised tokens and line endings. Editorial segmentation and normalisation are still visible through the resulting sequences.

The following small scoring key is an analyst grouping of conventional logograms. It uses the [Mnamon sign list](https://mnamon.sns.it/index.php?id=20&lang=en&page=Simboli), [Unicode Linear B ideograms](https://unicode.org/charts/nameslist/n_10080.html) and [T. G. Palaima on Mycenaean ideograms](https://sites.utexas.edu/scripts/wp-content/uploads/sites/3428/2020/08/2005-TGP-MycenaeanIdeogramsAndHowTheyAreUsed.pdf). These six broad categories are evaluation choices. They are neither indigenous classifications nor estimates of ancient pronunciations.

| Category | Exact transcription tokens |
| --- | --- |
| People | VIR, MUL |
| Livestock | BOS, OVIS, EQU, SUS, CAP |
| Grain | GRA, HORD |
| Liquids | VIN, OLE |
| Metals | AES, AUR |
| Textiles and fibre | LANA, TELA |

Only the listed forms actually present on held tablets enter the scoring panel. Training uses all accepted tokens regardless of this key. No case, string similarity or translation enters a profile.

## Cuneiform

The pinned SAAo 1 material is [royal correspondence](https://oracc.museum.upenn.edu/saao/aebp/Royalcorrespondence/index.html). This offers a different genre for semantic and grammatical controls. It does not constitute a corpus of accounts. The extractor checks the original ordered sign stream, uses complete Neo-Assyrian words composed of individually encoded signs, collapses adjacent copies of a reference and breaks at rejected words, gaps and line boundaries.

For each distinct held glyph sequence, score an exact shared [ORACC guide word or part of speech](https://build.oracc.org/doc/Help/Glossaries/Super-glossaries/Mapfiles/index.html) in separate panels. The key comes from the edition's `gw` and `pos` fields. Ignore missing and placeholder values. Exclude a form from a panel if its recorded non-placeholder labels disagree for that task. A shared guide word can reflect inflection or a broad gloss. Different guide words can overlap in meaning. The task measures agreement with these editorial categories.

## Reading the scores

Training alone defines the integer vocabulary and frequency of each left and right neighbour. Start and end markers include breaks caused by damaged or excluded material. A profile assigns half its mass to each direction. Pair similarity is the inner product of square-root profiles, computed on the worker device. Compare this against similarity in training frequency and the average of 39 seeded rearrangements within runs, preserving run lengths and token counts. None of the controls uses the answers to choose its weights.

Each distinct unordered pair of held forms contributes once. Pair AUC is the probability of ranking a matching pair above a contrasting pair. Ties earn half credit. If either pair contains an unseen form the comparison also earns half credit. A panel without supported pairs of both kinds or without training neighbours is blocked. Shared forms make pairs dependent, so the pair count is not an independent sample size.

Each `p74-*.json` records reference labels, coverage, the training inventory size, controls, unsupported pairs, high-scoring matches and counterexamples. Comparison coverage is the proportion of positive-versus-negative ranking decisions where both pairs have support. The supported-only AUC is a diagnostic because its effective panel changes as the training corpus grows. Use the fixed-denominator AUC for comparisons across arms. The small Linear B inventory and sparse cuneiform overlap limit generalisation.
