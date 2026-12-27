# P40 · Which catalogue fields help retrieve a translation?

For a Greek inscription, rank distinct English editorial translations from the held-out panel. Repeat independently in Italian. This tests recognition among supplied alternatives. It cannot establish a word-level correspondence, generate a new translation or determine where a symbol originated.

**Compare `combined` with `text_only` first.** Higher mean reciprocal rank (MRR) means the correct alternative tends to appear nearer the top. Compare `combined` with each `without_…` row to estimate the effect of withholding one field while retaining the other three. A field can help in one language and hurt in another.

## What enters the model

The verified [I.Sicily edition](https://doi.org/10.5281/zenodo.2556743) uses P16's extraction rules for visible Greek letters and normalised modern translations. Each selected arm samples a quarter of training groups before filtering for available translations. The full arm uses all eligible training groups. Both score every eligible validation query against the same distinct candidates in that language.

| Field | Evidence used | Evidence omitted |
| --- | --- | --- |
| Period | One 200-year bin containing the entire dated interval | Undated, invalid or cross-bin intervals |
| Locality | Normalised modern locality attached to the recorded place of origin | Repository, inventory numbers and free-text descriptions |
| Material | Controlled material category | Place names embedded in material descriptions |
| Document type | Broad editorial function from the TEI classification | Uncertain, multiple or inconsistent categories, title and explanatory text |

Each matching field contributes 0.25 to the similarity between two inscriptions. Missing or unseen fields contribute zero. Editorial classifications and dates can depend on prior readings, so this is an experiment in catalogue-assisted retrieval. Gains cannot establish that the underlying evidence sources are independent.

## Scoring and controls

Training groups supply Greek character 1–4-gram and modern-language word TF-IDF vocabularies and weights. A linear ridge model with unit regularisation maps Greek text and catalogue features into the target word space. Each candidate receives the dot product of that prediction with its TF-IDF vector. No candidate metadata or validation answer mapping enters the fit. The Greek text and categorical similarity matrices are combined before solving on the assigned device.

The `p16_text` control replays the earlier similarity vote. `metadata_only` removes the Greek text. `shuffled_metadata` moves whole training profiles between groups. `shuffled_pairs` permutes the training translation rows. These are single reproducible negative controls. `chance` ties every candidate. Every tie receives expected credit across the tied ranks, including for top-1 and top-3.

Inspect `translations-en.jsonl` or `translations-it.jsonl` for per-query ranks, metadata support, repeated translations and target vocabulary coverage. Join the zero-based answer and prediction indices to the matching `candidates-*.jsonl`. An unresolved first-place tie has no single best index. Multiple Greek inscriptions can share a normalised translation. Every query stays in the denominator, including those with no known target words.
