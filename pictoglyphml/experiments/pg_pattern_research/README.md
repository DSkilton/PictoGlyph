# PictoGlyph · P91–P98

Can the system find recurring anonymous sign sequences, test what predicts them and reuse earlier knowledge without forgetting it?

Start with **pair** for P91 and P98 alone. Choose **all** to include the six follow-up studies and the P97 reusable models. Each phase runs selected-17, selected-42, selected-73 and full with a common validation set. The selected samples overlap and do not supply independent confirmations.

## Run in WSL

Use the PictoGlyph checkout on the pattern discovery branch. Keep this branch and environment active while jobs are running. The workers check code, source and configuration hashes. The CPU preflight ranks training sequences in all four arms and writes the frozen lists into the plan before submitting jobs. The GPU queue assigns one worker per phase. Preparation, exact counting and parts of the statistical analysis use CPU even on a CUDA worker.

```bash
cd /mnt/e/ml/projects/pictoglyph
conda activate pictoglyph
export PICTOGLYPH_RESEARCH_ROOT=/srv/research/PictoGlyph/research
export GPUQ=/mnt/e/ml/projects/gpu-queue
export LAB=pictoglyphml/experiments/pg_pattern_research
export BASE="$PICTOGLYPH_RESEARCH_ROOT/post-submission"
export OUT98="$BASE/p91-p98-$(date +%Y%m%d-%H%M%S)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "$OUT98"

mountpoint -q /srv/research &&
python -B "$GPUQ" status &&
python -B -m unittest discover -s "$LAB/tests" -v &&
bash "$LAB/launch.sh" "$OUT98" --scope all
```

For only two jobs change the last option to `--scope pair`. A fresh study needs a fresh directory. Keep the original OUT98 path to check or resume a run. The default without an option is pair on a fresh run. Resume reads the scope from the plan.

```bash
python -B -m pictoglyphml.experiments.pg_pattern_research status --output "$OUT98"
cat "$OUT98/highlights.csv"
wslpath -w "$OUT98/index.html"
```

Paste the Windows path into File Explorer. A completed study has eight or 32 verified results and a successful receipt for each requested phase. Check `progress.json` and `summary.csv` for blocked comparisons. An independent replication needs a separate panel even when all workers have finished. To continue an interrupted study, run `bash "$LAB/launch.sh" "$OUT98" --resume`. This checks recorded jobs and all saved files before retrying failed work.

For a separate CPU run on the public sources, with the same scope options, use a fresh destination. This command does not submit GPU jobs.

```bash
python -B -m pictoglyphml.experiments.pg_pattern_research public-check \
  --output "$BASE/p91-p98-cpu-$(date +%Y%m%d-%H%M%S)" --scope all
```

## What is frozen

The existing cache under `post-submission/discovery-cache-v1` supplies pinned SigLA and normalised GORILA data. P96 also checks the existing DAMOS Linear B and CISI Indus snapshots. The preparer fetches missing pinned files unless given `--offline`. Source credits and hashes are in the plan. No image library, unreviewed supplement or reserved test enters these studies.

| Study | What to inspect |
|---|---|
| P91 | `p91-search.json` lists every observed training sequence and its witnesses. `p91.json` records recurrence of the frozen candidates and displays catalogue labels after scoring. |
| [P92 and P94](context.md) | Check editorial boundary profiles, matched comparisons, field coverage, shuffles, missing metadata, site and hand transfer. |
| [P93](substitution.md) | Test whether similar neighbours help predict hidden signs. Shared contexts alone do not justify merging signs. |
| [P95](quantity.md) | Inspect the precise amounts, missing inputs, misses and shuffles. A marker and a subtotal may coincide by chance. |
| [P96](challenge.md) | Compare independently fitted Linear B, Linear A and Indus patterns after screening formula families. |
| [P97](memory.md) | Compare the earlier model, fresh fit, adaptation, retrieval and pooled training. Keep the earlier and later evaluations separate. |
| [P98](replication.md) | Track opportunities and recurrence. The external test stays blocked without a reviewed, disjoint collection. The link gives the panel schema and one-off scoring command. |

P91 considers every contiguous sequence of two to five signs inside a single intact run. One parent supplies one vote per sequence, even with repeated occurrences. Each of 999 shuffles permutes each run separately and supplies every length at once. The ranking statistic is observed parent count minus mean shuffled count. Keep the top eight ranks per length, including ties, among candidates with a positive excess and at least two supporting parents. Earlier examples such as KU-RO were already known to the researchers. The search does not receive a preferred list.

For each training shuffle the comparison is the highest centred count across all lengths, including sequences only seen under permutation. Evaluation compares the largest excess across the entire frozen shortlist. For each trial the centring mean uses all other trials. The corrected one-sided p value includes the observed draw and cannot be smaller than 0.001. These comparisons are within an arm and search family. They do not adjust for all PictoGlyph studies. Recurring formulae can produce a strong signal without identifying a word, sound or meaning.

## Reuse the models

After P97, try a masked-sign query. Enter the immediate left and right catalogue IDs in one intact Linear A run. It reads the saved models and checks the original training index and source identities. It does not fit or update model weights.

```bash
python -B -m pictoglyphml.experiments.pg_pattern_research recall \
  --output "$OUT98" --left AB81 --right AB6
```

Each prediction lists all tied top IDs for that method. Each witness lists run index, central position and observed sign from the first site's training evidence. Zero-based indices refer to the segmented runs. The command abstains when neither neighbour belongs to the training vocabulary. It is for exploration only. Never use its answers as additional independent labels. Keep all files in the original directory so that the plan, training identities and checksums remain verifiable.

A suitable next decision rule is to keep a frozen specialist per domain, then test retrieval and pooled candidates on both earlier and later panels before promoting changes. Keep a research index of failed and successful claims separate from the training-only example bank. The P97 models are small sign-context predictors, separate from PictoGlyph image classifiers and restoration models.

## Update the offline atlas

After the study finishes, rebuild from verified graphs. This creates a new file without overwriting previous snapshots.

```bash
export ATLAS98="$BASE/atlas-$(date +%Y%m%d-%H%M%S).html"
python -B -m pictoglyphml.experiments.pg_evidence_atlas \
  --root "$PICTOGLYPH_RESEARCH_ROOT" --discover --output "$ATLAS98" &&
wslpath -w "$ATLAS98"
```

Search for KU-RO and inspect the subtotal hypothesis. An exact label bridge records the same catalogue spelling only. A linked arithmetic check may use a different panel or transcription. Repeated witnesses across studies cannot be counted as new evidence.
