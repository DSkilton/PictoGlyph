# PictoGlyph · P67–P74

These experiments look for observable relationships in signs and quantities. The edition supplies boundaries and numerical interpretations. The researchers choose candidate rules. The program searches for recurring labels and compares predictions with controls. A proposed role is evidence for review. It cannot establish pronunciation, language, translation or cultural transmission.

| Phase | Development question | Evidence in each arm |
| --- | --- | --- |
| [P67](arithmetic.md) | Does a recurring label accompany an exact sum? Do subtotal and cross-face hypotheses agree? | `p67-linear-a-totals.json` |
| [P68](arithmetic.md) | Does subtraction leave a repeatedly labelled balance? | `p68-linear-a-balances.json` |
| [P69](measures.md) | Which labels predict fractions or neighbouring quantity pairs? | `p69-*.json` |
| [P70](measures.md) | Does fraction adjacency help identify possible item signs? | `p70-linear-a-logograms.json` |
| [P71](#p71--recurring-edges) | Which end strings recur across different bases? | `*-prefix*.json`, `*-suffix*.json` |
| [P72](#p72--headings-and-closings) | Can headings or opening signs predict the end? | `linear-a-headings.json`, `*-opening.json` |
| [P73](#p73--explaining-a-hidden-label) | Does combining text, quantities and archaeological metadata recover hidden labels? | `p73-linear-a-evidence.json` |
| [P74](known.md) | Can anonymous usage profiles recover known categories? | `p74-*.json` |

## Run all eight jobs on GPU 0

Use the existing WSL PictoGlyph environment, GPU queue, worker account and registered research lock. No previous output path or hand-edited dataset is required. The launcher verifies the inputs, checks the queue session and submits one job per phase. Keep the checkout on this branch until those jobs finish.

```bash
cd /mnt/e/ml/projects/pictoglyph
conda activate pictoglyph
export PICTOGLYPH_RESEARCH_ROOT=/srv/research/PictoGlyph/research
export GPUQ=/mnt/e/ml/projects/gpu-queue
export LAB=pictoglyphml/experiments/pg_semantic_discovery
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export OUT74="$PICTOGLYPH_RESEARCH_ROOT/post-submission/p67-p74-$(date +%Y%m%d-%H%M%S)"
echo "$OUT74"

mountpoint -q /srv/research &&
python -B "$GPUQ" status &&
python -B -m unittest discover -s "$LAB/tests" -v &&
bash "$LAB/launch.sh" "$OUT74"
```

Keep the exact printed path. In another shell, restore the environment and set OUT74 to that path. Do not generate a fresh timestamp to check an existing run.

```bash
python -B -m pictoglyphml.experiments.pg_semantic_discovery status --output "$OUT74"
cat "$OUT74/highlights.csv"
head -n 12 "$OUT74/progress.json"
wslpath -w "$OUT74/index.html"
```

The status command verifies saved files and rebuilds the report. A new run has no highlights until a matched comparison completes. To retry after an interruption use the same output and `bash "$LAB/launch.sh" "$OUT74" --resume`. Completed arms are verified. Existing queued or running jobs remain in place. Code, environment or input changes require a new run. The tests that exercise gpuq create a separate temporary queue.

gpuq assigns CUDA to all phases, including the batched controls and rankings. Parsing, exact arithmetic, generating controls, scoring and writing reports also use the CPU. The eight jobs do not require eight GPUs.

## Inputs and pairing

The five pinned files in `post-submission/discovery-cache-v1` are the [P57–P58 development sources](../pg_discovery_research/sources.md) for SigLA Linear A, DĀMOS Linear B, the partial CISI Indus digitisation and ORACC SAAo 1, plus [P63’s normalized GORILA entries](../pg_sign_investigation/aegean.md). SAAo 1 is correspondence. Linear B provides the known administrative comparison. Indus has no comparable accounting annotation here, so only P71–P72 examine its ordered runs. Corpus checks verify byte counts on download and SHA-256. The launcher retrieves any missing inputs automatically. Add `--offline` for a strict cache-only run. A digest mismatch stops the study. Keep adaptations and outputs local for noncommercial research. Full credits and checksums are in `plan.json`.

All four arms use the same development validation objects. The selected arms sample roughly 25% of training parents with seeds 17, 42 and 73. Samples may overlap. Full uses every eligible training parent for the panel. Parent group counts before task-specific filters are as follows.

| Corpus | Selected per sample | Full training | Validation |
| --- | ---: | ---: | ---: |
| Linear A | 84 | 334 | 84 |
| Linear B | 394 | 1,576 | 394 |
| Indus | 35 | 139 | 35 |
| SAAo 1 | 42 | 169 | 42 |

These are reused development objects. Earlier inspection of HT 88 and HT 122 informed some rules. Treat the results as exploratory even on validation. No reserved test set, library-wide image training, private submission or knowledge graph write is involved.

## Reading the results

Open `index.html` for train and validation evidence, counterexamples and individual studies. `candidates.csv` covers recurring arithmetic markers, fractional and component candidates, potential item signs and opening/closing formulas. `extensions.csv` shows observed two-sign groups inside longer forms. `highlights.csv` compares methods with matched controls. `summary.csv` reports means, sample standard deviations and differences. `arms.csv` includes every result and reason for insufficient data. `progress.json` and `jobs.json` record completion and queue tickets.

The launcher checks validation identity and sample counts before reporting matched gains. A sparse arm can be marked BLOCKED_DATA while the overall study completes. Review its full result separately. Discovery is conditional on transcription, object preservation, source coverage and our choice of rules. No threshold or category should be chosen using a missing or held answer.

## P71 · Recurring edges

Use intact syllabic groups in SigLA and the retained DĀMOS words. Indus runs have no assumed word boundaries or reading direction. Mask one or two leading or trailing signs, keeping at least two signs visible. Training counts each distinct parent, visible remainder and answer once. For each query remove all training rows with the identical visible remainder. Count answers with the same adjacent sign and add two pseudo-observations distributed by the remaining answer frequency. Compare with that frequency alone. An empty reference pool or unseen answer scores zero. Ties share credit.

A separate descriptive search finds complete two-sign groups on at least two training objects and records every longer held form starting or ending with such a group. The same string can recur by chance. This inspection is separate from the edge prediction experiment.

## P72 · Headings and closings

An eligible heading is an intact unnumbered row followed by at least three consecutive labelled integer entries on the same face. A damaged or incompatible row stops the list. Add votes from each unique heading label to predict the last entry’s label, with the same smoothing and frequency control as P71. The separate search for at least three initial ones keeps headings present on two or more training objects and explicitly records missing or conflicting totals. It cannot identify a debt. For Linear B words and Indus runs of length at least three the question is whether the opening predicts the last sign. Formulas require the same pair on two training objects.

## P73 · Explaining a hidden label

Hide the first label on one row at a time in the P67 runs of length two or more. Visible features include slot, length capped at six, adjacent labels, additional qualifiers, amount class and, when available, exact sum and difference flags. The recorded site and period come from agreed SigLA values. The findspot is scoped by site. Missing and unseen fields contribute zero.

Each training object contributes unit mass across its rows. For each clue, smooth its candidate counts with two prior observations. Start with the log training prior and add half the log ratio of each conditional probability to that prior. This is a fixed ranking heuristic. Correlated clues can amplify one another. Compare with layouts, separate evidence sources, omitted fields and metadata shuffled between training objects. No score is a calibrated translation probability.

The audit records the candidates through the top-three tie boundary and their signed contributions. The interval is a descriptive percentile bootstrap with 1,000 paired draws of validation objects weighted equally. A single recorded period cannot establish change through time.

## CPU replay

The same four development panels can be checked in a separate directory without submitting jobs.

```bash
export CPU74="$PICTOGLYPH_RESEARCH_ROOT/post-submission/p67-p74-cpu-$(date +%Y%m%d-%H%M%S)"
python -B -m pictoglyphml.experiments.pg_semantic_discovery public-check --output "$CPU74"
```
