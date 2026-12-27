# PictoGlyph · P75–P82 and the evidence graph

Can PictoGlyph challenge a proposed sign function and explain the result at object level? These eight follow-ups use the development material from P51–P74. Earlier inspection suggested several of the candidate rules. They remain exploratory even when a match occurs on a validation object.

| Study | Question | Main comparison |
| --- | --- | --- |
| [P75](ledger.md) | When does KU-RO give an exact sum? | All compatible preceding entries, narrower rules and permuted amounts |
| [P76](ledger.md) | Does KI-RO introduce a list ending in KU-RO? Do two subtotals reconcile with PO-TO-KU-RO? | Training frequency, heading forecast and a separate arithmetic audit |
| [P77](goods.md) | Can count distributions identify a category of goods? | Known Linear B roles, Linear A count ranges and shuffled amounts |
| [P78](goods.md) | Does the numerical pattern survive a change of transcription? | SigLA profiles against normalized GORILA positions with disputed mappings held out |
| [P79](patterns.md) | How unusual is P122–P385 in this Indus sample? | Object-level recurrence, length-matched controls and the strongest competing ending |
| [P80](patterns.md) | Can a recurring opening or other visible sign predict a closing sign? | Hide the final sign and remove exact copies of the visible stem from training |
| P81 | Which catalogue fields help recover a missing label or letter? | Training-only selection, individual fields, all fields, no metadata and a shuffled control |
| [P82](benchmark.md) | Do words used in similar contexts share known annotations? | Blind Coptic and Egyptian comparisons against frequency and shuffled controls |

## Queue the selected and full runs together

Use the CUDA-enabled environment and the existing gpuq session with the shared PictoGlyph lock. Finish earlier jobs that use this checkout before changing branches. Stay on this branch until all eight jobs finish. No previous output directory or live knowledge graph is required.

```bash
cd /mnt/e/ml/projects/pictoglyph
conda activate pictoglyph
export PICTOGLYPH_RESEARCH_ROOT=/srv/research/PictoGlyph/research
export GPUQ=/mnt/e/ml/projects/gpu-queue
export LAB=pictoglyphml/experiments/pg_hypothesis_research
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export OUT82="$PICTOGLYPH_RESEARCH_ROOT/post-submission/p75-p82-$(date +%Y%m%d-%H%M%S)"
echo "$OUT82"

mountpoint -q /srv/research &&
python -B "$GPUQ" status &&
python -B -m unittest discover -s "$LAB/tests" -v &&
bash "$LAB/launch.sh" "$OUT82"
```

One job per phase targets GPU 0. Each job runs selected-17, selected-42, selected-73 and full. The minimum free memory is 2,048 MiB for P75–P80 and 4,096 MiB for P81–P82. Tensor operations run on CUDA. Parsing, exact fractions, parts of the controls and graph construction use the CPU. A low utilisation reading during these steps is expected.

```bash
python -B -m pictoglyphml.experiments.pg_hypothesis_research status --output "$OUT82"
cat "$OUT82/highlights.csv"
head -n 12 "$OUT82/progress.json"
wslpath -w "$OUT82/index.html"
```

Wait for 32 verified runs and eight SUCCEEDED jobs. To recover from an interruption, restore the original environment and exact output path, then use `bash "$LAB/launch.sh" "$OUT82" --resume`. It checks input identities, code and saved file hashes, leaves active tickets alone and retries failed, interrupted or cancelled jobs. A different code version or input requires a fresh output. Never rename an active study.

## Development sources

Setup reuses the [P57–P58 sources](../pg_discovery_research/sources.md), [Aegean quantities](../pg_sign_investigation/aegean.md) and [I.Sicily snapshot](../pg_contextual_research/isicily.py). The launcher downloads missing pinned files into `post-submission/discovery-cache-v1` and `post-submission/contextual-cache`. Add `--offline` to require an existing cache. A failed digest check stops setup. Workers use the verified cache offline. The plan records source credits, digests and panel identities. Use the local results for noncommercial research and retain the source terms.

| Source | Selected groups per sample | Full training groups | Fixed validation groups |
| --- | ---: | ---: | ---: |
| SigLA Linear A | 84 | 334 | 84 |
| DĀMOS Linear B | 394 | 1,576 | 394 |
| Partial CISI Indus digitisation | 35 | 139 | 35 |
| I.Sicily Greek | 494 | 1,975 | 489 |
| UD Coptic Scriptorium | 13 | 51 | 8 |
| Ancient Egyptian Sentences, tomb texts | 144 | 574 | 143 |

These counts precede the study-specific eligibility checks. Normalized GORILA entries use the corresponding Linear A parents. Different transcriptions or faces of the same tablet cannot supply independent replication. Selected samples use roughly a quarter of training groups and can overlap. Full uses all eligible training groups. Validation objects stay fixed. The reserved test, private submissions and wider image library are excluded.

## P81 · Selecting metadata

The Linear A task hides the first label of a numbered entry, using the layout, visible neighbours, qualifier and numerical clues from [P73](../pg_semantic_discovery/evidence.py). It considers site, period and findspot. The I.Sicily task hides one Greek letter at a time and uses its adjacent letters inside the same retained sequence, position and capped length. It considers site, period and controlled material. Dates must fall within one 200-year bin. Missing or unseen values contribute zero. The two tasks have separate vocabularies and answer different questions.

Three folds of training objects compare all eight subsets of the three fields. Each object carries equal weight. The first best subset wins, with smaller subsets tried first. The selected model refits on the entire current training sample. The control independently repeats selection after permuting metadata profiles among training parents. The validation answers enter only scoring. Unknown targets receive zero and ties divide credit. `p81-*.json` records the folds, field choices, scores by object, unsupported counts and 95% percentile intervals from 1,000 paired resamples of validation objects. An association may reflect different scribes, archives or genres. A findspot can be local to a single site.

## Reading the evidence graph

Open `index.html` locally. Choose a run and phase, or search for KU-RO, HT 122 or m058. Select a branch to filter observations. Select an object to inspect its metadata, alternatives and other claims that reuse it. A training example can suggest a pattern. Only validation objects contribute to the assessment. Each parent counts once per claim within a run. A parent with both support and a challenge counts as mixed. Repeated appearances in the four runs never become four independent witnesses.

- `evidence-graph.json` stores typed nodes and directed edges. Follow a subject to a claim, then inspect incoming observations, their alternatives, parent objects, metadata and source audit files. Each audit node has its SHA-256. The graph records the plan digest.
- `hypotheses.csv` contains the validation object counts for each claim and run. The assessment is descriptive. It does not estimate the probability that a translation is correct.
- `observations.csv` contains each example, its split, alternative explanation, object IDs and source file with a zero-based index. The explorer shows one-based observation numbers. Some panels provide selected examples. Use the phase audits for the complete scoring population.
- `arms.csv` shows individual runs. `summary.csv` preserves blocked and unpaired comparisons. `highlights.csv` includes only complete paired contrasts with an identical evaluation panel and control. A verified run can report insufficient data. For example, P76 requires two eligible training tablets and two validation tablets.
- `progress.json` records job provenance and graph counts. `jobs.json` keeps the queue receipts. The graph remains local to this study and leaves the shared knowledge graph unchanged.

For a separate CPU verification with the same public panels, use a fresh path. This mode never contacts the queue.

```bash
CPU82="$PICTOGLYPH_RESEARCH_ROOT/post-submission/p75-p82-cpu-$(date +%Y%m%d-%H%M%S)"
python -B -m pictoglyphml.experiments.pg_hypothesis_research public-check --output "$CPU82"
```
