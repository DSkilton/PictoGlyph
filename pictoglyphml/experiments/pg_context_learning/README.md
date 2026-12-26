# PictoGlyph · P31–P34

Four development experiments ask how much a model can infer from a text, an image and the catalogue information available to a reader. The launcher submits four jobs through your existing GPU Queue session. Each job runs selected-17, selected-42, selected-73 and full, in that order. All learned models use PyTorch on the assigned GPU. Source verification, decoding, controls and reports also use the CPU.

## Run on WSL

Use the PictoGlyph checkout and its existing CUDA-enabled Python 3.11 environment. The queue interface follows GPU Queue 0.3. It needs the existing queue database and the registered PictoGlyph lock. You can leave the queue paused or move these four jobs in its dashboard. An offline session is started with the research mount check. No new database or second worker is created.

```bash
cd /mnt/e/ml/projects/pictoglyph
conda activate pictoglyph
export PICTOGLYPH_RESEARCH_ROOT=/srv/research/PictoGlyph/research
export GPUQ=/mnt/e/ml/projects/gpu-queue
export LAB=pictoglyphml/experiments/pg_context_learning
export OUT="$PICTOGLYPH_RESEARCH_ROOT/post-submission/p31-p34-$(date +%Y%m%d-%H%M%S)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mountpoint -q /srv/research &&
python -B -m unittest discover -s "$LAB/tests" -v &&
bash "$LAB/launch.sh" "$OUT"
```

The test suite uses small CPU fixtures and a temporary queue database. Only the last command submits live GPU jobs. Let gpuq set CUDA_VISIBLE_DEVICES. Each worker checks its job ID, assigned UUID, visible device and a CUDA calculation. The queue owns the shared lock. P33 requests 4 GiB free VRAM, the other jobs 2 GiB each. Jobs target device 0 with priority 50.

Keep the checkout on this branch until the jobs finish. The plan records package versions, code digests and data identities. Source changes cause an explicit stop. The launcher returns after submission. Refresh the local report to see updates.

```bash
python -B -m pictoglyphml.experiments.pg_context_learning status --output "$OUT"
wslpath -w "$OUT/index.html"
```

Status prints each job and its log path. After a failure, inspect the log and fix the underlying problem. Reuse the exact output path printed at launch, including in a fresh shell. The following command verifies completed arms, leaves queued and running jobs alone, and resubmits failed, interrupted or cancelled phases. A partial arm starts again. A changed input, environment or damaged completed file requires investigation before starting a fresh run.

```bash
bash "$LAB/launch.sh" "$OUT" --resume
```

## Data configuration

All paths are relative to PICTOGLYPH_RESEARCH_ROOT. The prior runs already populated these locations. No new dataset account or manual download is required for the supported tasks. Use `--offline` to forbid network access. Resume and workers are always offline.

| Input | Source and verification |
| --- | --- |
| Rosetta | `post-submission/rosetta-20261226-115950` or ROSETTA_OUT. A completed P27–P30 summary and its Ugarit and Berlin editions are checked against the pinned revisions. |
| Canopus | `post-submission/canopus-source-v1`. Reuses the TLA Demotic and I.PHI Greek files. If missing, fetches about 30 MiB from the earlier pinned publisher train exports. The probe and passage tables come from pg_canopus_transfer. |
| I.Sicily | `post-submission/contextual-cache`. Reuses or fetches the pinned archive of about 24 MiB. The loader verifies the XML inventory, licensing and revision, then groups related Greek editions. |
| LiRE | `releases/lire-pilot-v1-approved/{sequences.jsonl,approval.json,review.json}`. The release and its review must match the earlier approved pilot. |
| Hiragana | `releases/hiragana-v1-approved/manifest.csv`, `releases/hiragana-v1-candidate` and `annotations/hiragana-context/context-approved.csv`. Both manifests and each used crop are checked. |
| Simulation | Matplotlib's bundled DejaVu Serif and Sans. Font digests are recorded. The stimuli are damaged modern print. |

Both private releases are prerequisites for the GPU run. Use a separate directory for the optional public CPU check. It only includes the first three corpora and the simulation. It does not enqueue work or estimate the GPU runtime.

```bash
python -B -m pictoglyphml.experiments.pg_context_learning public-check --output "${OUT}-public-check" --offline
```

All results are for private, local non-commercial research. No reserved test images or sequences are evaluated. The broad library, CATMuS, notebook, submissions and production graph are outside this study. It writes only to the run directory, the public caches when needed and the existing gpuq state.

## How to read the experiments

The three selected samples can overlap. Their SD describes sampling variability. The full run uses all eligible **training** examples in the named release. The evaluation cases are held fixed. Each method has its own controls. Differences between selected and full measure training scale. Differences between methods within an arm measure the consequence of changing evidence or model. Repeated use of these development cases makes the findings exploratory.

| Phase | Training | What is held out |
| --- | --- | --- |
| P31 | 23 or 46 paired Rosetta sections, without the editors’ word links | The same 40 provisional Canopus passage pairs, ranked in both directions |
| P32 | Same Rosetta draws with editorial links. Separately 494 or 1,975 I.Sicily training groups | 29 proposed word links per direction within supplied passages and 793 Greek editorial spans |
| P33 | 8 or 33 Hiragana manuscripts. Separately 494 or 1,975 I.Sicily groups | 33,064 real isolated crops and a separate experiment on 18,089 synthetic interior Greek letters |
| P34 | 25% or all training groups in each of I.Sicily Greek and the approved LiRE pilot, using available labels | Groups with recorded dates or places in the respective validation splits |

Grouped draws use the P11–P18 deterministic sampling rule. The number of images and usable annotations varies by group. A reserved test set is never added to the full training data.

### P31 · Neural alignment between languages

Two bias-free networks learn 32-dimensional representations of paired passages from training-only word counts and inverse document frequencies. Training uses symmetric contrastive loss at temperature 0.1 for 80 epochs. DG is Demotic Egyptian to Ancient Greek and GD is the reverse. Compare neural cosine with a deranged training control, chance, a fitted length ratio and the earlier lexical model. Compare neural_length with combined, which uses lexical evidence plus the length score. The low-overlap diagnostic excludes queries sharing four consecutive tokens with Rosetta and keeps all 40 candidates. Uniform tie credit applies at rank boundaries.

The related decrees share formulae. Canopus uses the same proposed pairings and Kôm el-Hisn Greek witness as the earlier comparison. The passage boundaries and links need specialist verification. See [the transfer study](../pg_canopus_transfer/README.md) for the sources, attribution notes, normalisation, assumptions and limitations.

### P32 · How do written forms relate to words?

Paired projections of character unigrams, bigrams and trigrams learn from aligned Rosetta forms. Compare within-passage word ranking against position, lexical and direct link evidence and a shuffled alignment. Targets, categories, editorial glosses and topics are withheld during prediction. Abstentions count as misses. Training exposure is reported separately for the query and target. These are edited word forms, with passage and query boundaries provided.

The additional sign panel uses the 14 Berlin hieroglyphic lines. Each distinct adjacent pair on a line is one query. Gaps and line breaks interrupt pairs. The model holds out the query line and the line seven positions away as a comparison. It removes all training lines sharing any Ugarit section with either window. The selected draws use half the remaining lines, rounded down. Full uses all remaining lines. It ranks Demotic and Greek forms separately by Jaccard overlap of their training line sets with the sign pair. A shuffled-window control preserves word frequencies. The frequency control predicts a common word even for unseen pairs. Unsupported co-occurrence predictions score zero. Ties share credit. The score averages across lines equally. Any word in the associated sections counts as a hit, so common words can score highly. Check equal_line_window_minus_foil, which subtracts the hit rate for the other held window. This diagnostic measures broad co-occurrence and cannot identify a translation for a sign. Inspect `sign-windows.jsonl` for tied suggestions, held sections and training lines.

Separately, Greek editorial labels support prediction of personal names, roles, places, organisations and numbers from the spelling of a supplied span. Compare balanced accuracy as well as top-1. A category with very few examples is unstable. Physical objects and actions are explicitly BLOCKED_DATA. A noun or verb tag alone would be insufficient evidence for either meaning. The study does not establish automatic segmentation or translation.

### P33 · What changed the decision?

The image classifier and context features learn together over six epochs. Evidence is additive in the scores before softmax. The held-out archive stores the log prior, image, neighbour and individual metadata votes for each combined top-three candidate. The report compares the same learned model with fields removed, metadata shuffled across groups and evidence sources used alone. Compare combined with image on Hiragana, and with image_neighbours on simulated Greek. Check the counts of known fields and the number of correct answers lost as well as gained.

Hiragana uses real isolated 32 × 32 crops. Their order is unknown. Greek uses a different typeface for validation, conceals 90% of pixels at random and adds Gaussian noise. Each query sees only its two immediate neighbours within one visible run. This tests controlled recognition with a known context. It is not restoration of damaged archaeological photographs. The period field prefers an unambiguous 200-year bin and otherwise uses a reviewed period when present. Unknown context has zero weight. Labels absent from training remain in the denominator.

### P34 · When and where?

A joint network predicts dates and recorded locations from text trigrams and shorter sequences, optionally adding broad material classes. Free-text material descriptions can contain place names and are discarded after mapping. Date and place targets never enter the feature vectors. Controls include a training prior, material alone, text alone, shuffled material and shuffled training targets. The date loss uses interval midpoints and the report includes distance to the recorded interval, distance to its midpoint and the fraction inside. Lower error is better. Intervals with an ambiguous year-zero endpoint are omitted.

The location is the catalogue locality for I.Sicily and the province for LiRE. Unseen locations score zero. Read balanced accuracy alongside overall accuracy because a few sites may dominate. Catalogue labels may themselves reflect inscription content. A good prediction for an inscription cannot establish where or when a symbol originated.

## Files to inspect

- `index.html` and `summary.csv` show selected means, sample SD, full results and paired differences. Scores are fractions, signed differences or year errors. Mismatched evaluation identities suppress the comparison.
- `arms.csv` retains training counts, unsupported cases, coverage and per-draw metrics. `plan.json`, `jobs.json` and `progress.json` identify sources, jobs and completed arms.
- In each P31 folder, `passages.csv` records the leading choices and rank intervals. P32 contains `word-probes.jsonl`, `word-support.json`, `role-support.json` and `role-predictions.jsonl`.
- The P32 and P33 folders include `evidence.html` for the word choices and examples of changed predictions. P33 archives can be read with NumPy using `allow_pickle=False`. The P34 JSONL files contain per-group predictions.

Credit the [Digital Rosetta Stone Project](../pg_rosetta_research/README.md), TLA and I.PHI contributors identified in the transfer study, I.Sicily at the University of Oxford and the edition editors, LiRE, and Zeng, Chau & Atkins with NIJL and CODH for the labelled manuscript material. Keep the original source terms and acknowledgements with any permitted derivatives. No dataset, model weights or local results are bundled here.
