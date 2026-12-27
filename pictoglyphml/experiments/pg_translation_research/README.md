# PictoGlyph translation studies · P35–P42

Eight jobs compare three selected training samples (seeds 17, 42 and 73) with the full eligible training pool for each task. Each comparison scores the same development cases. The studies use public text editions and annotations. No image collection, private notebook, production graph, or reserved test partition is used. Keep outputs local for non-commercial research.

## Run with gpuq in WSL

Use the existing PictoGlyph checkout on `research/translation-p35-p42`, which adds this directory to the P31–P34 commit. Keep that checkout on this branch until the queue finishes. Existing P31–P34 code and its environment checks remain unchanged.

```bash
cd /mnt/e/ml/projects/pictoglyph
conda activate pictoglyph
export PICTOGLYPH_RESEARCH_ROOT=/srv/research/PictoGlyph/research
export GPUQ=/mnt/e/ml/projects/gpu-queue
export LAB=pictoglyphml/experiments/pg_translation_research
export BASE="$PICTOGLYPH_RESEARCH_ROOT/post-submission"
export ROSETTA_OUT="$BASE/rosetta-20261226-115950"
export PG_ROSETTA_DATA="$ROSETTA_OUT"
export PG_CANOPUS_DATA="$BASE/canopus-source-v1"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export OUT42="$BASE/p35-p42-$(date +%Y%m%d-%H%M%S)"
echo "$OUT42"
mountpoint -q /srv/research &&
python -B -m unittest discover -s "$LAB/tests" -v &&
bash "$LAB/launch.sh" "$OUT42"
```

The optional offline test uses PG_ROSETTA_DATA and PG_CANOPUS_DATA. Only set them when both caches are populated. The launcher checks the CUDA build, the existing queue and its shared lock, and the four public sources. It can start the registered WSL worker if absent. It respects a paused queue. Each job requests GPU 0 at priority 50 with at least 2,048 MiB free. The worker checks its assigned UUID. No manual device override is needed.

- Rosetta uses `$ROSETTA_OUT/ugarit.zip` from the previous study. The strict XML edition is verified on every load.
- Canopus uses the pinned TLA and I.PHI inputs in `$BASE/canopus-source-v1`. I.Sicily reuses the pinned snapshot in `$BASE/contextual-cache`.
- The new [Ugarit Alignment Gold Standards](https://github.com/UgaritAlignment/Alignment-Gold-Standards/tree/71ecd92479ae7025a6d3a3b340edf14ffe148281) ZIP is about 646 KiB. The launcher verifies the three JSON members and caches the download in `contextual-cache`. Missing Canopus or I.Sicily caches can also be fetched. Use `--offline` if everything is already cached.
- The GPU worker reads verified caches offline. An existing file that fails verification stops the study. The launcher never overwrites an existing run.

### Check the same run

In a new terminal, restore the environment above and set OUT42 to the directory printed on first launch. Preserve that exact path for retries.

```bash
python -B -m pictoglyphml.experiments.pg_translation_research status --output "$OUT42"
cat "$OUT42/highlights.csv"
cat "$OUT42/paired-gains.csv"
wslpath -w "$OUT42/index.html"
```

If interrupted, run `bash "$LAB/launch.sh" "$OUT42" --resume`. The launcher checks the plan, code, source identities, package versions and completed files. It skips completed arms and queued or running jobs. A retry of a failed job retains the prior receipt. Changes to the data or code require a new output directory. To replay the entire study on a CPU, run `python -B -u -m pictoglyphml.experiments.pg_translation_research public-check --output "$OUT42-cpu"`. This explicit CPU action is independent of gpuq.

## What each phase tests

| Phase | Task | Main comparison |
| --- | --- | --- |
| P35 | Word offsets in supplied Canopus passage pairs | Spelling and position against position alone on 29 original and 63 new proposals |
| P36 | Exact Rosetta target spans with supplied source spans | Learned phrase and structure against position and length on 190 multi-token groups, with 112 single-token groups separate |
| P37 | Both directions between Ancient Greek and Latin, English and Brazilian Portuguese | Direct learned evidence plus position against position and shuffled pairings on 4,966 strict links |
| P38 | English and Portuguese via shared Greek positions | Direct, pivot and fused scores for 787 derived links |
| P39 | Transfer to a different document or genre | P31 royal replay and independent I.Sicily genre holdouts |
| P40 | Catalogue fields in translation retrieval | Text only, metadata only, combined, individual fields removed and shuffled controls |
| P41 | When to trust each source of evidence | Equal, learned constant and adaptive weights on Canopus words and I.Sicily translations |
| P42 | Correspondences from anonymous token recurrence | Six Rosetta directions, with position, frequency and rotated pair controls |

See [words and phrases](words.md), [multilingual and pivot alignment](polyglot.md) and [catalogue features](context.md) for extraction details, credits and licences. H and D are two Egyptian scripts. G represents Ancient Greek. A direction such as DG means Demotic to Greek. Reverse directions reuse the same evidence.

The Canopus word and royal passage tasks train on 23 or 46 parallel Rosetta sections. Three-fold Rosetta and multilingual tasks use half or all remaining sections or connected groups within each fold. I.Sicily samples one quarter or all training groups before filtering for available translations. No validation answer is used to learn weights. The Ugarit gold files supply evaluation labels and training examples in disjoint folds. The selected samples overlap. Their standard deviation is descriptive.

### P39 · Genre transfer

The royal task replays P31 on the same 40 proposed Canopus passage pairs. This is a reproducibility comparison. The two direct Egyptian–Greek genre rows remain blocked pending independently reviewed legal and funerary passages. The separate Greek–English transfer study uses I.Sicily. It restricts training to groups with a clear document type. For each genre it fits text-only models with all eligible genres, with the named genre excluded, and with a random sample matching the exclusion arm in numbers of pairs and group sizes. All 105 validation translations remain candidates. The funerary panel has 67 queries. Legal has only three and selected-42 lacks suitable legal training examples. That comparison stays blocked. No resampling fills the gap.

### P41 · What changed a decision?

The Canopus model receives relative position, linked subword scores, counts of known Rosetta word pairs and subword support from adjacent words. Scores are centred and scaled within each query. A small softmax model learns from the spread and top gaps of each signal, subword availability and exact pair support. During fitting, three internal section folds supply out-of-fold predictions for the weight learner. A multi-target loss credits the probability of any linked answer. The rotated control moves calibration targets by one candidate. Final base predictors use all training sections for that arm. Catalogue fields cannot distinguish words in a single decree. Canopus topics, glosses, categories and review tags are excluded from prediction.

Inspect `weights.jsonl` for each position, standardised candidate votes, weights and winners. The omission scores set one adaptive weight to zero with the other contributions held fixed. A weight measures a model choice, not causal importance. `paired-gains.csv` pairs original and new positions by passage, direction, source and target offset. Improved and declined count changes in top-1 credit, including ties. Net correct sums fractional changes.

For I.Sicily, a separate gate learns the text share from text length, whether the training data cover each catalogue field, the spread of each model's scores and the gap between its top two candidates. Three internal training-group folds calibrate the gate. The final comparison uses the same validation candidates as P40. The decision files record each query's two weights and ranks. P40 combines the features before fitting. P41 combines model outputs after fitting.

### P42 · What survives when the readings are hidden?

The model receives two streams of opaque word identifiers, boundaries and paired training sections. It compares binary section-occurrence vectors by cosine similarity. It never receives spellings, script names, translations or word links during fitting. The position arm uses relative offsets. The combined arm subtracts absolute relative distance from recurrence similarity. The rotated control moves whole training sections to incorrect partners. Unseen queries tie under recurrence and frequency. The combined score then relies on position alone. Editorial links are opened only for scoring. Report both occurrence-weighted and equal-section top-1. These results concern edited, segmented texts with known passage pairs. They cannot establish independent decipherment.

## Outputs

Open `index.html` for results and per-arm diagnostics. `highlights.csv` gives one fixed contrast per phase. `summary.csv` and `arms.csv` contain all comparisons. Full minus selected measures the training-size change. Full minus control measures the method difference. Accuracy and mean reciprocal rank are distinct. A blocked metric is unavailable. Always check `progress.json` for blocked and unpaired rows even when all 32 arms finished. Use a separate copy of the P35 review sheet for decisions. Changing a verified run file prevents a clean resume.
