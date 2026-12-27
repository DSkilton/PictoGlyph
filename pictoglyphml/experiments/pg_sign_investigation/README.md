# PictoGlyph · Sign investigation · P59–P66

These development experiments test which patterns survive stronger controls. The launcher submits eight jobs to the existing gpuq worker. Each job runs selected-17, selected-42, selected-73 and full. A selected arm samples about a quarter of the eligible training groups. They can overlap. Full uses every eligible training group for the particular test. All four arms keep the same validation questions. No reserved test or private notebook is needed.

| Phase | Question | File inside the corresponding run folder |
| --- | --- | --- |
| [P59](robust.md) | Can we recover a missing sign after removing similar training objects? | `indus-guarded.json` and `linear-a-guarded.json` |
| [P60](robust.md) | Which signs tend to start, end or sit inside a run? | `*-roles.json` |
| [P61](segments.md) | Which strings recur on independent objects? | `*-segments.json` |
| [P62](aegean.md) | Do anonymous Linear A and B profiles recover catalogue pairs? | `p62-correspondence.json` and `p62-font-control.json` |
| [P63](aegean.md) | Do recorded quantities follow predictable signs, and which entries add up? | `p63-linear-a-arithmetic.json` and `p63-*-quantities.json` |
| [P64](#p64--predicting-recorded-context) | Which catalogue fields can sign sequences predict? | `*-attribution.json` |
| [P65](#p65--explaining-a-missing-sign) | Which clues favour or contradict each candidate? | `*-review.html` and `*-evidence.jsonl` |
| [P66](segments.md) | Which known structural distinctions can we recover with the answers hidden? | `*-blind.json` |

## Run on GPU 0

Use the CUDA environment and queue account from P51–P58. Leave this checkout on the same branch until the jobs finish. No earlier output flag is required. The launcher reads the pinned source caches directly. It checks the shared lock and session, submits the jobs and returns.

```bash
cd /mnt/e/ml/projects/pictoglyph
conda activate pictoglyph
export PICTOGLYPH_RESEARCH_ROOT=/srv/research/PictoGlyph/research
export GPUQ=/mnt/e/ml/projects/gpu-queue
export LAB=pictoglyphml/experiments/pg_sign_investigation
export OUT66="$PICTOGLYPH_RESEARCH_ROOT/post-submission/p59-p66-$(date +%Y%m%d-%H%M%S)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

mountpoint -q /srv/research &&
python -B -m unittest discover -s "$LAB/tests" -v &&
bash "$LAB/launch.sh" "$OUT66"
```

Record the printed output path. Keep its exact value for progress and retries. If you reopen the shell, restore the paths above and set OUT66 to the original path.

```bash
python -B "$GPUQ" status
python -B -m pictoglyphml.experiments.pg_sign_investigation status --output "$OUT66"
cat "$OUT66/aegean-indus.csv"
wslpath -w "$OUT66/index.html"
```

After an interruption, use `bash "$LAB/launch.sh" "$OUT66" --resume`. This checks source, code and plan hashes, verifies existing results and leaves queued, running and completed jobs alone. Changed inputs require a fresh output. To avoid any downloads with an already populated cache, add `--offline`. Jobs read only cached data. Keep the output directory private. A failed download or digest mismatch must be investigated before retrying. A status check regenerates the reports from verified results and never launches work.

The queue schedules all eight phases on the same worker. CUDA handles matrix and ranking work where implemented. Parsing, P61 string counting, resampling, some sparse comparisons and report writing run on CPU. Low GPU usage during these steps is expected.

## Inputs and outputs

The [P57 and P58 source rules](../pg_discovery_research/sources.md) apply to the sequence panels. The study reuses I.Sicily Greek and the local LiRE Latin pilot used in P34, plus Egyptian tomb texts, UD Coptic, SAAo, DĀMOS, SigLA and the existing Indus subset. Previously approved optional P57 files can supply extra sequence comparisons. Keep each source separate. Read `plan.json` for credits, hashes and group counts.

Additional downloads total about 1 MB. P63 uses [normalized Linear A entries](aegean.md) matched by shelfmark. P62 and P65 use Noto Sans Linear A and B with their SIL Open Font Licences. The additions go into `post-submission/discovery-cache-v1` after byte count and SHA-256 checks. No manual download or new release is required for the standard panels. No general training or redistribution permission follows from this run.

Open `index.html` or read `highlights.csv`. The smaller `aegean-indus.csv` focuses on Linear A and Indus. `intervals.csv` contains paired uncertainty for P59–P61. Each gain is the method score minus its control score on the same cases. `summary.csv` also shows selected standard deviation and full minus selected. `arms.csv` holds every measurement. A blocked row has insufficient data. An unpaired row cannot support a matched comparison. Completion means all 32 arms were saved, even if individual comparisons lack support.

### Public CPU replay

This uses a separate output and excludes the local Latin pilot and optional private sources. Use an environment with the existing PictoGlyph dependencies, including PyTorch and the Greek font files used in P51–P58. The public replay works without gpuq.

```bash
export CPU66="$PICTOGLYPH_RESEARCH_ROOT/post-submission/p59-p66-cpu-$(date +%Y%m%d-%H%M%S)"
python -B -u -m pictoglyphml.experiments.pg_sign_investigation public-check --research-root "$PICTOGLYPH_RESEARCH_ROOT" --output "$CPU66"
```

## P64 · Predicting recorded context

For each source, fit a vocabulary and inverse document frequencies on training objects only. Use individual signs and adjacent pairs within continuous runs. Rank categories by mean cosine similarity to their training objects. Compare with a class frequency prior and one fixed shuffle of training labels. Ties share credit. Objects with no known target are excluded before scoring. Unseen categories and unsupported folds score zero. Balanced accuracy gives equal weight to each represented category.

- Linear A and Linear B use agreed site, single archaeological period and object type. Ambiguous or conflicting records abstain.
- Greek and Latin use the catalogue region as the site field, a 200-year bin containing the complete date interval and a controlled material vocabulary. Missing or uncertain dates and intervals crossing a bin provide no period label.
- Indus has only a narrow motif comparison among agreed unicorn seal types I–V in this extract. It cannot answer a site or period question.
- For period and object type or material, the new-site test refits after excluding every training object from the query site or region. It needs at least two eligible held locations. These labels describe catalogue records. They do not establish where a sign originated.

## P65 · Explaining a missing sign

Each interior position is a separate query. Two neighbouring signs contribute smoothed forward and reverse transition scores relative to the training prior. Each available metadata field adds half the log ratio between a field-specific profile and that prior. Every training object contributes unit mass, with five prior observations for smoothing. Unknown values contribute zero. The combined ranking uses fixed weights. The report includes the prior, neighbours, metadata alone, their combination, one group-level metadata shuffle, one omission per field and visual comparisons where available.

Greek uses the P50 synthetic printing experiment. Linear A and B use Noto templates for training types, with a fixed one-pixel translation range, 10% random pixel retention and Gaussian noise on the query print. Unsupported glyphs add no visual score. Indus and Latin use no image evidence. Real inscription restoration requires independent photographs and a separate assessment.

In the review, open examples where metadata helped and where it hurt. The JSONL contains three candidates per query where available, their signed contributions, ties and examples of training objects with the same neighbours. The candidates are hypotheses. Counterexamples have the same neighbours around a different sign. Scores are not calibrated probabilities. A recurring formula can produce high accuracy without revealing sound, language or meaning.
