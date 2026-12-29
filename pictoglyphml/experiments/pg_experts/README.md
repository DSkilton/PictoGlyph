# P140–P147 · Choosing evidence for a missing sign

Given the script or corpus and visible signs on both sides of a gap, which reader should PictoGlyph trust? This study compares a shared reader, script specialists and evidence from earlier occurrences. It also tests expert routing on real cropped images in a [separate experiment](visual.md).

## What the CPU pilot found

Each entry is first-choice accuracy on the same validation gaps after training on the full eligible training partition. Neural results average seeds 17, 29 and 43. These are development comparisons, with no reserved test data.

| Stream | Gaps | Two-sided counts | Soft, statistical inputs | Soft, all seven inputs |
| --- | ---: | ---: | ---: | ---: |
| Linear A | 708 | 13.42% | 14.55% | 14.83% |
| Linear B | 2,213 | 55.45% | 51.78% | 55.20% |
| Indus | 95 | 26.32% | 36.84% | 32.98% |

On Linear B, going from 4 to 32 heads at width 128 raised the attention model from 47.31% to 54.33%. Counts still scored higher. On Indus, the statistical soft gate improved 11 answers and lost one across only 30 validation objects. Its gain of 10.53 percentage points has a paired parent bootstrap interval of +3.37 to +19.76 points. The statistical ablation was added after the first selected run. These comparisons are exploratory, use previously studied development objects and have no correction for multiple comparisons. Recovering a recorded sign gives no direct evidence for its meaning.

* [Pilot results](pilot.csv) contain both training sizes and 34 methods per stream. Accuracy columns are proportions. Gains, bootstrap limits and seed standard deviations use percentage points. Improved and declined are mean numbers of gaps with a change in credit against counts.
* [Ten-stream control results](ten-stream-controls.csv) report percentages. Here the gates have only the three statistical inputs. They are calibrated jointly over ten streams, so the coefficients may differ from those in the pilot. This check is independent of GPU training.

## Run on the research workstation

Start in the repository root with the PictoGlyph Python environment active, the research volume mounted and the GPU queue worker online. The defaults are /srv/research/PictoGlyph/research and /mnt/e/ml/projects/gpu-queue. Override PICTOGLYPH_RESEARCH_ROOT or GPUQ if needed.

```bash
mountpoint -q /srv/research &&
bash tools/queue_experts.sh all
```

The launcher runs CPU tests, submits six sequence jobs to GPU 0, then runs the three paired image evaluations in the foreground on CPU. Image evaluation uses the selected and full P139 library readers for seeds 119, 17 and 42. It needs their original labels, readers and receipts. The matched controls are independent. If you only have the sequence data, use `run` instead of `all`. Use `images` to do the image evaluations separately. The two tasks have different inputs and validation cases.

```bash
bash tools/queue_experts.sh status --verify
OUT147="$(bash tools/queue_experts.sh results)"
cat "$OUT147/summary.csv"
wslpath -w "$OUT147/index.html"
```

The default core study reuses the verified P123 caches for Linear A, Linear B, Indus, Coptic, cuneiform, Egyptian tomb texts, I.Sicily Greek and three Rosetta versions (hieroglyphic, Demotic and Greek). A sample is an internal sign or word in an ordered sequence. No extra downloads are needed with those caches in place. To also include LiRE, export PG_EXPERT_SCOPE=extended for the launch and all later commands. This creates a different study because the source loader removes shared records.

Keep this checkout and environment unchanged while GPU jobs run. Repeating the launch checks completed results and existing job IDs. Failed or cancelled jobs can retry, reusing verified individual fits. An interrupted fit starts again. A different input fingerprint, code or environment cannot silently replace an existing study. Keep the output directories under the same private research root.

Each job is one training size and seed. With ten streams, it schedules 19 final shared fits, 10 final specialist fits and 13 inner calibration fits. Across the six jobs that gives 252 neural fits before reuse. The report updates after each job. Check the seed count before drawing conclusions. The models.csv file maps each fit to its parameter count, directory and weights checksum. The seeds.csv and usage.csv files show individual scores and average routing weights.

## Ask the saved reader

After full-s17 finishes, try this illustrative gap. Enter tokens in reading order, using the chosen corpus's own identifiers.

```bash
bash tools/queue_experts.sh complete --corpus linear-a --left AB81 --right AB37 --mode soft
```

The reader returns ranked candidates with contributions from each expert. Optional inputs are `--site`, `--period`, `--object_type`, `--motif` and `--job`. A route can be equal, static, soft, hard or top2. Prefix it with stat- to omit all neural inputs. The scores describe the reader's choices within a training vocabulary. Different scripts have different inventories.

## What changes in each comparison

| Phase | Question | Design |
| --- | --- | --- |
| P140 | How strong are simple controls? | Training frequency, two-sided counts and a bidirectional GRU. |
| P141 | Do more heads help at a fixed width? | Compare 4, 8, 16 and 32 heads independently at widths 64 and 128. Each attends from the missing position to the visible context. |
| P142 | What does sharing keys and values change? | At width 64 with 8 query heads, test two key/value groups and one shared key/value group. Also test rotary position encoding and RMS normalisation separately and together. |
| P143 | Does compressing context help? | Project to one quarter of the width before reconstructing keys and values, with and without the rotary and RMS pair. |
| P144 | Which internal feed-forward blocks should contribute? | One shared and four routed experts. Compare soft weights, a hard choice with a straight-through gradient and a normalised top-two choice. |
| P145 | Does a script benefit from sharing? | Compare a width 64, 8-head specialist per stream against the same shared architecture with stream-specific embeddings and output layers. |
| P146 | Which predictions should be combined? | Mix two-sided counts, a training adjacency graph and metadata-adjusted counts. Repeat with BiGRU, shared 8-head attention, the internal top-two model and the matching specialist. |
| P147 | Which image evidence should be trusted? | Reuse the frozen image readers and fit decision gates on calibration images. See [image methods and commands](visual.md). |

These are small bidirectional experiments inspired by transformer designs. They use randomly initialised local weights. P143 tests a low-rank projection and does not implement a generative attention cache. The expert choices are evaluated for accuracy. Computing all outputs before choosing a subset does not demonstrate a speed-up.

## How the comparisons stay paired

* The selected arm keeps a fixed hash sample of roughly a quarter of the training parents. The full arm uses all eligible training parents. Both answer the same validation questions over up to four neighbours on each side without crossing a gap or run boundary. Unseen answers receive zero credit. Tied answers share credit.
* For each arm, about 20% of usable training parents calibrate the gates. Rosetta sections stay together across versions. Inner predictors see the remaining training parents. The decision gates then freeze and the final predictors fit on the entire training arm. Neural training uses AdamW, learning rate 0.003, batches up to 512 and eight epochs.
* The graph scores the path from the left sign through a candidate to the right sign using training occurrences. It does not import the entire reference graph. The metadata reader adjusts counts by supported site, period, object type and motif evidence. It can repeat the count vote when fields are absent.
* The static gate learns one set of weights. The soft gate also sees confidence, margin and agreement per gap. Hard and top-two restrict its choices. The equal mixture provides a fixed control. Weights describe model behaviour and cannot establish historical relationships.
* The report averages credit across seeds before resampling whole validation parents 1,000 times. Intervals describe variation across parents within a stream. The equal-parent metric gives each object with usable gaps the same weight.

## Reproduce the CPU comparisons

The pilot runs locally on CPU and uses the pinned P57/P58 caches. Add `--fetch` to the pilot command to retrieve missing public archives. The ten-stream control script uses the existing core caches and needs a fresh CSV path.

```bash
bash tools/queue_experts.sh pilot
PG_EXPERT_SCOPE=pilot bash tools/queue_experts.sh status --verify
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m tools.check_expert_controls --output "$HOME/pg147-statistics.csv"
```

The aggregate files above use pilot input digest `e2124ec8cff91063cca05746ca3aaca4bee7d70966f3aff6c92f66e355f5953a` and core digest `dd3bd26d43964791a8d2c9436490ddf0d59e60c8097a27ae0b9b1522713334a8`. Raw data and trained weights stay in the research directory.
