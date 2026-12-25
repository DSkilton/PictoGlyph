# PictoGlyph P19–P26

These are local development experiments. Their question is whether sequence, catalogue, graph and visual evidence make different useful corrections. There are separate scoreboards for reading a letter, ranking a translation cue, comparing sign profiles and identifying a damaged image. Scores from different tasks are never averaged.

## Run both budgets in WSL

Use the existing pictoglyph environment, the P11–P18 worktree's dependencies and the existing GPU Queue installation. No new data download or pip install is needed for the completed December run. From this checkout's root run

```bash
conda activate pictoglyph
export BASE=/srv/research/PictoGlyph/research/post-submission
export PRIOR="$BASE/integrated-20261225-125348"
export OUT="$BASE/fusion-$(date +%Y%m%d-%H%M%S)"
export GPUQ=/mnt/e/ml/projects/gpu-queue
export LAB=pictoglyphml/experiments/pg_evidence_fusion
mountpoint -q /srv/research &&
python -B -m unittest discover -s "$LAB/tests" -v &&
(cd "$GPUQ" && python -B -m gpuq.session ensure --mount /srv/research) &&
bash "$LAB/launch.sh" "$OUT" "$PRIOR" "$GPUQ"
```

Queue 0.3.0's ensure command reuses the session or starts it if needed. Starting a worker may admit other waiting jobs. With an older online session you can use `python -B -m gpuq.session status` in its directory instead of ensure. Use the same account and GPUQ_HOME that passed your CUDA check. Keep WSL running. The launcher returns after dispatch.

The text job runs with nohup on the CPU. Its progress and any traceback are in text.log. P21 runs as one foreground child of gpuq, at priority 50 on physical device 0, requesting 2048 MiB free in addition to the queue reserve. GPU Queue manages the registered eligible-embeddings.lock and assigns CUDA_VISIBLE_DEVICES. The child checks its assignment and performs a CUDA calculation before fitting. The session retains its pause setting. Prior runs, checkpoints and queue ordering are unchanged.

```bash
tail -n 18 "$OUT/text.log"
python -B "$GPUQ" show "$(cat "$OUT/images.job")"
for arm in text images; do
    if [[ -f "$OUT/$arm/summary.csv" ]]; then
        cat "$OUT/$arm/summary.csv"
        wslpath -w "$OUT/$arm/index.html"
    fi
done
```

The submission prints the GPU log path. The queue dashboard can also show and reprioritise the job. Check that each report says FINISHED. A missing image report can mean the job is still waiting. A FAILED run has an error in summary.json or the log. A BLOCKED_DATA comparison lacks eligible evidence in at least one arm. See runs.csv for individual results and reasons.

### Independent runs and recovery

The following alternative runs the public text studies alone. It can populate a new cache with hash-verified I.Sicily and ORBIS files through the existing adapters. Use --offline to require local copies.

```bash
python -B -u -m pictoglyphml.experiments.pg_evidence_fusion text --sources sicily --cache "$BASE/contextual-cache" --output "$BASE/public-fusion-$(date +%Y%m%d-%H%M%S)"
```

Request a CPU pause between arms with `touch "$OUT/text/PAUSE"`. After the process reports PAUSED and exits, remove that file and resume. The process checks its run settings and all previously written task files. It redoes an interrupted arm.

```bash
rm -f "$OUT/text/PAUSE"
python -B -u -m pictoglyphml.experiments.pg_evidence_fusion text --offline --integrated "$PRIOR" --output "$OUT/text" --resume
```

If the CPU has started but submission failed before queuing, correct the queue session or lock and submit only the image job. Identical output paths give the same queue key. For a confirmed failed or cancelled job, use a new image output such as "$OUT/images-retry" in the command and subsequent monitoring. P21 is short and commits one verified task across all banks. The CPU path for images is explicitly available via the images subcommand with --device cpu and a separate output.

```bash
python -B -m pictoglyphml.experiments.pg_evidence_fusion.submit --queue "$GPUQ" --integrated "$PRIOR" --output "$OUT/images"
```

## Data and interpretation

Selected is the average of three overlapping draws of 25% of the training groups with selection seeds 17, 42 and 73. Full uses all eligible training groups in that release once. Each comparison uses the same validation cases. The evaluation seed stays 17. These are exploratory development comparisons. The approved LiRE pilot is the extent of the Latin release here. The separate 7.56 million image inventory and pending CATMuS manuscripts are excluded. No reserved test is evaluated.

* **P19** replays sequence, catalogue and graph predictions. A 200-year period is available only if the whole date interval fits one bin. Region uses the edition locality or LiRE region. Material uses the recorded value. Count both directions of change. Shapley effects on correctness split the catalogue improvement over all orders of the three fields. A second decomposition includes the sign co-occurrence graph. These effects describe a decision rule. They cannot establish historical causality.
* **P20** pools seven class distributions. Its softmax gate learns from out-of-fold training groups using visible pair frequency, margin, field availability and expert disagreement. Training minimises negative log likelihood with regularisation. Means of the weights describe voting behaviour. Each alternative's score is the sum of weighted expert probabilities. The oracle counts cases where any expert is correct, a diagnostic upper bound for choosing a single first vote with hindsight. Unsupported signs remain misses in validation.
* **P21** uses the verified saved P18 Hiragana class IDs and a confidence switch. The frozen CNN and NCA 8→16 are unchanged. Only the catalogue and retrieval bank varies with training budget. Known synthetic damage shape, agreement and the confidence switch drive softmax voting. There are constant, agreement-only, shape-only, majority and frozen controls. Each manuscript is held out across all five shapes and all three seeds while fitting on the other validation manuscripts. This exploratory cross-validation is a separate use of the development data. Raw logits were unavailable. Repeated settings are correlated. Each image contributes 15 decisions.
* **P22** blends retrieval cue scores from neighbour-repaired and still-gapped editions with weights 75% and 25%. The intact text is a reference only. This ratio was explored previously on this validation set. Macro AUC measures how well the scores rank six English word families in recorded translations. It cannot verify meanings or produce a translation.
* **P23** selects logistic or retrieval predictions separately for each cue by paired comparisons inside training folds. Fewer than three informative folds fall back to retrieval. The 95% intervals use paired validation group resampling.
* **P24** compares local and time-matched training profiles against recent profiles alone. All recent training dates must lie within the 150 years preceding a query. I.Sicily uses the nearest distinct site. LiRE uses the same catalogue region. These tests assume place and time are supplied.
* **P25** compares sign profiles using training-only name links or modelled ORBIS coastal routes against distance-matched controls, with names removed from scored profiles. The route model is a historical proxy around 200 CE. LiRE has no verified crosswalk. Unmatched cases contribute zero gain. Read the common-support columns as well as the overall results. The set of usable link types may still vary. Similarity alone cannot establish trade, transmission or shared origin.
* **P26** compares the learned top three with the neighbours' top three. A disagreement or score below 0.5 marks a reading for review. Scores are uncalibrated. The examples in the Greek report are chosen after scoring to illustrate both corrections and regressions.

Each job has a local index.html, summary.csv with raw metric values and differences, runs.csv with per-arm support, and summary.json with controls and attribution. The text task folders contain groups.jsonl for source credits and readings.jsonl for decision traces. Switch mask bits in ascending order are period, region, material and graph. The three candidate contribution arrays follow P26.contribution_order. For Greek there are also cue-scores.csv, historical-links.jsonl and place-time.jsonl. The images/hiragana subdirectory contains image-gates.csv and image-coefficients.csv. Coefficients operate on vote logits and are not causal effects.

I.Sicily editions are credited to the University of Oxford and individual editors, CC BY 4.0, DOI 10.5281/zenodo.2556743. The pipeline extracts normalised text, metadata and masked examples. ORBIS v2 is credited to Stanford and Elijah Meeks. See the pinned snapshots, licence files and source URLs in the existing adapters, local cache and summary.json. LiRE and the Hiragana development outputs stay local.
