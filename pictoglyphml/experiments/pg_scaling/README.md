# PictoGlyph P148–P151 · Attention width and expert evidence

Do extra heads help with the same neighbours and training data? This additive study uses the P141 gap reader, P123 counts and exactly the same validation questions. It leaves the earlier experiments, graph, checkpoints and plans unchanged. No new data sources enter the comparisons.

| Phase | Change | What it tests |
| --- | --- | --- |
| P148 | Width 128 with 32, 64 and 128 heads | Does dividing the existing representation more finely help? |
| P149 | Widths 256 and 512 with the same three head counts | Do the extra heads benefit from wider representations? |
| P150 | Paired differences for head count, width and both together | How much does the next doubling change accuracy, and how much training does it cost? |
| P151 | [Expert memory](../pg_expert_memory/README.md) and [source lookup](recall.md) | Which readers gain or lose on each stream? Which recorded contexts support rival candidates? |

## Pilot decision record

**Question.** Does doubling the head count beyond 32 justify the extra cost of wider embeddings? The selected and full runs used three streams, three seeds and 3,016 distinct validation gaps across 450 parents. Each training size evaluated the same objects. The CPU run used PyTorch 2.8.0+cpu and the P141 pilot record fingerprint `e2124ec8cff91063cca05746ca3aaca4bee7d70966f3aff6c92f66e355f5953a`.

| Full training | Count baseline | Best observed attention setting | First-choice accuracy | Difference from counts, with 95% interval |
| --- | ---: | --- | ---: | --- |
| Linear A | 13.42% | 256 wide, 128 heads | 7.72% | −5.70 pp [−8.92, −2.33] |
| Linear B | 55.45% | 256 wide, 128 heads | 56.70% | +1.25 pp [−0.20, +2.71] |
| Indus | 26.32% | 256 wide, 64 heads | 21.40% | −4.91 pp [−15.69, +4.76] |

**Evidence against a blanket upgrade.** For Linear B at width 256, 64 to 128 heads gained 0.39 points [−0.48, +1.24]. At 128 heads, increasing width from 256 to 512 cost 2.68 points [−3.87, −1.52]. Width 512 lowered first-choice scores on every full-training stream at every matching head count, yet it led on selected Linear B with 128 heads. Optimisation and sample size could both matter. These data cannot distinguish their effects.

**Decision.** Carry widths of 256 with 64 and 128 heads into the larger comparison. Keep counts and the current router. Test changes to the router with training-only calibration and new unseen parent groups before deployment. The 128-wide, 32-head CPU control matched all six earlier first-choice scores. Full Linear B top-three accuracy differed slightly, 66.74% here versus 66.77% in P141. The cause is unresolved. This pilot uses its own matched runs throughout.

## Run on the workstation

Keep the GPU queue worker running. Use your existing environment and caches. A switch from the published P140–P147 branch adds new files only. If your checkout contains other changes, first check that switching will leave the files used by the current worker intact. Keep the checkout available to queued jobs.

```bash
cd /mnt/e/ml/projects/pictoglyph &&
conda activate pictoglyph &&
mountpoint -q /srv/research &&
git fetch origin &&
git switch --no-overwrite-ignore research/attention-scaling-p148-p151 &&
bash tools/queue_scaling.sh run
```

The launcher checks the CPU tests and submits one job for each combination of selected or full training and seeds 17, 29 and 43. It uses the default core panel of ten streams. If your previous study used the extended LiRE panel, export PG_EXPERT_SCOPE=extended before all commands. Scope changes create separate studies. Preflight verifies the source fingerprint and checks the original plan when present.

* Existing P140–P147 plan in this scope — eight new fits per job. Once the source job has finished, the report reuses its width 128, 32-head control after checking its training recipe, panel and baseline. When a matching control is pending, the report defers it for that training arm until the next refresh. The predictors share no validation answers.
* No earlier plan — nine fits per job including the control. Runs use an isolated directory. Repeating the launcher keeps active or successful jobs and reuses complete matching fits on retry. A failed partial fit starts again.
* The standard WSL launcher stores new GPU weights, loss histories and fit receipts under /mnt/e/ml/models/PictoGlyph/p148-p151-core. The report, comparisons, job IDs and SQLite database live on the mounted research disk under /srv/research/PictoGlyph/research/post-submission/p148-p151-core. Override PICTOGLYPH_MODEL_ROOT before the first launch to use another dedicated model root. Paths are bound into the plan. The CPU pilot and non-WSL setups default to a fits folder under the study. Existing weights remain where they were.

```bash
bash tools/queue_scaling.sh status --verify &&
OUT151="$(bash tools/queue_scaling.sh results)" &&
wslpath -w "$OUT151/index.html" &&
wslpath -w "$OUT151/memory.html"
```

The first page shows each nine-cell comparison and the paired gains. The second lists experts, controls and mixture weights once a completed run has been imported. Each new GPU job adds its own results and matching earlier job to the memory automatically. The verification command also picks up any remaining earlier jobs and checks the weights. For a source example use the [recall command](recall.md).

## Interpreting the measurements

P141 uses a single masked query, up to four neighbours on each side, separate script inventories, a shared attention layer and a feed-forward block. Dividing width by head count gives 1–16 dimensions per head in this grid. At one dimension the head is especially restrictive. In the 128/32, 256/64 and 512/128 diagonal each head gets four dimensions. Extra heads never increase the number of neighbours.

All fits share the P141 data order, AdamW settings, batches of up to 512 and eight epochs. At a fixed width the same seed gives identical initial parameter tensors. When width doubles, the model gains parameters. Larger models may require different optimisation. The study holds the recipe fixed to isolate architecture changes at a fixed number of data passes.

* **summary.csv** contains first-choice, top-three and equally weighted parent accuracy as fractions. Unknown targets stay in the denominator. Ties share credit. Estimate gains in percentage points against counts. The parameter count covers all streams together. Training seconds are the median across seeds, including the optimiser and device transfer. CPU pilots shared the host with other fits. No timing comparison across machines is implied.
* **doublings.csv** gives each adjacent step by corpus and training arm. A positive value favours the larger setting. The uncertainty interval uses 1,000 paired bootstrap samples of whole validation parents after averaging seeds. The two endpoints compare those settings directly. The seed range is separate. Treat a small effect with a wide interval as uncertain. The same panels were used in earlier studies and these comparisons have no multiple-testing adjustment.
* **models.csv**, **seeds.csv** and each job's metrics track model locations, hashes, costs and scores. A reused control has no recorded training time. Peak bytes measure GPU allocations by the training process, excluding memory held by other processes.
* **evidence.sqlite3** and **memory.html** keep training scope and provenance. No measured validation gain feeds the live router. For a candidate change, write down the motivating comparison, opposing evidence, training-only calibration method, held-out groups, costs and decision. Require a new independent check before changing default routing.

## Reproduce the pilot

The CPU study uses Linear A, Linear B and Indus with the pinned P57/P58 sources. Add `--fetch` to the pilot command if those public archives are absent. With an existing P141 pilot the source and environment must match.

```bash
bash tools/queue_scaling.sh pilot &&
PG_EXPERT_SCOPE=pilot bash tools/queue_scaling.sh status --verify
```

[CPU summary](pilot.csv) · [Matched changes](pilot-doublings.csv) · [Runic benchmark proposal](runic-benchmark.md)
