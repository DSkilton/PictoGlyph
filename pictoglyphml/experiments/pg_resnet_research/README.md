# PictoGlyph P132–P139 · ResNet-18 and context

The main question is whether extra image diversity helps recognition when the training budget stays fixed. The second question is whether a reader can improve its predictions by using the script, the preceding crop or a recorded property of an inscription. These are development comparisons. The reserved test sets stay out of the study.

## Launch once from the checkout

```bash
conda activate pictoglyph
bash tools/queue_resnet.sh run
```

The launcher defaults to `/srv/research/PictoGlyph/research` and `/mnt/e/ml/projects/gpu-queue`. Set `PICTOGLYPH_RESEARCH_ROOT` and `GPUQ` if these locations change. It requires the original queue and `post-submission/image-queue-p116-p131/batch.json`, the completed P123, P125 and P128 artefacts, the original Litterarum training archives if present in P123, and the ten P123 sequence sources. No new download or data export is needed.

The launcher checks the mount before writing, prints a private log path and detaches the preparation process. It runs CPU regression tests in temporary folders, checks the queue session, verifies the previous work, prepares P132 and submits 22 independent tickets to GPU 0. The tests use temporary data and a separate queue. A few examples show training output for small synthetic datasets. These are local checks. The launcher exits after submission. Check the ticket states before assuming the work is complete.

Keep WSL running, the computer awake and the drive attached. Allow space for the new pool, temporary maps, weights, readers and rotating optimiser checkpoints. For the December pool, allow around 15–20 GiB of additional space including room on the Windows drive holding the virtual disk. Larger reviewed additions require more. The experiments use the current checkout. Leave the branch and environment in place while the queue is active. A paused queue stays paused.

```bash
bash tools/queue_resnet.sh status
OUT139="$(bash tools/queue_resnet.sh results)"
cat "$OUT139/progress.json"
cat "$OUT139/pool/counts.json"
wslpath -w "$OUT139/index.html"
```

Open the printed path in Windows. Refresh the page to see later results. Use `bash tools/queue_resnet.sh status --verify` for a complete hash check including the saved readers and backbones. The ordinary status checks the plan, input receipts and individual result summaries. During initial preparation follow the log printed at launch.

## Schedule

| Phase | What runs | How to interpret it |
| --- | --- | --- |
| P132 | Reconcile the old pool, remove known review sheets and accept any newly reviewed archives | Check [intake](intake.md) and `pool/audit.json` for removals, additions, unresolved archives and Bullinger partitions |
| P133 | Compare supervised training, wider pretraining, repeated examples and four-pass pretraining | Start with `library_vs_matched` in `paired-gains.csv` and review the three seeds separately |
| P134 | Freeze each backbone and train a head per alphabet | The known-alphabet result gives the heads the true script and is diagnostic only |
| P135 | Compare hard, two-way soft and confidence-dependent routing | The predicted script can be wrong. Check both overall and equal-alphabet accuracy |
| P136 | Compare retrieval by class prototype and weighted combinations | Calibration fixes the method and weights before validation |
| P137 | Predict from genuine preceding Litterarum crops | Compare image alone, ordered and shuffled cues on clean and centre-masked pairs |
| P138 | Reuse ten streams of GRU and BiGRU predictions with counts and metadata | Compare each field, the combined fields and shuffled metadata. Read the parent-level uncertainty intervals |
| P139 | Save reusable image and gap readers plus a confidence filter | Check both the accuracy of accepted predictions and how often the reader abstains |

### What counts as a run?

The first tickets replay the P123 sequence models and the original full P128 ResNet-18. The latter gets the new routing and retrieval comparisons. Twenty additional image configurations follow.

| Recipe | Selected and full | Seed | Pretraining |
| --- | --- | --- | --- |
| labels | 6 | 119, 17, 42 | None. Reuse both seed-119 controls |
| library | 6 | 119, 17, 42 | One pass over the corresponding P132 pool |
| matched | 6 | 119, 17, 42 | Repeat the labelled training crops alone for exactly as many denoising exposures as library |
| deep | 2 | 119 | Four passes over the corresponding P132 pool |

At most 18 fresh backbone fits are needed. The four-pass comparison has one seed per training size. Treat it as exploratory. The paired one-pass comparison is the primary test of image diversity. It also changes the composition and order of the tiles. It cannot isolate a specific archive's contribution.

All image fits inherit the original supervised epoch count (normally 24), AdamW with initial learning rate 0.003, cosine decay for supervision and batch size 96 on the original GPU panels. P132 retains the P125 labelled prefix. Selected jobs use the exact earlier P123 gallery subsequence for training, including during denoising. They keep the same eligible inventory and Parquet extras as full jobs. All jobs keep calibration and validation fixed. Full means the eligible training data for each task. Some extra tiles carry no class label and only enter denoising. A candidate count from the QA audit is a different measurement.

The default keeps all prior archive holds. To add separately reviewed archives, supply the path of a separate supplementary CSV through `SCOPE132` using [these rules](intake.md). Keep it set for later status and prediction commands. Its checksum gives that study a separate output directory. Preserve the original scope file unchanged.

## Review and reuse

- `index.html` shows paired changes, per-alphabet accuracy, fixed and broken predictions, confidence coverage and gap results.
- `summary.csv` includes controls and diagnostics. `paired-gains.csv` compares like-for-like conditions by seed. `alphabet-gains.csv` breaks those changes down by alphabet for the backbone and the calibration choice. Gains are percentage points. The seed runs reuse the same validation questions.
- `models.csv` lists checkpoint paths and SHA-256 hashes. New backbones in `resnet-fits-p133` have training settings and a configuration fingerprint in the folder name. Reader folders in `resnet-readers-p139` include the source weight fingerprint. Keep the caches and original runs alongside the output.
- Each image job has a private `vision.pt`, `metrics.json`, `decisions.csv` and `alphabets.csv`. P138 writes `sequence.pt`, `metrics.json` and `scores.csv` and uses the frozen P123 weights. See [image methods](vision.md) and [sequence methods](sequence.md).

The two prediction commands run locally on CPU. For an image use one tightly cropped glyph. The default job is fixed in advance at full-library-s119. Use `--previous` only for a real preceding glyph from the same line. For gaps supply one to four inventory tokens on each side in reading order.

```bash
bash tools/queue_resnet.sh predict --image "$HOME/crop.png" --job full-legacy-s119
bash tools/queue_resnet.sh predict --image "$HOME/crop.png" --previous "$HOME/previous.png"
bash tools/queue_resnet.sh complete --corpus coptic --left ⲛ --right ⲉ
```

Image class labels and sequence tokens belong to different inventories. The commands keep the two tasks separate and never guess an equivalence. Missing-sign rankings cannot establish meaning or decipher a script.

## Recovery

Repeat `bash tools/queue_resnet.sh run` after an interruption. The same batch and review scope resolve to the same study. The launcher skips valid completed results and live tickets. Failed, cancelled or interrupted tickets get a new attempt with the earlier ID recorded. It checks progress before resuming model training. A mismatched receipt, input, environment or code version stops reuse. An incomplete intake resumes under `.intake/.building-p132`. If the process stopped between the last pool rename and signing the receipt, keep the unsigned staging folder for inspection and move it outside the study before retrying. No output is silently replaced.
