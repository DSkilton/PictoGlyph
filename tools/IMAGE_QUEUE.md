# PictoGlyph · Queue the P115–P131 comparisons

Use the existing WSL checkout, CUDA-enabled pictoglyph environment and configured GPU queue. Use the same checkout until the queue drains. The script defaults to the December research drive, library preparation, P99 graph and P107–P114 study. It requires NumPy, Pillow, PyTorch, PyArrow and PyYAML.

## Prepare and inspect

```bash
cd /mnt/e/ml/projects/pictoglyph
conda activate pictoglyph
bash tools/queue_images.sh prepare
```

This runs temporary CPU tests and prints the paths for the batch. No GPU jobs are submitted. The script searches for existing jobs and matching study plans under the research root. It creates a private scope CSV only if required. Leave unresolved sources on HOLD. See [the source decisions and coverage rules](../pictoglyphml/experiments/pg_full_library/README.md). Only use the next command if you have permission to train and score the included sources locally.

For a different installation set `PICTOGLYPH_RESEARCH_ROOT`, `GPUQ`, `LIBRARY`, `KNOWLEDGE` and `OUT114` before the first preparation. To adopt specific existing runs supply the original `OUT115`, `OUT123`, `OUT131`, `AUDIT123` and `SCOPE131` as applicable. A previous explicit local approval needs its original scope path. The launcher will not search for private approvals to widen coverage automatically.

## Launch

```bash
bash tools/queue_images.sh run --local-academic
```

The launcher runs in the background and follows its log. Ctrl+C stops the display. Keep WSL and the drive available. The same run command can be used after a restart. The launcher checks the registered GPU lock and the session worker. It leaves a paused queue paused. Each suite runs its own tests before submitting work. A new batch can use up to seven GPU tickets.

| Ticket | Work |
| --- | --- |
| P115 | Joint and specialist rankers, soft and hard routing on the standard ten streams |
| P123 | P116–P123 selected and full labelled fits, CNN and specialist routing, compact residual, ResNet-18, token GRU and BiGRU |
| P126 | CNN pretraining on every retained image, supervised training and routing |
| P127 | Compact residual network |
| P128 | ResNet-18 |
| P129 | GRU over image rows |
| P130 | BiGRU over image rows |

P124 and P125 check sources and prepare one common image pool before submitting the last five tickets. Each architecture gets one denoising pass over the entire eligible pool and 24 supervised epochs on the labelled training partition. Token sequences and image rows have different inputs and training objectives. P131 compares the five architectures, including controls, and records predictions on the retained images. Accuracy is measured only where independent validation labels exist. The separate CPU audit reports coverage, recovery and vectors. It can take time to scan the archives.

## Check the run

```bash
bash tools/queue_images.sh status
BATCH=/srv/research/PictoGlyph/research/post-submission/image-queue-p116-p131
cat "$BATCH/batch.json"
head -n 30 "$BATCH/models.csv"
wslpath -w "$BATCH/models"
```

The original experiment outputs and receipts stay in place. The catalogue refreshes as jobs change state and on status. It lists saved components, so multiple entries can refer to different keys in the same PyTorch checkpoint. Shared and specialist heads may be stored in one bundle. A model folder name includes the phase, architecture, scope, supervised training count, epochs, denoising passes, seed, optimiser, initial learning rate, supervised batch size and the first 12 digits of the checkpoint SHA-256. Each folder contains the following files.

* `model.json` records the settings, full hashes, checkpoint key, worker and reuse evidence.
* `weights.pt`, `metrics.json`, `plan.json` and `receipt.json` are relative links to the verified originals. Keep the original folders. Treat the links as read-only and use WSL to follow them.
* `models.csv` in the batch directory lists the real weights path, supervised and pretraining counts, score where available, and whether a baseline was imported. Use each study's report for comparisons within the same task and panel.

## Reuse and recovery

The batch directory stores one persistent set of paths. A fresh timestamp alone does not request retraining. The launcher keeps queued and running tickets, checks saved study settings, source fingerprints and receipts, and retries failed, cancelled or interrupted tickets with a new attempt. A missing or corrupt receipt for an already published model stops that stage. Resolve the problem using the saved paths and logs. Do not rename study folders or delete their plans. The model catalogue can be regenerated from them.

For newly queued P126–P128 workers the pre-fit check compares the P123 full labelled run with the new pool. It checks model configuration, seed, source hashes, environment, alphabet and class order, gallery membership and training labels. Exact matches reuse the CNN scratch, compact residual and ResNet-18 weights. Calibration and scoring still run against the new panels. The library-pretrained versions remain separate fits. Keep P123 ahead of these three tickets if you reorder the queue. If a ticket reaches the worker before its expected P123 model exists, it stops to prevent a second baseline fit. Relaunch after P123 succeeds.

Existing tickets and standalone launchers keep their original behaviour. The check covers the specified study plans and three equivalent controls. It does not automatically merge arbitrary historical or partially overlapping experiments. A partially completed P123 arm may need to be repeated if it never published its receipt. P131 resumes its own pretraining windows, supervised epochs and scoring chunks.

See [P115](../pictoglyphml/experiments/pg_unified/README.md), [P116–P123](../pictoglyphml/experiments/pg_image_library/README.md) and [P124–P131](../pictoglyphml/experiments/pg_full_library/README.md) for individual protocols, optional settings, and the limits of each score.
