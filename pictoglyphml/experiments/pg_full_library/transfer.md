# What the full-library image study measures

The main question is whether seeing more handwriting or inscriptions *without reading labels* helps a model recognise labelled signs later. A library tile contributes a reconstruction target even when the original has no sign identifier. A separate full labelled cohort supplies the classes. The comparison keeps its calibration and validation images unchanged.

| Architecture | Visual evidence presented to the classifier |
| --- | --- |
| `cnn` | Three convolutional layers and a 128-value embedding |
| `residual` | A compact network with three skip-connected blocks |
| `resnet18` | Four stages of two residual blocks, with a 3 × 3 grayscale stem adapted for small tiles |
| `gru` | A sequence of 24 image rows, read top to bottom |
| `bigru` | The same image rows processed in both vertical directions |

The two recurrent networks encode rows of ink. They receive neither a line transcription nor a sequence of neighbouring signs. All models predict an alphabet and a local sign class. An alphabet identifies a source collection here. The system can assign a high score to an unfamiliar image even if its script or class is missing from the labelled cohort.

## Pretraining and transfer

The worker opens the prepared, approved training pool as a memory-mapped array of 576 bytes per image. A seeded permutation sets the order of contiguous windows of up to 131,072 rows. A second seeded permutation shuffles rows inside each window. The final partial window and every short batch participate. Each pass visits every accepted tile exactly once. The sampler stores only the window order and one window's row order. A full window contains 72 MiB of pixel values. The labelled development panels and CNN gallery still need separate host memory.

On each visit an 8 × 8 random mask hides each 3 × 3 patch with probability 0.25. Gaussian noise with standard deviation 0.075 is added to the corrupted input, which is clipped to the interval from zero to one. The encoder feeds a temporary linear decoder. The loss is squared reconstruction error with triple weight on masked pixels. The decoder is discarded after pretraining.

The classifier then learns all supported sign and source-alphabet classes from the full labelled training partition. It uses the same augmentation, source weighting, auxiliary alphabet loss, AdamW optimiser and cosine schedule as the corresponding image study. The input order, random augmentations and labelled epochs start from a common seed for each comparison. A control with `passes=0` skips the library stage and receives the same supervised training. A library pass adds compute, and the study does not separate the effect of extra examples from the effect of that extra compute. Training is from scratch and uses no external weights.

## Reading the scores

The primary reading of each run is `metrics.shared`. It measures the joint classifier directly after supervised training. Compare this row at equal epochs, seed, training set and validation set. For CNN the `scratch` control is fitted in the same run. The four other architectures use separate zero-pass runs. Compare differences within each architecture before comparing absolute values across models.

- `n_unlabelled` counts available library tiles. `exposures` counts their total presentations during pretraining. A zero-pass run has zero exposures even when given the complete pool.
- `top1` and `top3` weight all validation examples equally. `equal_script_top1` gives each alphabet equal weight. `by_script` gives the individual counts and scores. The saved alphabet order and token lists determine class order and tie resolution. Unseen classes remain misses.
- Each single-classifier run selects a softmax temperature using the supported calibration examples. Validation labels affect only reported outcomes and the panel identity check.
- CNN also evaluates the [image study methods](../pg_image_library/model.md), including raw pixel prototypes, feature prototypes, specialist heads, hard and soft routing, adaptive routing and a calibrated mixture. Here the transferred encoder always supplies the gallery, router and specialists. The `scratch` comparator can still contribute to the mixture or be selected for deployment. `chosen` gives the best method on calibration by equal-alphabet accuracy. It may differ from the primary method. The `known` diagnostic receives the true source alphabet and is excluded from deployment and library scoring.
- For CNN, `fixed` and `broken` compare each prediction on the same validation image with `scratch`. The net difference divided by the validation count and multiplied by 100 gives `gain_pp`.

Scoring the pool itself provides ranked candidates for inspection. Pretrained models have already seen these images during reconstruction. Scores on such images cannot establish recognition accuracy. Only the independent labelled development panel supplies the reported recognition scores.

## Recovery and output

Each architecture and pass setting needs a separate private recovery folder bound to its verified source plan. The caller checks the original pool content, permissions, parent-object boundaries and source checksums. The transfer routine additionally checks the labelled panels' identities and rejects a calibration or validation tile found in the first library pass. This catches exact byte duplicates after preprocessing.

The worker writes alternating `state-0.pt` and `state-1.pt` snapshots and atomically switches `progress.json` after the new snapshot is complete. A snapshot stores the cursor, network, optimiser, applicable decoder or schedule, and PyTorch RNG states. Resume verifies the snapshot checksum, cursor, model settings and labelled panel digest. The cursor covers completed pretraining windows or completed supervised epochs. After interruption the current incomplete window or epoch can be repeated from its saved starting state. The primary model's supervised epochs are checkpointed. The CNN scratch comparison, gallery construction, calibration and scoring can run again if interrupted. CUDA kernels can introduce small numerical differences between runs.

The final arm directory contains `metrics.json` and `model.pt`. CNN also stores `gallery.npy` and `gallery_labels.npy`, ordered by training alphabet and row. Use verified local checkpoints only. For small batches of flattened unsigned 8-bit images with bright ink, the Python interface is

```python
from pictoglyphml.experiments.pg_full_library import transfer

direct = transfer.infer(stage, tiles, method="shared")
deployed = transfer.infer(stage, tiles, method="chosen")
```

Both matrices use columns ordered by the saved `order`, then each alphabet's `tokens`. For a large pool, `transfer.score_pool(stage, pool, device)` yields consecutive batches. Each method maps to a pair of vectors containing the highest-ranked class index and its score. It does not materialise the full pool-by-class probability matrix. The same calibration and class order apply as in single-batch inference.
