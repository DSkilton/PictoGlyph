# PictoGlyph Image Lab · P116–P123

This study saves two sets of trained image models, separate optional sequence models and a local HTML reader. Open `result/index.html` in a browser with JavaScript enabled. The file includes weights, sign crops and source information. Keep local results and the original research data private.

## Run the study

Use the existing checkout and the PictoGlyph environment in WSL. Wait for jobs using this checkout before switching branches.

```bash
cd /mnt/e/ml/projects/pictoglyph
conda activate pictoglyph
git fetch origin &&
git switch --no-overwrite-ignore research/image-library-p116-p123 &&
git pull --ff-only

export PICTOGLYPH_RESEARCH_ROOT=/srv/research/PictoGlyph/research
export BASE="$PICTOGLYPH_RESEARCH_ROOT/post-submission"
export LIBRARY="$BASE/library-preparation-20261223-191658"
export KNOWLEDGE="$BASE/knowledge-20261228-144038"
export LAB=pictoglyphml/experiments/pg_image_library
export MOD=pictoglyphml.experiments.pg_image_library
export GPUQ=/mnt/e/ml/projects/gpu-queue
export OUT123="$BASE/p116-p123-$(date +%Y%m%d-%H%M%S)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "$OUT123"

python -B -c 'import yaml' || python -m pip install PyYAML
mountpoint -q /srv/research &&
CUDA_VISIBLE_DEVICES="" python -B -m unittest discover -s "$LAB/tests" -v &&
bash "$LAB/launch.sh" "$OUT123" --library "$LIBRARY" --graph "$KNOWLEDGE" --sequences --resnet18
```

The GPU queue owns CUDA and checks the shared lock. One ticket runs both training sizes, preserving a completed arm on restart. Explicitly requesting the larger ResNet-18 increases runtime. Omit `--resnet18` for the compact comparison alone. The first launch downloads only the SHA-256 pinned Omniglot background ZIP into `$BASE/images_background.zip` if absent. The reserved evaluation archive is never requested. For strictly offline work, supply `--offline --archive /absolute/path/to/images_background.zip`.

By default, local preflight also tries Devanagari, classical Hiragana and Corpus Litterarum. Read the printed exclusions or `plan.json`. Supply `--sources devanagari hiragana litterarum` to require all three, a shorter list to require a subset, or `--sources` alone for Omniglot only. Pin or approval failures exclude a source in automatic mode. A failed image digest after selection stops the run. Corpus Litterarum uses its annotated publisher training lines only. The companion test needs character positions. No new handwriting claims follow from an archive name or image QA alone.

`--sequences` requires the ten public P115 cached streams, including I.Sicily and Rosetta. This adds GRU and BiGRU experiments on ordered sign and word IDs. The sequence models use their own labels. An image class such as “character07” cannot enter a transcription without a verified mapping. Leave off the flag for an image-only run. The graph argument is optional.

## CPU inventory, recovery and embedding checks

Run this after submission. It uses the existing library index and can run independently. Budget disk I/O and RAM for inspecting the large archives. No old database, approval or source image is changed.

```bash
export AUDIT123="$OUT123-audit"
python -B -u -m "$MOD" audit --library "$LIBRARY" --output "$AUDIT123"
cat "$AUDIT123/intake.json"
```

Add `--skip-recovery` for an inventory and embedding audit without reopening flagged images. The [library notes](intake.md) explain the counts and resources. Training selections are made against the manifests in [local sources](additional.md). The older bulk vectors have their own provenance and permissions. The reader regenerates its gallery using the exact chosen encoder and training images in each arm. It carries no historical vector into training.

## Check progress, recover or use a trained model

```bash
python -B -m "$MOD" status --output "$OUT123"
python -B -m "$MOD.compare" "$OUT123"
cat "$OUT123/result/summary.csv"
cat "$OUT123/sequence/summary.csv"
wslpath -w "$OUT123/result/index.html"
```

Only request the sequence CSV for a sequence run. For interruption, keep the same value of `OUT123` and run `bash "$LAB/launch.sh" "$OUT123" --resume`. The saved settings and input pins are reused. Active tickets are left alone. A changed plan, source, code or receipt fails verification. A retry restarts an incomplete arm from its beginning. Do not change the checkout while the queue is working.

```bash
python -B -m "$MOD" predict --output "$OUT123" --image "$HOME/sign.png" --method residual
python -B -m "$MOD" predict --output "$OUT123" --image "$HOME/sign.png" --script greek
python -B -m "$MOD" complete --output "$OUT123" --corpus linear-a --left AB81 --right AB03
```

Use a single dark sign on white. The prediction includes nearest training examples with source identifiers. The browser shows representative images of the predicted classes. The CLI can also load the optional larger network with `--method resnet18`. With `complete`, omit `--right` for left-only GRU prediction. Include it for BiGRU gap filling. The Linear A example is a hypothetical frame. Unknown tokens are flagged.

## How to interpret the experiments

| Phase | Question | Evidence |
| --- | --- | --- |
| P116 | What is in each image collection? | Occurrences, unique candidates, overlap and quality totals |
| P117 | Which sources support this use? | Ledger and scope audit, automatic preflight of the supported labelled releases |
| P118 | Which flags could be recoverable? | Decode, contrast and size review candidates, retained separately |
| P119 | Can historical features be reused? | Exact profile audit and new train-only 128-dimensional galleries |
| P120 | How well does a shared visual encoder recognise signs? | Standard, denoising-pretrained and residual CNNs, plus pixel and embedding controls |
| P121 | How well can a specialist recognise a sign when its alphabet is supplied? | One trained linear classifier per collection on shared visual features |
| P122 | How much does automatically picking a specialist cost? | Hard, soft, adaptive and calibrated blends on identical questions |
| P123 | Does another image help? | Companions, shuffled companions, centre occlusion, lower-coverage predictions and training-only graph links |

The selected arm uses about one quarter of training groups, adding groups where necessary to cover the training vocabulary. For single-image groups it takes a stratified quarter per class with a minimum of one. Both arms share calibration and validation images. Full means every eligible training example from the sources in the plan. The source vocabulary stays separate, including distinct historical and modern labels. A predicted route may reflect collection style. Omniglot background suffixes 1–12, 13–16 and 17–20 define the three partitions. Exact cross-partition tile repeats are removed from the earlier partition with validation taking precedence. Independence of individual writers is unverified. Unseen validation classes remain misses.

The specialist-with-known-alphabet row uses extra information. The router can lose accuracy when the same drawn shape resembles classes in several alphabets. The blend combines two CNN outputs, embedding prototypes and soft routing using calibration log loss. An automatic choice among the original methods is made using calibration accuracy with equal weight per alphabet. The residual comparisons were added later and are kept separate, including in the browser dropdown. The larger network appears in the results and Python CLI.

P123 uses a companion from the same collection, selected without looking at the target class. That is an optimistic simulation for isolated images. The ordered subset uses the preceding annotated crop on its line and training transition counts. The companion's router prediction supports related collections through a fixed script mapping, with P99 names and language links for reference only. The shuffled control breaks the pairing. The median confidence threshold, companion weight and routing thresholds are selected using calibration data. No metadata establishes a symbol's meaning, date of origin or historical relationship. One training seed per arm, development validation only.

See [model details](model.md), [residual architectures](residual.md) and [sequence comparisons](sequence.md). `result/alphabets.csv` lists per-collection measures, `full/decisions.csv` and `selected/decisions.csv` preserve paired P123 changes. The two image folders also contain `model.pt`, `residual.pt`, optional `resnet18.pt`, training gallery arrays and provenance, a local graph and a validation sample. The separate `sequence/model.pt` contains the recurrent weights and vocabulary for both arms. Only load trusted models.

## CPU replay of public handwriting

```bash
python -B -m "$MOD" public-check --output "$BASE/image-public-$(date +%Y%m%d-%H%M%S)" --graph "$KNOWLEDGE" --sequences
```

Drop `--graph` and `--sequences` for Omniglot alone. For a fast integration check use `--panel four --epochs 1`. This changes the visual training run. The image loader reuses the [pinned Omniglot source and MIT notice](../pg_unified/handwriting.py). Research background includes [LeCun et al.](https://proceedingsoftheieee.ieee.org/gradient-based-learning-applied-to-document-recognition/), [He et al.](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html), [Vincent et al.](https://icml.cc/2008/papers/592.pdf), [Jacobs et al.](https://www.cs.toronto.edu/~hinton/absps/jjnh91.html) and [Cho et al.](https://aclanthology.org/D14-1179/). This is a custom development protocol using known classes, distinct from published one-shot benchmarks.
