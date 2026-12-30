# Frozen image baselines

Use this CPU experiment for #29–31. All models predict the release's `label` on the same validation rows. Only training labels enter fitting. The runner leaves the training queue, database and reserved test images alone.

## What does accuracy measure?

For a different question, see the [interpretation pilot](MEANING.md). It ranks possible meanings, readings and other attributes of each occurrence and reports a separate score for each field.

Each validation image contributes one correct answer when the prediction equals its `label`. The optional `label_kind` column describes that field and must be consistent across the development split. The runner records the target in `metrics.json` under `target`. The paired forest receives date, location, material and route as inputs. Its accuracy counts correct labels only.

| Release | Meaning of `label` |
| --- | --- |
| Synthetic check | Vertical bar (`shape-0`), horizontal bar (`shape-1`) or cross (`shape-2`) |
| Omniglot | Character identity within a script |
| Archaeological cohort | Reviewed symbol ID supplied for that occurrence |

To see which metadata accompanies a symbol, use [the association lookup](ARCHAEOLOGICAL_COHORT.md#look-up-a-symbol). It shows the evidence separately for each occurrence and its shared observation, with counts of distinct artefacts.

## Recorded handwriting check

The [Omniglot background set](https://github.com/brendenlake/omniglot) by Lake, Salakhutdinov and Tenenbaum supplied 1,620 training and 540 validation images. The target was character identity across 135 script-specific classes in Latin, Greek, Cyrillic and Hiragana. Each character had 12 training examples and four validation examples. The existing PictoGlyph split uses suffixes 01–12 and 17–20 respectively. It leaves the calibration suffixes and separate evaluation archive untouched. Suffixes cannot establish writer independence.

| Model | Correct | Accuracy | Macro precision | Macro recall | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| k-NN | 157 | 29.07% | 32.51% | 29.07% | 26.75% |
| SVC | 230 | 42.59% | 47.62% | 42.59% | 41.97% |
| Random forest | 152 | 28.15% | 30.17% | 28.15% | 26.95% |

The [recorded metrics](omniglot-metrics.json) place SVC first on this split. These measurements apply to character classification with D1 greyscale vectors. They do not measure language identification, decipherment or the value of archaeological context. A reviewed archaeological cohort is still needed for #31.

Run from the repository root in a Python 3.11+ environment. The archive reader checks the project's existing pinned SHA-256 before reading any images. Use a fresh output outside the checkout.

```bash
python -m pip install -r pictoglyphml/experiments/pg_baselines/requirements.txt
LAB=pictoglyphml.experiments.pg_baselines
OUT=$(mktemp -d)
curl -fLsS https://raw.githubusercontent.com/brendenlake/omniglot/057f034baf2ecb8530bc5710e5a23584d2a519cc/python/images_background.zip -o "$OUT/images_background.zip"
python -m "$LAB.omniglot" "$OUT/images_background.zip" "$OUT/characters"
python -m "$LAB.example" "$OUT/synthetic"
python -m unittest -v "$LAB.tests.test_pg_baselines"
```

The synthetic example exercises all four models with 24 generated training images and 12 validation images. It has invented sites, dates, materials and routes. The image forest got 11 right and the contextual forest got nine right. Adding context fixed one prediction and broke three. This is a software check only.

## Run on a reviewed release

Supply the frozen CSV manifest and its independently verified SHA-256. The release needs `id,image_path,sha256,label,group,partition,training_approved`. Use a shared group for all related images from the same artefact or document. Development rows need explicit approval and a label. The runner rejects duplicate IDs and content hashes, overlapping groups and any declared duplicate clusters or sequences crossing partitions. It checks each D1 image against its checksum while decoding. Check rights, label provenance, aliases and near duplicates before freezing the release.

```bash
python -m "$LAB" --manifest "$MANIFEST" --release-sha256 "$RELEASE_SHA" \
  --image-root "$IMAGES" --output "$OUT/visual"

python -m "$LAB" --manifest "$MANIFEST" --release-sha256 "$RELEASE_SHA" \
  --vectors "$OUT/visual/vectors.npz" --vectors-sha256 "$VECTORS_SHA" \
  --context "$CONTEXT" --context-sha256 "$CONTEXT_SHA" --output "$OUT/paired"
```

Take `VECTORS_SHA` from the first run's `metrics.json`. External image-only NPZ archives such as `validation_embeddings.npz` also work. Pass `--profile` with the encoder, checkpoint and preprocessing details when the archive lacks that field. Use one string array `ids` and a finite numeric matrix `vectors` covering exactly the development IDs, in any order. The decompression limit is 2 GiB. Verify the encoder's training scope and provenance independently. A checksum cannot rule out features derived from validation labels or metadata.

### Reviewed context

The sidecar CSV has these exact columns, in any order.

```csv
id,sha256,date_start,date_end,location,material,route,reviewer,evidence
```

Match each row to a development image by ID and hash. Enter both signed years or leave both empty. Use one reviewed category per location, material and route. Only include information available at prediction time. Evidence and reviewer are required for each supplied row and never enter model features. Missing rows remain in the comparison with empty context. Values must agree within a document. The runner requires training evidence for every context field and some validation context.

The model uses date midpoint, interval width, a known-date indicator and one-hot categories fitted on training rows only. Missing and unseen categories produce zeros. Coverage and unseen counts appear in the report. Each categorical field supports up to 512 training values.

### Reading results

Each run writes `metrics.json` and `validation_predictions.csv` in a new directory outside the release folder. Direct D1 runs also freeze `vectors.npz`. Keep predictions and embeddings private. The JSON records source and input checksums, package versions, fitted model settings, class support and all four scores.

All classifiers receive the same L2-normalised vectors. The defaults use distance-weighted cosine k-NN with up to three neighbours, RBF SVC, and 100-tree forests with seed 17. The second forest adds the reviewed context while keeping the same settings. SVC fitting can be expensive on large releases. Choose the development cohort before running.

Accuracy includes every validation row, including classes absent from training. Precision, recall and F1 average over validation truth classes with undefined values scored zero. `context_vs_image` reports the accuracy difference, paired gains and losses, and a 95% interval from 1,000 whole-group bootstrap draws when two or more validation groups exist. Small samples and correlated groups limit interpretation.

See [Archaeological cohort preparation](ARCHAEOLOGICAL_COHORT.md) for the reviewed observation input, approval worksheets, leakage checks and WSL commands with outputs on I:.
