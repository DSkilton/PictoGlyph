# Can a frozen classifier read a restored glyph?

This post-submission experiment measures the same development glyphs three ways. The frozen classifier reads each clean glyph, the glyph with a white square covering part of it, and the output of a frozen restoration model. A **fix** changes a wrong top-1 prediction on the damaged input to a correct one. A **break** changes a correct prediction to a wrong one. The paired gain in percentage points is 100 times (fixes minus breaks) divided by the number of validation glyphs.

## Run from the project root

Use the PictoGlyph environment with PyTorch, NumPy and Pillow. Set QUEUE to the completed spatial restoration queue and CLASSIFIER to the completed full-size64-s17 directory. RELEASE_SHA is the independent approved manifest checksum. Choose a new, private OUT outside the input directories. The launcher uses the GPU lock recorded in the queue, waits for the device, starts the process under nohup and follows its log. CUDA is the default. Use the same device type as the original restoration run for comparable random draws.

```bash
export CUDA_VISIBLE_DEVICES=0
launcher=pictoglyphml/experiments/pg_spatial_research/recognition/launch.sh
bash "$launcher" "$OUT" --nca "$QUEUE" --classifier "$CLASSIFIER" --release-sha256 "$RELEASE_SHA"
```

The direct command is `python -B -u -m pictoglyphml.experiments.pg_spatial_research.recognition --output "$OUT" --nca "$QUEUE" --classifier "$CLASSIFIER" --release-sha256 "$RELEASE_SHA"`. For CPU execution append `--device cpu`. A CPU replay of GPU-trained stochastic models can differ from the original GPU replay.

## Pause and resume

Once the output directory exists, use a second shell to create `$OUT/PAUSE`. Wait for PAUSED in progress.json or the log. The current comparison finishes first. Closing the log follower with Ctrl+C leaves the background process running.

```bash
touch "$OUT/PAUSE"
head -n 5 "$OUT/progress.json"
```

After PAUSED, remove that marker and resume from the same checkout. If the process was interrupted without a marker, run just the second command.

```bash
rm -- "$OUT/PAUSE"
bash "$launcher" "$OUT" --resume
```

A completed comparison is saved before the progress record advances. Resume verifies the code, inputs, saved result hashes, PyTorch version and device type. It rejects changed checkpoints. The original runs did not record independent hashes of every best.pt, so this evaluation records them on first use. Only use trusted local runs.

## Protocol

- Check the release digest, development membership, class map, classifier size, training and validation identities and validation image bytes. Use the restoration validation order. Never load the reserved images.
- Use the restoration preprocessing for all three inputs. Convert the continuous grayscale ink values back to white-background intensity and repeat across RGB channels. This keeps the comparison paired. The clean score may differ from the original RGB evaluation on the full validation split.
- Generate masks from seed 8021 and the original validation index. Keep the original batch size and restart the stochastic update generator at 91723 for every condition. The output must leave every visible pixel unchanged. Reject different mask or target ink counts. Flag absolute MAE drift above 0.00001 for inspection.
- For each of the three mask settings, evaluate the CNN once, the eight-step grid and NCA at 4, 8 and 16 steps and the 16-step NCA at 4 and 16 steps. Three restoration seeds yield 81 evaluations and 27 mean comparisons. Each uses the same validation cohort and one classifier. Unsupported labels count as misses.
- Interpret these as development results on synthetic gaps. Both model families used validation data to select checkpoints. The seeds do not supply independent validation datasets. A useful primary comparison is the eight-step NCA run at 16 steps versus the 16-step NCA run at 16, both at 40% nominal damage. Check each against the damaged baseline. The original classification task does not establish the historical correctness of reconstructed strokes.

## Private outputs

Open `index.html` locally. It contains the first corrected and first degraded example per comparison when available. The selected examples illustrate changes and do not estimate their frequency. Keep the report local. The launcher prints a Windows path under WSL.

- `summary.csv` and `summary.json` contain mean top-1 and top-5, changes, counts, seed ranges and number of seeds improving. The JSON also lists replay warnings.
- `cases/*.json` contains each seed’s manuscript breakdown, masked scores, selected examples and top-1 predictions. Prediction arrays use the queue validation order and classifier class indices. A truth index of −1 denotes an unsupported label.
- `run.json` records inputs and checkpoint hashes. `progress.json` records the state and completed comparisons.

The job never updates model weights, approves data or uses any other collections.
