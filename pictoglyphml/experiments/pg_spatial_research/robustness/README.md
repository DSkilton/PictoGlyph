# Does restoration preserve the identity of a sign?

Private post-submission development experiment. Reuse the completed recognition run once. The frozen models never train on new data, inspect reserved images or update PictoGlyph's knowledge graph. Keep local reports, predictions and images outside the repository.

## Run in the new worktree

Use the same Python 3.11+ environment, PyTorch version, original mount and device type as the completed paired run. Set `REC` to the completed recognition folder, `OUT` to a new sibling folder, and `RELEASE_SHA` to the independently approved release checksum. Optionally supply the original phase-two results folder as `CONTEXT` to display a read-only audit. Omit that argument if unavailable.

```bash
export CUDA_VISIBLE_DEVICES=0
LAUNCHER="$PWD/pictoglyphml/experiments/pg_spatial_research/robustness/launch.sh"
bash "$LAUNCHER" "$OUT" --recognition "$REC" --release-sha256 "$RELEASE_SHA" --context-runs "$CONTEXT"
```

The launcher uses a shared GPU lock and runs in the background with nohup. It follows a unique log beside the output folder. Ctrl+C can close the log follower while the worker continues. Starting the same output again is refused. For a short trial append `--limit 1`. This saves P1 and a single job, then pauses. To check progress, run `head -n 5 "$OUT/progress.json"`.

To pause during a longer run, open a second shell and create `"$OUT/PAUSE"` with touch after the directory appears. Wait for PAUSED before stopping WSL. To continue, use the same output, source folders and checkout. Omit the removal command if no marker exists.

```bash
rm -f -- "$OUT/PAUSE"
bash "$LAUNCHER" "$OUT" --resume
```

Each completed job is saved with a digest before progress advances. Resume verifies the input identities, settings, code and existing job digests. At most the unfinished job needs repeating. The optional context audit is captured at the first launch. A completed run can regenerate its reports with the same resume command.

## Study design

The standard source has 12 restoration checkpoints, three restoration seeds and one frozen classifier. The 180 jobs generate 396 evaluations, averaged to 132 settings on the same validation glyphs. Scores are descriptive and the checkpoints have already been selected using validation data. Seed differences measure sensitivity to the restorers. They do not create independent sets of manuscripts. Masks are supplied to the model and are synthetic.

| Study | Question | Measurement |
| --- | --- | --- |
| P1 | Does one manuscript account for the gain? | Recompute top-1 changes from the saved predictions. Compare the NCA trained for 8 steps and run for 16 with the damaged input, CNN and NCA trained and run for 16. Show each manuscript, pooled gain, equal manuscript weighting and pooled gain when each manuscript is omitted. |
| P2 | Does the model keep improving? | On square gaps, sample both NCA models along a shared trajectory at 4, 8, 12, 16, 20, 24, 32 and 64 steps. Include the CNN and deterministic grid at 4, 8 and 16 grid steps. Check ink metrics as well as recognition. |
| P3 | Does the shape of the gap change the result? | Compare squares, branching cracks, mottled erosion, scratches and ragged edge loss at nominal 25%, 40% and 60%. For each irregular pattern compare CNN, grid 8→8 and 8→16, NCA 8→8 and 8→16, and NCA 16→16. |
| P4 | Should a changed prediction be accepted? | Compare always keeping the damaged prediction with always accepting the restored one and fixed confidence gates. Track corrections retained, correct predictions spoiled and fixes missed. |

**Paired controls.** The classifier sees the same grayscale convention as in the original recognition study. Only validation pixels are loaded. The visible region must be unchanged. Every shape at a given severity hides the same number of pixels per glyph. At 64 × 64 the actual fractions are 25.00%, 39.06% and 61.04%. The fraction of original ink hidden can differ substantially. Ink means intensity at least 0.5. Compare against each shape's own damaged baseline.

**Stochastic replay.** Use the saved mask seed and batch order. Each NCA trajectory keeps the original 16-step random stream, then draws later updates from a separate stream seeded at 91724. This holds the early updates fixed when comparing later steps. Prior standalone 4- and 8-step NCA evaluations consumed fewer random numbers per batch, so they can differ after batch one. P1 keeps their original values. The 54 replay checks cover previous square CNN, grid and 16-step NCA predictions. Inspect any disagreements before combining evidence. Every label unsupported by the classifier counts as a miss.

**Confidence.** On disagreements, switch only when restored maximum softmax exceeds the damaged maximum by more than 0, 0.10 or 0.20. These scores are uncalibrated. The exploratory policy chooses among the five fixed rules using net correct on other manuscripts only, breaking ties towards fewer changes and then stricter rules. It is omitted for a single manuscript. Acceptance rate is among disagreements. Conditional accepted and fallback scores are blank for empty denominators. Count avoided breaks alongside lost fixes.

## Visual parallels and historical context

For NCA 8→16 each clean, damaged and restored query searches clean validation glyphs from other manuscripts. Rank by cosine similarity of the supervised classifier embeddings. Labels play no part in ranking. Score the nearest match against the known sign label, counting missing support as a miss. All three conditions share a gallery, and the query's entire manuscript is excluded. This exploratory comparison reuses the validation sample in different roles. It does not measure discovery of new meanings, historical descent or place of origin. The gallery is bounded at 10,000 rows.

The optional context audit reads only the earlier phase-two plan and individual job status records. It separates recorded sign labels from regional, linguistic, stylistic, dating and parallel evidence. Prior contextual runs may have used a different cohort. A blocked task indicates missing evidence for that test. No claims are promoted automatically.

## Outputs

Open `index.html` locally. It contains illustrative image comparisons and a summary of the principal conditions. For the complete tables use the files below.

- `p1-manuscripts.csv` and `p1-contrasts.csv` describe the original cases. `manuscripts.csv` and `contrasts.csv` cover the new evaluations.
- `comparisons.csv` holds recognition, mask and ink metrics. `replay.csv` counts differences in top-1 predictions.
- `confidence.csv` and `confidence-seeds.csv` contain averages and individual policies including the choices for each held-out manuscript.
- `retrieval.csv` and `neighbours.csv` contain cross-manuscript accuracy and query-to-reference IDs, labels, manuscript IDs and cosine scores when available.
- `context.json` and, if available, `context.csv` summarise prior jobs. `summary.json` contains totals and warnings.
- `run.json`, `progress.json` and `jobs/*.json` preserve the plan, identities and measurements. Prediction arrays use the source queue's validation order and classifier class indices.

## Tests

```bash
python -B -m unittest discover -s pictoglyphml/experiments/pg_spatial_research/tests -v
```
