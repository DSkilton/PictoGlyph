# P147 · Which image reader should decide?

Use this separate CPU comparison to ask when a recogniser should trust the shared classifier, a particular script specialist or a retrieved prototype. It reopens the **selected and full P139 library readers** for one seed. It leaves the backbone, specialist heads, retrieval gallery, prior studies and GPU queue unchanged. It only fits small decision gates on calibration images.

## Compare the two readers

Run from the repository root in the existing PictoGlyph environment. The research drive must be mounted. Keep the original P125 labels and P139 model folders and receipts in place. Set `SCOPE132` if the original study used a supplementary review file.

```bash
OUT139="$(bash tools/queue_resnet.sh results)" &&
python -B -m pictoglyphml.experiments.pg_experts.visual \
  --previous "$OUT139" --output "$OUT139-visual-p147" &&
cat "$OUT139-visual-p147/summary.csv"
```

The default seed is 119. To check all three seeds, reuse the same output for seed 119 and choose separate sibling directories for seeds 17 and 42.

```bash
OUT139="$(bash tools/queue_resnet.sh results)" &&
for seed in 119 17 42; do
    out="$OUT139-visual-p147"
    if [[ "$seed" != 119 ]]; then out="$out-s$seed"; fi
    python -B -m pictoglyphml.experiments.pg_experts.visual \
      --previous "$OUT139" --output "$out" --seed "$seed" || break
done
```

Each run checks both reader receipts, model files, original weights and the labelled panel. Other P139 recipes can be incomplete. A repeat with the same inputs and verified output reuses the decision gates. If a receipt or fingerprint changes, keep the old run for inspection. The program never silently replaces a saved run.

## Read the results

The five inputs use identical class offsets. No script label or validation answer enters the decision gate.

| Input | How it ranks candidates |
| --- | --- |
| `shared` | All scripts use one classifier |
| `script_hard` | The highest scoring predicted script gets the whole vote |
| `script_soft` | Every script votes in proportion to its predicted probability |
| `script_top2` | The two most likely scripts share the vote, as in P135 soft routing |
| `retrieval` | Compare the image with frozen training prototypes |

The decision gate uses confidence, margin and agreement to weight these five distributions. The calibration sample uses the same seeded cap per alphabet, up to 2,048 images overall on the current panel. The gate cannot learn from unsupported labels. Validation retains them as misses. The original P139 temperatures and method choice already used this calibration split. Only the held-out development split measures the final comparison.

- In `summary.csv`, filter to `images`. Compare decision methods `soft`, `hard` and `top2` against equal and learned static weights. These methods route between **image readers**. The script methods above route within a reader. The P139 calibration choice (`chosen`) supplies the reference for fixed and broken predictions. CPU replay can differ slightly from GPU results.
- The separate `ordered` rows compare the soft gate alone with the same gate given a genuine previous crop. A pair must have consecutive recorded positions in the same alphabet, parent and line. The previous class is the frozen P139 reader's prediction. Training transitions adjust the current scores using either the P139 calibration weight (`preceding`) or a fixed weight of one (`preceding_fixed`). All three rows retain the same paired targets. `links_used` counts applicable adjustments. A lack of pairs or training transitions leaves this comparison unavailable.
- `alphabets.csv` reports each script separately. `usage.csv` shows average expert weights. `gates.json` stores coefficients, reader hashes, calibration counts and context availability. Seed runs share validation images. Avoid adding their sample sizes together.

## Try one tightly cropped glyph

```bash
python -B -m pictoglyphml.experiments.pg_experts.visual \
  --previous "$OUT139" --output "$OUT139-visual-p147" \
  --image "$HOME/crop.png" --arm full --method soft
```

The output gives up to five candidates and the votes behind the distribution. They are model scores and can be unreliable on unfamiliar scripts. The crop has no recorded predecessor. This command uses only image evidence. No correspondence to a sign in a separate transcription is assumed.
