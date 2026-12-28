# GRU and BiGRU for neighbouring signs

This experiment tests whether recurrent networks can recover a hidden token from an intact sequence. It uses the ten public P115 development streams from the existing research cache. It requires neither new downloads nor new image training. Tokens represent signs, letters or editorial words, depending on the source. The source alphabet is known in advance.

| Method | Visible evidence |
| --- | --- |
| `frequency` | Counts of training targets for that corpus |
| `left_counts` | Frequency plus one to four preceding tokens |
| `gru` | A gated recurrent unit reading up to four preceding tokens |
| `both_counts` | Frequency plus preceding, following and paired contexts of radius one to four |
| `bigru` | A bidirectional GRU reading up to four tokens on each side |

Compare **GRU with left counts** to test next-token prediction. Compare **BiGRU with both counts** to test gap filling. A difference between GRU and BiGRU includes both the information in later tokens and the extra parameters in the second direction.

## How the comparison works

The P115 loader checks the original cache and preserves each corpus's development split, metadata and sequence boundaries. All versions of a Rosetta section stay on the same side. The selected arm retains groups whose seeded hash falls in the first quarter of its range. The full arm uses every training group. The two arms use identical validation positions. Every position with at least one intact neighbour on either side is scored once as a separate gap. The sequence endpoints can provide context. Damage breaks and separate lines never supply neighbours across the boundary. Adjacent questions overlap, so the individual scores are correlated.

For each question the code removes the target position before embedding tokens. The left model sees only preceding tokens. The bidirectional model concatenates the forward state immediately before the gap and the reverse state immediately after it. Each arm has a training-only vocabulary per stream, separate codes for unknown context and padding, and its own output head per corpus. A shared recurrent encoder learns across all ten streams. Neither input includes catalogue metadata, image features, translations or the hidden label.

Each architecture trains for eight epochs using the same seed (17), the same per-corpus batches of up to 1,024 positions, AdamW at 0.006, 24-dimensional embeddings and 32 hidden values per direction. The count controls start from training target frequencies. At each radius, any matching training counts are added to four units of the current probability distribution and normalised. The two-sided control updates left, right and joint contexts in that order. No hyperparameters are chosen on the held-out data.

`summary.csv` and `summary.json` report top-one and top-three scores with fractional credit at a tie. Unknown targets remain in the denominator as misses. The `all` row weights each position equally, which gives longer corpora more influence. Review the ten separate rows before drawing cross-script conclusions. The JSON also records training group counts, positions, vocabulary sizes, source fingerprints, credits and settings. This single-seed development study measures sequence predictability. It cannot determine meanings, prove relationships between scripts or measure recognition on photographs.

## Reuse the fitted weights

From the project directory, point `SEQUENCE_DIR` to the verified local directory containing `model.pt`. Supply up to four preceding and four following tokens in reading order. Omit the following tokens for the past-only model.

```bash
python -B - <<'PY'
import os
from pathlib import Path
from pictoglyphml.experiments.pg_image_library.sequence import predict

path = Path(os.environ["SEQUENCE_DIR"]) / "model.pt"
print(predict(path, "sicily-greek", ["ο", "υ"]))
print(predict(path, "sicily-greek", ["ο", "υ"], ["τ", "ο"]))
PY
```

The example supplies a hypothetical context. Scores rank training vocabulary items and are uncalibrated. Use only your own verified checkpoints. All source terms continue to apply.
