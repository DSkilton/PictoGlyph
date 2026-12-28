# PictoGlyph · All eligible images · P124–P131

This is a separate run alongside [P116–P123](../pg_image_library/README.md). It uses the full training side of the same verified labelled releases, plus a much wider pool of images for learning visual features. It never writes to an earlier experiment, inventory, review ledger or source archive. Keep the outputs, weights, predictions and logs local.

| Stage | What runs | What to look at |
| --- | --- | --- |
| P124 | Check local scope, original library index, labelled releases, Bullinger splits and Parquet pins | `plan.json` |
| P125 | Read every indexed candidate, all recognised training shards and every eligible labelled training crop | `pool/coverage.csv` and `pool/counts.json` |
| P126 | CNN, pixel and feature prototypes, alphabet-specific heads, hard, soft, adaptive and combined routing | `cnn/metrics.json` |
| P127 | Compact residual CNN | `residual/metrics.json` |
| P128 | ResNet-18 with a small grayscale input stem | `resnet18/metrics.json` |
| P129 | GRU over pixel rows | `gru/metrics.json` |
| P130 | Bidirectional GRU over pixel rows | `bigru/metrics.json` |
| P131 | Score each included tile and compare held-out results | `index.html`, `summary.csv`, `alphabets.csv` and local score arrays |

Each of the five GPU jobs runs its own model and label-only comparison. No second worker or worktree is needed. Hard and soft routing operate on the CNN features. The known-alphabet specialist is an oracle evaluated only with verified alphabet labels. The original GRU and BiGRU sequence studies, companion-image experiment and knowledge graph still run in P116–P123. A line or page from an archive provides pixels, with no assumed character order or sign reading.

## 1 · Set up in WSL

Use the same checkout. This branch is additive over P116–P123. Avoid further branch changes or editing code while jobs are queued or running.

```bash
cd /mnt/e/ml/projects/pictoglyph
conda activate pictoglyph
git fetch origin &&
git switch --no-overwrite-ignore research/full-library-p124-p131 &&
git pull --ff-only

export PICTOGLYPH_RESEARCH_ROOT=/srv/research/PictoGlyph/research
export BASE="$PICTOGLYPH_RESEARCH_ROOT/post-submission"
export LIBRARY="$BASE/library-preparation-20261223-191658"
export GPUQ=/mnt/e/ml/projects/gpu-queue
export LAB=pictoglyphml/experiments/pg_full_library
export MOD=pictoglyphml.experiments.pg_full_library
export OUT131="$BASE/p124-p131-$(date +%Y%m%d-%H%M%S)"
export SCOPE131="$OUT131-scope.csv"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
umask 077

mountpoint -q /srv/research &&
test -r "$LIBRARY/library.sqlite3" &&
python -B -c 'import numpy, PIL, torch, pyarrow, yaml' &&
python -B "$GPUQ" status &&
CUDA_VISIBLE_DEVICES="" python -B -m unittest discover -s "$LAB/tests" -v &&
python -B -m "$MOD" scope --library "$LIBRARY" --output "$SCOPE131" &&
cat "$SCOPE131"
```

PyYAML is used for the Corpus Litterarum labels and PyArrow for Parquet. Install missing packages in your PictoGlyph environment before creating a study. Keep the installed CUDA build of PyTorch. Do not change the environment of active jobs.

## 2 · Decide which images may be used

`--local-academic` is your confirmation that the included material can be used for private research **training and scoring**. A QA pass, an inference approval or an academic affiliation alone cannot establish this. Review the original inventory and terms for any exclusions. Keep material without permission out of the pool. Previous flags stay unchanged.

The command above writes a new private CSV with a HOLD for each unresolved source in the historical ledger and separate checks for the other Bullinger archives where applicable. You can run with these holds intact. To include a previously pending archive after review, change its action to `LOCAL_TRAIN_AND_SCORE` and supply the basis for the new local decision in `evidence`. Add a row with an exact inventory path or collection and `HOLD` to exclude additional sources. Archive names are case-sensitive. Use the private CSV editor of your choice, preserving its headers and quoting fields with commas. Unlisted ordinary inventory paths are covered by your local scope confirmation. Never add an approval for a source where rights or use remain unresolved. A recorded denial, held-out split or failed membership check cannot be overridden with this CSV.

The CSV affects the extra streams. The existing labelled releases use the separate P116–P123 scope checks. Their training split enters the wider pool once. Raw archives from those releases stay out. The default attempts every supported release and records any that could not be verified. Check `plan.json` for omissions. If a previously missing source becomes available later, create a new output to keep comparisons reproducible.

## 3 · Stage on CPU and queue the five comparisons

```bash
echo "$OUT131"
mountpoint -q /srv/research &&
test -r "$SCOPE131" &&
bash "$LAB/launch.sh" "$OUT131" --library "$LIBRARY" --local-academic --scope "$SCOPE131"
```

The launcher builds a shared pool before submitting to the existing GPU queue. The GPU can be idle during this stage. A large ZIP central directory or sequential TAR scan may run for some time before printing a batch. For an unattended run, replace the foreground launch with the following block. Use **one** launch per output.

```bash
mountpoint -q /srv/research && test -r "$SCOPE131" && {
  nohup bash "$LAB/launch.sh" "$OUT131" --library "$LIBRARY" --local-academic --scope "$SCOPE131" >"$OUT131.log" 2>&1 </dev/null &
  echo "Intake PID $! · $OUT131.log"
}
tail -f "$OUT131.log"
```

Ctrl+C stops the live log display when using the background command. Keep WSL and the research drive running. Default training visits every retained image once for masked reconstruction, followed by 24 supervised epochs. Set `--passes 2 --epochs 24` on the first launch for two complete reconstruction passes per architecture. There is no random sample cap. The original pinned Omniglot background archive is fetched only when missing. Use `--offline --archive "$BASE/images_background.zip"` to require the cached copy. No other image collection is downloaded by this launcher.

For roughly 6.3 million retained tiles, the tile store alone takes about 3.6 GB. Another 16 prediction methods across the five jobs and controls use about 0.81 GB at eight bytes per image per method. Allow additional space for the SQLite provenance index, models, checkpoints, supervised arrays and the largest archive's temporary SQLite index. Budget tens of GB of free disk and check both `df -h /srv/research /tmp` and your WSL virtual disk. Large jobs can take many hours. Do not map the whole image library to GPU memory.

## 4 · Check progress and compare

```bash
python -B "$GPUQ" status
python -B -m "$MOD" status --output "$OUT131"
cat "$OUT131/pool/counts.json"
cat "$OUT131/summary.csv"
wslpath -w "$OUT131/index.html"
python -B -m "$MOD" inspect --output "$OUT131" --index 0
```

The HTML and CSV reports start after intake. Each verified architecture updates them as it finishes. The queue log path is shown with each job. `inspect` prints the source locator and predicted classes for a zero-based row in the new pool. Use the printed Windows path in a browser to open the report. The source and output directory stay private.

The primary comparison uses the same labelled validation examples for both arms. Top 1 is the proportion classified correctly on the first guess. Equal-alphabet top 1 gives small alphabets the same influence as large ones. A positive gain in percentage points favours library pretraining. The additional reconstruction steps add compute, so the result cannot isolate library size from extra training. Use the same source plan, training seed and settings if you compare runs. Results from one seed are development evidence.

All eligible images receive top predictions from each applicable method. These are forced choices among the trained classes, even for unfamiliar scripts and pages. They are stored separately from validation scores. They are never used as training targets or added to a knowledge graph as facts. A high score does not establish script, meaning, origin or translation. Whole lines lose fine detail at 24 × 24. The image-row recurrent models do not perform transcription.

## Recovery

```bash
bash "$LAB/launch.sh" "$OUT131" --resume
```

Reuse the exact original output, code, environment and source files. If the shell was closed, restore the environment variables with the **original** output path. Run this only once a plan exists and the previous launcher has exited. Intake verifies committed blocks and resumes at the scanned row count. The worker resumes pretraining by window, fine-tuning by epoch and scoring by chunk. Finished fits are verified and retained. Active tickets are left in place. An interrupted specialist fit may replay from the last supervised epoch. Changes to scope, settings or inputs require a new study. A checksum failure stops the operation.

## Coverage boundaries

- Candidates are the unique locators in the December SQLite index. The inventory can contain more occurrences because of protected hashes, blocked entries and duplicate files. Files added outside that inventory are invisible unless included by the release or Parquet loaders.
- Known reserved content, protected hashes, exact held tiles, unsupported files and unresolved sources are excluded. Recoverable low-contrast images can re-enter after a successful fresh decode. Exact checks cannot guarantee that every handwritten variant, related page or near-duplicate was detected.
- `pool/index.sqlite3` stores the original locator for each accepted row. `pool/coverage.csv` lists decisions by stream and collection. One catalogue image can supply multiple annotated sign crops. A page and a crop count as different visual inputs. Do not interpret the pool total as the number of independent artefacts.
- See [archive ingestion](stream.md), [Parquet sources](parquet.md), [network details](transfer.md) and [the original release checks](../pg_image_library/additional.md).

## Optional public CPU check

```bash
python -B -m "$MOD" public-check --output "$BASE/public-p131-$(date +%Y%m%d-%H%M%S)"
```

This uses four background alphabets, one pretraining pass and one supervised epoch to check all five pipelines. It does not use the local inventory, the GPU or the queue.
