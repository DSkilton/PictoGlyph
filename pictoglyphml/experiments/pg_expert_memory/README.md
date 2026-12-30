# P151 · Expert evidence memory

The graph has a separate view for each reader. It keeps a shared record of the measured differences, including losses. A hypothesis is a comparison between a reader and two-sided counts on a particular stream, arm and seed. Voting links show how heavily the router weighted its inputs. They do not establish which signs have the same meaning.

## Open the automatic record

The scaling launcher adds each completed job to evidence.sqlite3 alongside the study results. It also writes memory.html. To refresh the page and check all available receipts, including matching P140–P146 runs that finished later, run these commands from the repository root.

```bash
bash tools/queue_scaling.sh memory &&
OUT151="$(bash tools/queue_scaling.sh results)" &&
wslpath -w "$OUT151/memory.html"
```

## Browse the pilot in a standalone database

Run from the PictoGlyph repository root. The pilot and other aggregate CSVs use only the Python standard library. Choose a private database outside the repository. On WSL, check the volume before writing.

```bash
export BASE=/srv/research/PictoGlyph/research/post-submission
export DB="$BASE/expert-memory.sqlite3"
export MOD=pictoglyphml.experiments.pg_expert_memory
export HTML="$BASE/expert-memory-$(date +%Y%m%d-%H%M%S).html"

mountpoint -q /srv/research &&
python -B -m "$MOD" --db "$DB" import pictoglyphml/experiments/pg_experts/pilot.csv &&
python -B -m "$MOD" --db "$DB" browse --output "$HTML" &&
wslpath -w "$HTML"
```

Select the source, run, validation stream and reader. Follow a reader to its baseline, a router to each input or an expert back to a mixture. Switch streams to inspect counterexamples. Expand the source panel to see scores, uncertainty where recorded, provenance and model details. The HTML is an offline snapshot and includes imported CSV columns. Keep it local when importing private data.

## Add results to the standalone database

```bash
python -B -m "$MOD" --db "$DB" import "$BASE/p140-p147-core"
python -B -m "$MOD" --db "$DB" import "$BASE/p148-p151-core"
```

Run each command once its own plan exists. Repeating an import verifies receipts again and adds only new jobs. Export a fresh HTML path after an update. Studies continue to own their original plans, input hashes, model weights and metrics. The memory keeps a compact index and never runs training. No validation data from this index feeds any prediction, calibration or automatic model selection.

| Source | What the ledger can verify |
| --- | --- |
| P140–P146 or P148–P150 study directory | Original plan hash, completed job and weight receipts, question and parent hashes, method, seed and matched controls. A P141 anchor reused in a later report remains with its original study. |
| Aggregate summary CSV | File digest, arithmetic, row uniqueness and count-control sizes. Individual seeds, underlying data and model files cannot be verified. Import only your own development summaries. |

Identical source bytes import once. A revised CSV is a new snapshot. Different studies can describe the same underlying questions. The browser never adds them together. Missing jobs stay absent. Image accuracy and sign recovery use different units and the P147 image files are outside this ledger.

The SQLite views are `evidence` for one observation per reader and `edges` for measured relations. Scope each edge to its study, job and corpus. The `gain_pp_vs` value is the change in first-choice accuracy in percentage points. The `mean_weight_on` value is a fraction of the vote. Aggregate results lack vote details.

```sql
SELECT study, job, corpus, subject, relation, target, value
FROM edges
WHERE corpus='linear-b' AND (subject='soft' OR target='soft')
ORDER BY study, job, relation, target;
```
