# PictoGlyph · Sign discovery · P51–P58

The launcher submits eight jobs to your existing gpuq worker. Each job runs three selected training samples (seeds 17, 42 and 73) and the full eligible training set. Each selected sample contains approximately a quarter of the training groups. The samples can overlap. Comparisons use the same validation cases at both sizes. Reserved tests stay out of the study.

| Phase | Question | Evidence to open inside the full run folder |
| --- | --- | --- |
| [P51](order.md) | Does ordering still help when every window has four signs? | `sicily-greek-windows.json` and `lire-windows.json` |
| [P52](order.md) | How many groups help predict a hidden sign? | `sicily-greek-groups.json` and `lire-groups.json` |
| [P53](families.md) | Can neighbours resolve an ambiguous visual family? | `evidence.html` |
| [P54](families.md) | Which different shapes might represent the same sign? | `evidence.html` |
| [P55](history.md) | Do period and locality help predict the following sign? | `*-periods.jsonl` and `*-audit.jsonl` |
| [P56](gate.md) | Does learning when to trust each clue beat fixed weights? | `gate-examples.html`, `gate-fit.json` and `category-gate.jsonl` |
| [P57](sources.md) | How well do the sequence tests transfer to other known scripts? | One pair of window and group files per eligible source |
| [P58](sources.md) | What structure is detectable in Linear A and Indus sign inventories? | `linear-a-groups.json`, `indus-groups.json` and their window controls |

## Run both sizes on GPU 0

The checkout should stay on this branch until all workers have finished. Use the same CUDA-enabled Conda environment and gpuq account as P43–P50. The final hash mark in the example is part of the original directory name. Keep the entire name inside quotes.

```bash
cd /mnt/e/ml/projects/pictoglyph
conda activate pictoglyph
export PICTOGLYPH_RESEARCH_ROOT=/srv/research/PictoGlyph/research
export GPUQ=/mnt/e/ml/projects/gpu-queue
export BASE="$PICTOGLYPH_RESEARCH_ROOT/post-submission"
export LAB=pictoglyphml/experiments/pg_discovery_research
export OUT50="$BASE/p43-p50-20261227-110535#"
export OUT58="$BASE/p51-p58-$(date +%Y%m%d-%H%M%S)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mountpoint -q /srv/research &&
test -f "$OUT50/plan.sha256" &&
python -B -m unittest discover -s "$LAB/tests" -v &&
bash "$LAB/launch.sh" "$OUT58" --previous "$OUT50"
```

The launcher checks the shared GPU lock, inputs, pinned downloads, saved P46 results and worker session. A paused queue stays paused. P53, P54 and P56 ask for 4,096 MiB of free memory, the other five jobs ask for 2,048 MiB each. Each job verifies its assigned GPU. Parsing, clustering and report generation include CPU work. Do not set `CUDA_VISIBLE_DEVICES` yourself. The worker sets it for the assigned device.

## Check progress

```bash
python -B "$GPUQ" status
python -B -m pictoglyphml.experiments.pg_discovery_research status --output "$OUT58"
cat "$OUT58/highlights.csv"
wslpath -w "$OUT58"
```

Paste the directory path into Windows File Explorer and open `index.html`. The CSV can contain only a header while jobs are starting. The report updates after each verified arm. The goal is 32 of 32 in `progress.json`. A completed job may include a blocked comparison. Each one carries its reason. In `highlights.csv`, multiply `full_gain` by 100 for the difference in percentage points against the full control. The separate `full_minus_selected` column measures the effect of training size. See `summary.csv` for all methods and `arms.csv` for individual draws.

To see log paths after opening another terminal, restore the original value of `OUT58` printed by the launcher and read `"$OUT58/jobs.json"`. After a stopped or failed job, use the same output directory and the same code and environment.

```bash
bash "$LAB/launch.sh" "$OUT58" --resume
```

Resume verifies the plan, code, interpreter, inputs and saved artefacts. It skips finished arms and jobs that are already queued or running. If the inputs or code change, keep the old results and choose a fresh directory. A first run with all caches already present can use `--offline`.

## Public CPU check

This optional run covers all eight phases using the public panels only. It omits Hiragana, LiRE and any local optional inputs. It uses its own directory and never submits a job.

```bash
python -B -m pictoglyphml.experiments.pg_discovery_research public-check --research-root "$PICTOGLYPH_RESEARCH_ROOT" --output "$BASE/p51-p58-cpu-$(date +%Y%m%d-%H%M%S)"
```

## Interpretation

The Greek image tasks use synthetic damage on modern print. P54 also reuses real Hiragana manuscript crops through frozen P46 clusters. The sequence panels use edited sign order. An improvement on a known edition supports a predictive association under that encoding. Shared spellings, editorial conventions and repeated formulae can contribute. Keep possible variants, grammatical interpretations and historical explanations separate from the measured scores. P58 supplies leads for expert assessment and makes no translation claims.
