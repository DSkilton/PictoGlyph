# PictoGlyph · Symbol use and blind recovery · P43–P50

Eight independent gpuq jobs run three selected draws and one full development comparison apiece. Each selected draw samples a quarter of the training groups using the P11–P18 rules and seeds 17, 42 and 73. Full includes all eligible training groups for the task. Draws overlap, so the sample SD measures variation between these draws. Each comparison uses fixed validation cases. Unavailable results stay blocked. This work uses no reserved test for evaluation, no submissions, no production graph and no additional unapproved images.

## Launch from WSL

Use the existing checkout on `research/symbol-context-p43-p50`. Keep that branch checked out while the jobs run. Activate the same CUDA environment as for P35–P42.

```bash
cd /mnt/e/ml/projects/pictoglyph
conda activate pictoglyph
export PICTOGLYPH_RESEARCH_ROOT=/srv/research/PictoGlyph/research
export GPUQ=/mnt/e/ml/projects/gpu-queue
export LAB=pictoglyphml/experiments/pg_symbol_research
export OUT50="$PICTOGLYPH_RESEARCH_ROOT/post-submission/p43-p50-$(date +%Y%m%d-%H%M%S)"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo "$OUT50"
mountpoint -q /srv/research &&
python -B -m unittest discover -s "$LAB/tests" -v &&
bash "$LAB/launch.sh" "$OUT50"
```

The launcher validates all required sources before queuing. It uses gpuq's registered PictoGlyph lock and GPU 0, verifies the assigned device UUID, and respects a paused queue. P46 and P50 request 4,096 MiB free, other phases request 2,048 MiB. The queue may start its existing WSL session worker. A job can spend time on CPU reading and verifying data. P46 reuses the P33 image reader, so some progress lines start with P33.

Keep the printed output path. In a fresh terminal restore the exports above, setting OUT50 to that original path. Use these commands to inspect results, including partial runs.

```bash
python -B -m pictoglyphml.experiments.pg_symbol_research status --output "$OUT50"
cat "$OUT50/highlights.csv"
wslpath -w "$OUT50/index.html"
```

Only for a failed or interrupted run, use `bash "$LAB/launch.sh" "$OUT50" --resume`. The launcher verifies the original plan, packages, code, sources, worker receipts and completed outputs. Active and completed jobs are skipped. Failed tickets retain their history. If the plan changed, use a new directory. A completed job may have blocked secondary comparisons.

## Inputs and scope

- The public panels reuse the [I.Sicily Greek EpiDoc editions](https://doi.org/10.5281/zenodo.2556743), Jonathan Prag and contributing editors, University of Oxford, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Greek text is normalised and grouped with editorial aliases and similar transcriptions. Records are prefiltered before applying each study's eligibility rules.
- P45 reuses the [ORBIS coastal model](https://github.com/emeeks/orbis_v2/tree/65881112a6e5246d0bf3a90ac22dad7a2728cc2d) and its licence. It measures associations with modelled routes.
- Both public sources use the P11–P18 checksums and cache in `post-submission/contextual-cache`. Missing public inputs download once. Existing files that fail validation stop the run. Use `--offline` to require the existing copies.
- P46 also requires the pinned Hiragana release, reviewed context CSV and candidate image folder used by P33. Manuscripts are held out as groups. Zeng, Chau & Atkins, NIJL and CODH, CC BY-SA 4.0.
- P49 also requires the approved LiRE pilot transcription files and approval records used by P34. Held groups are the approved components of aliases and near duplicates.
- Outputs stay local for noncommercial development. See `plan.json` for release identifiers, source credits, environment and the hashes checked for resumption.

An optional public CPU check uses a separate directory and excludes both local releases. It does not contact gpuq.

```bash
python -B -u -m pictoglyphml.experiments.pg_symbol_research public-check --output "$OUT50-cpu"
```

## Questions and evidence

| Phase | Comparison | What to open |
| --- | --- | --- |
| P43 | Recent versus all strictly earlier inscriptions | P43-full/evidence.html |
| P44 | Nearby versus all other contemporary sites | P44-full/evidence.html |
| P45 | Coastal route weight versus distance alone | P45-full/sicily-greek-routes.jsonl |
| P46 | Visual families with genuine versus shuffled naming labels | P46-full/evidence.html |
| P47 | Visible letters versus flank lengths for word boundaries and endings | P47-full/boundaries-support.json |
| P48 | Nearby text versus flank lengths for hidden marked categories | P48-full/categories-support.json |
| P49 | Anonymous neighbours versus shuffled order when a sign is hidden | P49-full/sicily-greek-pairs.json |
| P50 | Historical fields added to image and neighbour scores | P50-full/evidence.html |

Read [time and geography](history.md), [visual families and joint evidence](appearance.md), [editorial roles](language.md) and [blind recovery](blind.md) for controls and limitations.

`highlights.csv` compares one public panel per phase. Selected gain and full gain compare the method with its control at the same size. Full minus selected holds the method fixed. `summary.csv` includes the other comparisons and any reasons for blocking. `arms.csv` records individual fits, including the real manuscript and Latin panels when running through gpuq. `progress.json` records workers and outstanding comparisons. The full run describes each eligible development pool, never all 6.35 million QA candidates.
