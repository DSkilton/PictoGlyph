# Archaeological cohort preparation for issue #31

`archaeological_cohort` accepts an **existing reviewed observation release** made by `pictoglyphml.experiments.release release`: its `observations.jsonl` and `manifest.json` must have intact hashes, reviewed boxes and rights, and `review_gate_passed=true`. The observation export itself has `training_approved=false`; it does not authorize model fitting. The new worksheet requires a separate explicit training decision and independently reviewed label **for each selected crop**. Do not mark source-provided, unverified catalogue codes as approved labels. Supply the original source image root used by the export. The tool checks source bytes and writes frozen RGB PNG crops with fresh checksums. It never crops or evaluates reserved test observations.

The `template` command creates two **empty, unapproved** CSV worksheets. Keep the `occurrence_id` and `revision_sha256` columns as generated. Select only development crops you have actually approved in `decisions.csv`. For each chosen row, supply a label, label reviewer and evidence, `training_approved=true`, `near_duplicates_reviewed=YES`, duplicate review evidence, and the matching declared duplicate cluster/sequence from `holdout.csv` where applicable. Fill the holdout worksheet **for every observation, including test**: reviewer, evidence and `near_duplicates_reviewed=YES` must reflect a real review. Use the same cluster/sequence key whenever images are related, even across sources. Leave cluster/sequence empty only when a review found no such relation. Any known cross-partition cluster or sequence stops the build. The tool cannot discover undeclared aliases or near duplicates; carry out that review before accepting the worksheet.

Context comes only from observation-level assertions marked `VERIFIED` or `SOURCE_RECORDED`, with a source. `place` maps to `location`; `material` to `material`; `trade_routes` to `route`; `date_from/date_to` to the signed date interval. No region-to-place conversion, chronology estimation or route inference occurs. Each asserted field needs its own source, while each emitted context row needs `context_reviewer` and `context_evidence` in the decision worksheet. A missing assertion stays missing. The build requires training coverage for date, location, material and route, plus some validation context, because the existing paired runner requires these. Reviewers must verify that the context was available at prediction time, that the category is singular, and that it does not reveal the target label. Entire artefacts and source images stay in one partition; exact crop hashes, declared clusters and sequences are checked. No new split is invented: source `reference` becomes benchmark `train`, `validation` remains validation, and `test` is reserved.

Run from the repository root in WSL. Replace the two `E:` paths with the actual local reviewed release and image root. The repository must contain the new utility. `I:` must be mounted at `/mnt/i`. Use a new run name each time; the builder refuses to overwrite one.

```bash
LAB=pictoglyphml.experiments.pg_baselines
OBS=/mnt/e/ml/projects/pictoglyph-reviewed-release
SOURCE_IMAGES=/mnt/e/ml/projects/pictoglyph-source-images
RUN=/mnt/i/pictoglyph/results/issue31/cohort-01
test -d /mnt/i && test -f "$OBS/observations.jsonl" && test -d "$SOURCE_IMAGES" || exit 1
mkdir -p "$(dirname "$RUN")"
python -m "$LAB.archaeological_cohort" template --observations "$OBS" \
  --output "${RUN}-decisions.csv" --holdout-output "${RUN}-holdout.csv"
# Review and fill both worksheets. Do not execute build with empty template fields.
python -m "$LAB.archaeological_cohort" build --observations "$OBS" \
  --decisions "${RUN}-decisions.csv" --holdout-audit "${RUN}-holdout.csv" \
  --image-root "$SOURCE_IMAGES" --output "$RUN"
python -m "$LAB.archaeological_cohort" validate --cohort "$RUN"
RELEASE_SHA=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["manifest_sha256"])' "$RUN/validation.json")
CONTEXT_SHA=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["context_sha256"])' "$RUN/validation.json")
python -m "$LAB" --manifest "$RUN/manifest.csv" --release-sha256 "$RELEASE_SHA" \
  --image-root "$RUN" --output "${RUN}-visual"
VECTORS_SHA=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["vectors_sha256"])' "${RUN}-visual/metrics.json")
python -m "$LAB" --manifest "$RUN/manifest.csv" --release-sha256 "$RELEASE_SHA" \
  --vectors "${RUN}-visual/vectors.npz" --vectors-sha256 "$VECTORS_SHA" \
  --context "$RUN/context.csv" --context-sha256 "$CONTEXT_SHA" --output "${RUN}-paired"
```

The resulting I: folders contain the cohort `manifest.csv`, `context.csv`, `validation.json`, `provenance.json`, frozen crops and separate visual/paired metrics. The provenance file retains the original observation revision, source image checksum, crop geometry, original review, label decision, per-field source assertions, context review and the test-partition duplicate review. The SHA-256 values bind the actual input files and generated outputs. Predictions and crops are private research data. A pass verifies format, provenance consistency and declared split barriers; it does not constitute an archaeological accuracy result or authenticate a reviewer’s claims.

Run the utility and runner tests with `python -m unittest -v pictoglyphml.experiments.pg_baselines.tests.test_archaeological_cohort pictoglyphml.experiments.pg_baselines.tests.test_pg_baselines`.
