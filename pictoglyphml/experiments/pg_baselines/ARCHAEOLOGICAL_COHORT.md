# Archaeological cohort preparation for issue #31

Use the [interpretation pilot](MEANING.md) for contextual senses, readings and other attributes. It can also evaluate multiple uses of a single sign or work with sparse metadata. The recognition benchmark below keeps its original class and coverage requirements.

Use `label` for the **reviewed identity of the symbol**. Use the same identifier for the same sign across occurrences. Include the catalogue or script in the identifier if codes could overlap. The reviewer supplies that identifier. The software cannot establish that two differently labelled signs are equivalent.

The two workflows answer different questions.

| Workflow | Question | Result |
| --- | --- | --- |
| `associations` and `lookup` | Which records link a symbol to a particular context? | Counts and original evidence by occurrence and artefact |
| `build` and the paired benchmark | Does adding known context help identify the symbol in a new crop? | Proportion of validation crops whose predicted label matches the reviewed ID |

Neither workflow establishes that a sign originated in a particular place. To test whether PictoGlyph can infer a missing place, hide it and its proxies from the inputs, predict on separate artefacts and compare with independently reviewed locations. Report that score separately.

## Review the source

`archaeological_cohort` accepts an **existing reviewed observation release** made by `pictoglyphml.experiments.release release`: its `observations.jsonl` and `manifest.json` must have intact hashes, reviewed boxes and rights, and `review_gate_passed=true`. The observation export itself has `training_approved=false`; it does not authorize model fitting. The new worksheet requires a separate explicit training decision and independently reviewed label **for each selected crop**. Do not mark source-provided, unverified catalogue codes as approved labels. Supply the original source image root used by the export. The tool checks source bytes and writes frozen RGB PNG crops with fresh checksums. It never crops or evaluates reserved test observations.

The `template` command creates two **empty, unapproved** CSV worksheets. Keep the `occurrence_id` and `revision_sha256` columns as generated. Select only development crops you have actually approved in `decisions.csv`. For each chosen row, supply a label, label reviewer and evidence, `training_approved=true`, `near_duplicates_reviewed=YES`, duplicate review evidence, and the matching declared duplicate cluster/sequence from `holdout.csv` where applicable. Fill the holdout worksheet **for every observation, including test**: reviewer, evidence and `near_duplicates_reviewed=YES` must reflect a real review. Use the same cluster/sequence key whenever images are related, even across sources. Leave cluster/sequence empty only when a review found no such relation. Any known cross-partition cluster or sequence stops the build. The tool cannot discover undeclared aliases or near duplicates; carry out that review before accepting the worksheet.

An observation can pass its review while the original sign crop still has status `PENDING`. Worksheets containing these crops have two additional blank columns. To select a pending crop, inspect its bounding box and supply `crop_reviewed=YES` and `crop_evidence` for that revision. Leave out crops you have not reviewed. Existing worksheets remain usable for crops reviewed upstream.

The paired model uses observation assertions marked `VERIFIED` or `SOURCE_RECORDED` with a source. It takes location from `place`, material from `material`, route from `trade_routes` and the signed date interval from `date_from` and `date_to`. Each supplied context row needs `context_reviewer` and `context_evidence`. Reviewers check that the values were available at prediction time, use one category per field and exclude anything that reveals the label. Missing assertions stay missing. The paired benchmark needs each field represented in training and some validation context. The lookup works with partial metadata.

The source split determines the benchmark split. `reference` becomes `train`, `validation` stays validation and `test` stays reserved. The builder checks artefacts, inscriptions, source groups, image checksums, crop bytes and declared duplicate clusters and sequences.

## Prepare the worksheets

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
```

Complete the reviews above before continuing. Keep the same WSL shell for the following commands.

## Look up a symbol

The lookup uses only the selected, explicitly approved reference rows. It checks the release, revisions, labels, evidence and declared partition boundaries without opening any images or fitting a model. Validation and test examples never contribute to the counts. The index does not enter the model. This command can run even when there is too little context for the paired benchmark.

```bash
mountpoint -q /mnt/i || exit 1
python -m "$LAB.archaeological_cohort" associations --observations "$OBS" \
  --decisions "${RUN}-decisions.csv" --holdout-audit "${RUN}-holdout.csv" \
  --output "${RUN}-symbols"
read -r -p "Reviewed symbol ID from the label column: " SYMBOL
python -m "$LAB.archaeological_cohort" lookup --index "${RUN}-symbols" --symbol "$SYMBOL" --evidence
```

Omit `--evidence` for a shorter summary. To find signs by material or place, filter the `field` and `value` columns in `symbol_metadata.csv`. The `scope` column separates assertions about the particular sign (`occurrence`) from the surrounding record (`observation`). A sign appearing ten times on one object counts as ten occurrences and one artefact. These counts describe the selected collection. They are neither probabilities nor counts of independent historical sources.

The summary keeps sourced `VERIFIED` and `SOURCE_RECORDED` values separate. Multiple recorded values remain visible. Check the original date pair on each occurrence before interpreting intervals. The evidence file `symbol_evidence.jsonl` also preserves uncertain claims, model suggestions, review decisions, source assertions and the original metadata at both levels. The summary excludes those uncertain claims, suggestions and missing values. A symbol can have evidence records with no summarised fields. `index.json` records checksums, which the lookup checks against both outputs.

## Run the recognition comparison

```bash
mountpoint -q /mnt/i || exit 1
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
