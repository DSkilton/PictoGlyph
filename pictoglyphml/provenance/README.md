# Capturing PictoGlyph experiments

The supported development runners record their own evidence from Python 3.11 onwards. No service, database or network connection is needed for capture. A separate command prepares model decisions for ProvenanceGraph.

## What gets recorded

Each new run writes a private `provenance/start.json` after input preparation and before training or scoring. It records a run ID, UTC time, dataset and code fingerprints, settings, seeds, environment and the selection rule. `provenance/finish.json` links to that plan and records the outcome, elapsed time, measurements and file digests. Capture never changes the training rule.

| Entry point | Behaviour |
| --- | --- |
| `pg_observation_learning` | Captures deterministic baselines, learned comparisons and per-seed time. Records best validation MRR or the final epoch according to the actual checkpoint rule. |
| `run_modality_fusion` | Captures each fixed-budget comparison, including the combined pilot's subdirectories. Flags limited metadata diversity and ineffective shuffles. |
| `pg_context_ablation` | Records the best MRR checkpoint used for evaluation, even when training runs for the full budget. Reports changes in reference and validation shuffles. |
| `mmm_context_ranking`, `mmm_context_sensitivity`, `mmm_moe` | Distinguishes a fixed setting and expert comparison from a validation grid search. Records the grid, tie rule and selected weight for the search. |

Verify the files for a run from the repository root with

```bash
python -B -m pictoglyphml.provenance verify runs/observations
```

Verification exits successfully only for a completed capture with matching recorded files. Review any warnings even when the hashes match. The historical audit also checks receipts when present. A Python exception or interruption leaves a failure or interruption record without the exception text. A process killed before the final write leaves an incomplete run. Errors before capture starts may leave no receipt. Use a fresh output for a new run.

Keep the complete output directory private. Raw data, reviewer names, command lines and credentials do not belong in receipts. The underlying experiment files may contain sensitive fields. A local hash detects changes against the saved reference. It cannot establish a trusted timestamp or prove authenticity if someone rewrites the entire directory. Preserve a separate copy of the start digest when independent evidence matters.

## Running from another checkout

Use the absolute path of `capture_experiment.py` on this branch from the experiment's normal working directory. This preserves the child's imports. The launcher waits for a foreground command and records a separate attempt. The child must write a development `summary.json`. This example runs entirely on synthetic ranks included in the fixture code.

```bash
python -B capture_experiment.py run --capture example-attempt --output example-results \
  --input ranks=pictoglyphml/provenance/example.py --code pictoglyphml/provenance/example.py --seed 17 \
  -- python -B -m pictoglyphml.provenance.example example-results
python -B capture_experiment.py verify example-attempt --output example-results
```

For another experiment, replace the fixture with the real entry point, repeat `--input role=file` for each manifest or input, and supply `--config file`, `--seed N` and `--criteria file` where applicable. Both parent directories must exist. Give the child its normal arguments after `--`, including its output location. The launcher fingerprints the declared inputs, code, configuration and command. It records the launcher's environment and the hashes of the child's summary and available run, progress and status reports. It cannot determine undeclared inputs or prove that a child applied a policy. Pass an actual foreground process, since a background submission alone has no finished output.

Use a fresh `--capture` for each attempt. When resuming an existing output, pass `--resume` before the separator as well as any resume option needed by the child. A paused run can exit zero and still be recorded as `PAUSED`. Archive the old progress report before resuming if you need to recheck the previous attempt. An unchanged prior summary cannot establish a new completion.

## Try it with synthetic scores

From the PictoGlyph repository root, choose a fresh output directory and run

```bash
python -m pictoglyphml.provenance demo demo-provenance
```

The demonstration uses invented ranks for 10 validation queries. Its example rule requires mean reciprocal rank (MRR) of at least 0.5, with top-1 accuracy breaking a tie. MRR rewards relevant matches appearing near the top of the list.

| Model | MRR | Result |
| --- | ---: | --- |
| Joint | 0.82500 | Selected |
| Late fusion | 0.73500 | Eligible, ranked lower |
| Visual | 0.64375 | Eligible, ranked lower |
| Context and layout | 0.38750 | Below threshold |

The generated folder contains a sample run, a policy, two revision manifests and `export/decision.json`. The example uses fictional source and version IDs, timestamps and runtime. The selection is labelled `SIMULATION`. These scores say nothing about the accuracy of a trained PictoGlyph model.

## Recording a real comparison

1. Decide the model eligibility rules, thresholds and seed protocol before inspecting scores. Keep an independently dated copy. Use an approved source and a reviewed development split. Save the ordered criteria as a JSON array. A sample rule is `[{"metric":"mrr","direction":"MAXIMISE","threshold":0.5}]`.
2. Add `--provenance-criteria criteria.json` to the usual [observation learning experiment](../experiments/pg_observation_learning.py). Without it, a new comparison remains exploratory and cannot produce a selection decision. This option declares an eligibility rule for a later decision. It does not select a winner, replace checkpoint selection or run the final evaluation.
3. Prepare the two manifests for a specific seed. For example, with a local development run in `runs/observations` use

```bash
python -m pictoglyphml.provenance prepare runs/observations revisions-17 --seed 17
```

4. Register the exact bytes of `revisions-17/dataset.json` and `revisions-17/result.json` as dataset and output revisions in the evidence store. Bind the dataset to its documented source. Keep the returned artifact IDs, version IDs and SHA-256 hashes. Reformatting either file changes its identity. The underlying dataset, model weights and full experiment configuration stay in their controlled locations.
5. For a captured comparison, `revisions-17/run.json` supplies the measured `runId`, `seed`, `wallTimeMillis`, `environmentSha256`, `criteriaDefinedAt` and `criteria`. Use these fields unchanged in a private decision policy. The recorded criteria time is the time of capture. Set `occurredAt` to the actual decision time, at or after `finishedAt`. The revision manifest binds the start and outcome digests. Keep `finishedAt` and those two digests outside the policy. Supply the real source, licence, IDs and registration details using the schema below. Export to a fresh directory with

```bash
python -m pictoglyphml.provenance export runs/observations evidence-17 --policy policy-17.json
```

6. Validate `evidence-17/decision.json` in the receiving system. A ProvenanceGraph checkout with the schema-1 importer can run `./gradlew importDecision --args="/absolute/path/to/decision.json"`. Validation does not persist the decision. A write requires a separately configured store, explicit append and an approved licence. Use the same evidence and decision ID for a retry. Use a new ID for a correction.
7. Repeat for every planned seed, even when a model loses. This is a per-seed comparison. Keep the aggregate results and uncertainty estimates alongside it. Never pick the best seed to represent the experiment.

### Policy fields

| Field | Meaning |
| --- | --- |
| `experimentId`, `runId`, `decisionId`, `actorId` | Opaque codes. Give each selection a unique decision ID. |
| `seed`, `wallTimeMillis`, `environmentSha256` | The configured integer seed, measured duration in milliseconds and digest of the retained environment manifest. |
| `sourceId`, `licence` | The actual registered source and approved licence code. Rights approval happens separately. |
| `dataset`, `output` | Each contains `artifactId`, `versionId` and `sha256` from step 4. |
| `criteriaDefinedAt`, `occurredAt` | UTC timestamps ending in Z, with up to six fractional digits. Record the actual rule definition and decision times. |
| `criteria` | Ordered list of objects with `metric`, `direction` and `threshold`. Every limit is inclusive. |
| `claimKind` | `MEASUREMENT` for observed validation metrics or `SIMULATION` for invented inputs. |
| `review` | Use JSON null for automatic selection or a reviewed choice as described below. |

Use `MAXIMISE` with `mrr`, `top_1`, `top_5`, `top_10` or `macro_top_1` and a threshold between 0 and 1. Use `MINIMISE` with `top_score_tied_queries` and an integer maximum. Eligibility requires all thresholds. Compare eligible models in criterion order, then ascending model ID for a complete tie. Without a documented override, no decision is written if all models fail.

A review supplies `action` (`APPROVED` or `OVERRIDDEN`), `selectedId`, `reviewerSha256` (digest of an opaque reviewer reference) and `reason` (`DOMAIN_REVIEW`, `SAFETY`, `COST` or `REPRODUCIBILITY`). Approval confirms the automatic winner. An override records a different choice and preserves the displaced winner. Authenticate the reviewer separately.

### Scope and safeguards

- Supported candidates are visual, context with layout, joint, late fusion and optional joint attention. The layout-only and shuffled ablations remain in the result manifest as controls. They cannot win. Separate modality-fusion reports, baseline-only runs and held-out evaluations are outside this format.
- The adapter requires the explicit development embedding flag `test_vectors_excluded: true`. It checks split membership, reviewed relevance, model sets, query counts, top-k bounds, per-seed files and summary statistics. Older runs without the flag are rejected. An evaluation manifest blocks export even if the summary says validation. Do not edit old evidence to bypass checks.
- The dataset manifest fingerprints the source observations, embedding inputs, reviewed index and relevance file. The output binds the dataset digest, configuration, exact comparison file and measured scores. Each parameter digest identifies the model name, seed and configuration fingerprint. The model version and code revision identify the recorded observation-learning implementation. Preserve model weights and their checksums separately.
- Policy and output files may contain sensitive research metadata. Keep them private. Never put names, credentials, prompts or paths in identifiers. Only approved fields and digests cross the boundary. Hashes can still link records. This does not authenticate inputs, prove policy preregistration or establish a historical interpretation.

## Auditing historical records

Run a read-only check on an experiment directory or on one or more archives. Use Python 3.11 or later from the repository root.

```bash
python -B -m pictoglyphml.provenance audit runs/example
python -B -m pictoglyphml.provenance audit archive/experiments mirror/experiments --specialist specialist_evidence.json --output private-audit
```

The first command prints JSON to stdout. The second creates a new private directory containing `audit.json` and a Git ignore file. The parent directory must exist. Keep this output outside the input trees and out of source control. It includes relative run names and digests. No network, training, model deserialisation, database connection or decision export occurs.

The scan looks for `summary.json` in the supplied directories and up to three levels below them. It skips linked and hidden subdirectories. An evaluation manifest blocks descent. Pass equivalent archive roots to compare mirrors. Each copy is checked separately. Matching relative names count once when summary digests, checked evidence and outcomes agree. Differences are reported as `conflict` and excluded from verified totals. Individual run directories use their folder names as keys.

| Evidence | Checks performed |
| --- | --- |
| Observation learning | Reviewed development split, configured seed comparisons and aggregate scores |
| Modality fusion | Parent declarations, validation membership, context links, shuffle counts, per-seed scores and saved cosine rankings. Ranks beyond the displayed candidates use the saved first rank. |
| MMM validation | Output digests, paired predictions and retrieval scores. A recorded sensitivity choice is checked against its existing rule. |
| Older pilots and ablations | Seed coverage and arithmetic of reported means and deviations only |
| Restoration recognition | Case ledger, saved top-1 predictions, paired changes and aggregates. Top-5 uses reported values. |
| Optional specialist report | Source hashes and reconstructed report rows. The gate experiment can also be in an `annotations` directory next to `experiments`. Absolute source paths in the report are ignored. |

`verified` applies only to the checks above. Prediction and ranking totals count saved rows across methods and seeds. They can repeat a query. A successful command means the scan finished. Inspect `totals.statuses`, per-record warnings and the separate specialist results for exceptions. Protected, frozen and post-hoc records are set aside. Unrecognised summaries and parent containers are inventoried as `unassessed`. Missing or malformed evidence, inconsistent data and conflicting mirrors do not contribute to verified metric totals.

The audit cannot establish independent preregistration, usage rights, registered revisions or import authority. Preserve explicit negative declarations and provisional status. Never turn this report into a retrospective decision policy.

## Tests

```bash
python -m unittest discover -s pictoglyphml/experiments/tests -p "test_provenance_*.py"
```

These tests use the Python standard library. The demo digest test checks the same bytes consumed by the Java interoperability test. Run `python -B -m unittest discover -s pictoglyphml/experiments/tests -p "test_mmm_capture.py"` for the additional NumPy integration tests with simulated expert training.
