# Recording PictoGlyph model selection

This optional Python 3.11+ command reads completed observation-learning development reports. It writes local files that an experiment store such as ProvenanceGraph can validate. Training, final evaluation, the web application and the database run independently of this command.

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

1. Decide the model eligibility rules, thresholds and seed protocol before inspecting scores. Keep an independently dated copy. Use an approved source and a reviewed development split.
2. Run the usual [observation learning experiment](../experiments/pg_observation_learning.py). Use its development output directory containing `configuration.json`, `vector_index.json`, `summary.json` and every configured `seed-N/comparison.json`.
3. Prepare the two manifests for a specific seed. For example, with a local development run in `runs/observations` use

```bash
python -m pictoglyphml.provenance prepare runs/observations revisions-17 --seed 17
```

4. Register the exact bytes of `revisions-17/dataset.json` and `revisions-17/result.json` as dataset and output revisions in the evidence store. Bind the dataset to its documented source. Keep the returned artifact IDs, version IDs and SHA-256 hashes. Reformatting either file changes its identity. The underlying dataset, model weights and full experiment configuration stay in their controlled locations.
5. Use the demo policy as a field guide. Create a private `policy-17.json` with the actual identifiers, digests, policy and times listed below. Do not copy the demo values into historical evidence. Export to a fresh directory with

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

## Tests

```bash
python -m unittest discover -s pictoglyphml/experiments/tests -p "test_provenance_*.py"
```

The tests use only the Python standard library. The demo digest test checks the same bytes consumed by the Java interoperability test.
