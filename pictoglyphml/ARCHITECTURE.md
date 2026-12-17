# Python research architecture: stages 4 and 5 candidate

| Package | Responsibility |
|---|---|
| `datasets` | Acquisition, cohorts, release preparation and review |
| `models` | Reusable neural network architectures |
| `preprocessing` | Image preparation |
| `training` | Optimisation, callbacks, specialist training, sequence pilot and queue |
| `evaluation` | Controlled retrieval, cross-validation, robustness and ablation |
| `knowledge_graph` | Evidence, versioning, linguistic candidates and review |
| `analysis` | Statistical analysis, embedding geometry and projection policy |
| `reporting` | Research figures and visualisations |
| `monitoring` | Metrics, run registry and resource monitoring |
| `experiments` | Existing experiment-specific implementations and orchestration |
| `operations` | Historical maintenance utilities and explicitly invoked CLI entrypoints |
| `research` | Research catalogue and dashboard |
| `service` | API integration |

This is an incremental refactor, not a completed architectural redesign. The experiment package still contains research-specific implementations. Distinct scientific protocols, legacy reconciliation versions and source fingerprints are deliberately retained. No live graph, queue, dataset or checkpoint is changed. Historical runs must use their original code; new source fingerprints require review before training.

## Stages 4 and 5: embedding and configuration consolidation

- `configuration.learning` and `configuration.ingestion` own the existing learning and ingestion constants. Defaults are unchanged. The older module names delegate to the same implementations, rather than duplicate constants.
- `embeddings` owns multiscript image embedding, observation-crop embedding and permission-gated embedding workflows. The former module names are compatibility entrypoints for historical commands. The existing frozen image encoder source and its profile identity remain unchanged; its preprocessing differs from the observation crop encoder and the service encoder and must not be combined without a controlled comparison.
- Shared profile construction and unit-vector validation remove repeated implementations while retaining per-workflow dimensionality policies. Source fingerprints include the new dependencies; old approved jobs must not be silently re-approved, and old resumable inference outputs must use their original code.
- `operations.dependency_audit` performs a static AST review without importing research modules. It identifies internal imports, direct cycles, core-to-experiment dependencies, and identical top-level function bodies as review candidates. It does not establish dynamic import compatibility or semantic equivalence. Retain scientific variants unless their behaviour and fingerprints can be independently validated.

The standalone FastAPI service keeps its existing configuration and import boundary. Java, React, deployment entrypoints and live integration remain to be verified. No historical queue or dataset approval is migrated by this change.
