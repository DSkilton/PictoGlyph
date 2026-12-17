# PictoGlyph integration and architecture handover

## Scope and system boundaries

Stage 6 documents the actual Stage 4–5 candidate, Stage 7 introduces isolated integration checks, and Stage 8 provides a controlled Git handover. No new database migrations, API route changes, scientific defaults, graph updates or training approvals are introduced. The frontend gains a validated loopback-only Java port override for disposable deployment; the default remains port 8080. The Git ignore rule now explicitly includes the Python model architecture package while retaining ignored model artifacts. The original working tree remains the executable source for ongoing and historical experiments.

```mermaid
flowchart LR
    U[React/Vite UI] -->|Local observation proxy| A[Spring Boot API]
    A -->|JPA / SQL| DB[(PostgreSQL)]
    A -->|ML processing contract| S[FastAPI service]
    S --> E[Embedding encoder]
    R[Research acquisition and manifests] --> D[Frozen dataset releases]
    D --> T[Training queue]
    T --> M[PyTorch models]
    M --> V[Evaluation and reporting]
    V --> K[(Versioned SQLite evidence graph)]
    D --> K
    K --> H[Human review]
    H --> N[Candidate assertions for next revision]
    N -. reviewed evidence only .-> D
```

The final feedback arrow describes the intended reviewed workflow, not an automatic production write-back. Research artifacts and live queue state are external to Git. PostgreSQL is the application store; the SQLite graph is a research evidence snapshot. A graph containing validation/test labels or predictions is not a training feature store.

## Python dependency boundaries

```mermaid
flowchart TD
    X[experiments] --> T[training]
    X --> EV[evaluation]
    X --> D[datasets]
    X --> A[analysis]
    T --> M[models]
    M --> C[configuration]
    EV --> E[embeddings]
    E --> C
    K[knowledge_graph] --> K1[versioning and review]
    O[operations] --> T
    O --> D
    O --> K
    R[reporting] --> A
    S[service] --> E1[Service-specific encoder contract]
```

This is a responsibility diagram, not an exhaustive import graph. `operations.dependency_audit` generates the AST-based dependency report. Legacy entrypoints under `experiments` and `training` intentionally delegate to relocated modules; the frozen encoder remains in `experiments/image_augmentation.py` to preserve its historical identity. Some experiment implementations remain in the experiment package. Configuration is consolidated for the learning and ingestion workflows, not for every service setting.

## Research graph physical schema

```mermaid
erDiagram
    NODE ||--o{ EDGE : source
    NODE ||--o{ EDGE : target
    NODE {
        string id PK
        string kind
        string properties
    }
    EDGE {
        string id PK
        string source FK
        string relation
        string target FK
        string properties
    }
```

The `properties` columns contain JSON serialized as text. Node and edge kinds are application-level conventions. A graph version manifest records parent and evidence fingerprints. The graph files themselves stay outside the repository. Historical snapshots must remain immutable; corrections create a child snapshot. Keep evaluation evidence separate from training-eligible assertions.

## Queue and model lifecycle

```mermaid
sequenceDiagram
    participant R as Researcher
    participant Q as Persistent queue
    participant V as Release validator
    participant L as Shared GPU locks
    participant W as Training worker
    R->>Q: Add planned experiment
    R->>V: Review release, audit, and checksums
    V-->>Q: Approval bound to inputs and code
    W->>Q: Select approved job
    W->>L: Acquire shared locks
    W->>V: Verify approval and fingerprints
    W->>W: Train and write checkpoint/evidence
    W-->>Q: Record completion or interruption
    W-->>L: Release locks
```

The diagram expresses the safety invariants, not exact method call order. A refactor changes source hashes; never rewrite the historical approval record to make it pass. Review new releases under the new implementation. Preserve the original checkout and frozen evidence. See the release package README for the staged validation and Git handover.

## Integration checks

- Python: full named regression suite, AST dependency report, synthetic CNN and hybrid forward/backward pass, vector checks and FastAPI route/health/authentication smoke tests. No real research images used.
- Frontend: Node tests (both `.js` and `.cjs`), production build using the locked dependencies. No live server is started.
- Java: Gradle wrapper tests, isolated Testcontainers PostgreSQL tests; no production database or OpenAI calls. Testcontainers must actually execute the database tests to pass the gate. Missing Docker/JDK/wrapper dependencies must be resolved, not marked as passes.
- GPU: explicit separate run after active training ends; shared GPU locks; synthetic model forward/backward and pinned offline cached SigLIP2 inference. No download, queue mutation or live database access. This does not establish numerical equivalence of all historical models.
- Git: verify expected source hashes, compare original working-tree snapshot for drift, verify validation evidence, stage only reviewed paths, commit manually, and optionally create a bundle. No automatic merge or checkout switch. A local bundle is not a deployment.

The separate disposable deployment suite runs FastAPI, the Spring Boot JAR and Vite preview on non-production loopback ports, applies existing SQL to a newly created PostgreSQL container and compares UI proxy results with the Java API. It checks health, authentication, scripts and empty observations, not Java-triggered model inference or migration of existing data. No production services are started or stopped. Production cutover remains a manual step after review and backups. Do not run `docker compose up` from the candidate against the existing named production-style container or volume. Never start workers against the live queue until all affected jobs are reviewed against the new code.
