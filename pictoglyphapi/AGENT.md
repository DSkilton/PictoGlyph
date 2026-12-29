# How PictoGlyph builds an investigation

A prediction is a model output. An investigation is a saved, reviewable comparison of possible languages for the symbol. It can also return background evidence without suggesting any language.

```mermaid
flowchart TD
    Client["Researcher"] -->|"Request ranking"| Java["Java prediction controller"]
    Java --> ML["FastAPI · image neighbours"]
    ML --> Java
    Java --> History[("PostgreSQL predictions")]
    Client -->|"Investigate"| Agent["ContextAgent"]
    Agent --> Tools["AgentTool implementations"]
    History --> Tools
    Graph[("Records, images, places and routes")] --> Tools
    Tools -->|"Stored embeddings"| Sim["FastAPI · similarity"]
    Sim --> Evidence["Evidence with record IDs"]
    Tools --> Evidence
    Evidence --> Rank["Group by language and score"]
    Rank --> Memory[("Saved investigations")]
    Memory --> Client
```

## Try it locally

Use the [language stack](LANGUAGE.md) first. These example IDs must exist in the local development database.

```bash
curl -fsS -X POST http://127.0.0.1:8080/symbols/5/predict-language
curl -fsS -H 'Content-Type: application/json' http://127.0.0.1:8080/agent/investigate \
  -d '{"symbolId":5,"placeId":1,"question":"Which recorded languages have supporting neighbours?"}'
```

Use the returned investigation ID with `GET /agent/investigations/{id}`. The stored result includes the evidence available at the time. A later investigation can use a newer prediction. Earlier investigations stay unchanged and never become training labels automatically.

## How to read the evidence

- The latest compatible prediction supplies up to three candidate languages. The supporting symbol IDs, prediction ID, version and nearest distance explain each vote. The recorded label on the query symbol never selects its candidate.
- Only an association between the specific candidate language and the supplied place can supply place support. Unknown confidence is neutral. Merely calling at the same port does not establish a language link.
- The background graph follows the symbol's recorded language to up to 20 language–place records and 10 route stops per place. A second path follows an exact recorded image checksum to up to 20 assets, their inscription or other catalogue records, and the material field. A byte match makes an image connection only. Distinct artefact records remain separate.
- The optional `sources` array accepts up to 20 exact pairs such as `{"sourceId":"oracc","recordKey":"fixture"}`. Supported local namespaces are `cdli`, `cdli-live`, `ochre` and `oracc`. First ingest the original records through the protected research-record workflow. The agent looks them up locally. It reports missing records explicitly. Requested comparisons never establish a symbol link or vote. No live external query runs here.
- When available, visual similarity uses the latest SigLIP baseline embedding and a bounded gallery drawn from the 2,000 most recent other embedding records for that version and profile. Python checks preprocessing and excludes duplicates. This is an exploratory display, outside the evaluation split and scoring logic. If the service cannot be reached the other tools still work.
- Read `records` as table names and row IDs. Paths in the graph follow stored links. The prediction tool lists its supporting records together. A suffix such as `#/archaeological_context/material` identifies the specific source field. Retrieve source URLs and original payloads through the local record ID.

## Scoring and uncertainty

The ranking starts from the neighbour vote share `v`. Let `s` be the strongest candidate-specific supporting context and `c` the strongest explicit challenge, with zero for missing evidence. The score is `(v + 0.10 × (1 − v) × s) × (1 − 0.10 × c)`. The 10% adjustment is a provisional review heuristic. Scores are uncalibrated, need not sum to one and should never be presented as probabilities of a decipherment. Duplicating a reason cannot increase its influence. Ties retain equal scores and use language ID for consistent display. General background and absent results carry no vote. If there is no valid ranking, the response asks for more evidence with zero confidence.

## Checks

The [stack check](../tools/check_language_stack.py) uses synthetic labels and vectors, a local record for each archive, and a temporary PostgreSQL database. It verifies image matches, a material path, a route path, a missing service, two candidate-specific explanations, and retrieval of the original saved result. Archive adapters still need checks against real records from each source.
