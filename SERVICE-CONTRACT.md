# Local service and PostgreSQL contract

## Python service

Run from `pictoglyphml/service` in Python 3.11 or later. Follow the [service setup](pictoglyphml/service/README.md) for dependencies, model registration and the approved training IDs.

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8001
```

Check liveness from another shell with `curl --fail http://127.0.0.1:8001/health`. Expect HTTP 200 and `{"status":"ok"}`. A running API may have no language index. In that case `POST /predict/language` returns 503. The [Java API](pictoglyphapi/LANGUAGE.md) submits a stored symbol's path and ID to the prediction service. Only the Java API writes prediction history. The user interface should send symbol IDs to Java and keep server paths private.

## Database

Java 21 and Spring Boot use PostgreSQL. The development bootstrap creates the core tables from JPA mappings. Then apply the versioned [PostgreSQL scripts](pictoglyphapi/sql) in numeric order on a fresh core schema. The first script creates immutable observation revisions. The second seeds the review catalogue. The third links recorded experiments to observations. Do not rerun the first migration over an existing schema.

```mermaid
erDiagram
    LANGUAGE ||--o{ SYMBOL : labels
    LANGUAGE ||--o{ LANGUAGE_SCRIPT : attested
    SCRIPT ||--o{ LANGUAGE_SCRIPT : written
    SYMBOL ||--o{ PREDICTION : receives
    LANGUAGE ||--o{ PREDICTION : proposed
    MODEL_VERSION ||--o{ PREDICTION : generates
    LANGUAGE ||--o{ LANGUAGE_PLACE : recorded
    PLACE ||--o{ LANGUAGE_PLACE : locates
    PLACE ||--o{ PORT : contains
    PLACE ||--o{ ROUTE_STOP : hosts
    TRADE_ROUTE ||--o{ ROUTE_STOP : visits
    TRADE_ROUTE ||--o{ ROUTE_LEG : connects
    ROUTE_STOP ||--o{ ROUTE_LEG : endpoints
    RESEARCH_SOURCE_RECORD ||--o{ RESEARCH_IMAGE_ASSET : documents
    RESEARCH_IMAGE_ASSET ||--o{ INSCRIPTION_OBSERVATION : contains
    INSCRIPTION_OBSERVATION ||--o{ OBSERVATION_REVISION : preserves
```

The diagram describes the verified subset. A route leg has separate start and end stops. The historical `lang_place` requirement corresponds to `language_place`. The earlier trade-good tables are absent and need an explicit scope decision. The observation catalogue keeps scripts distinct from languages even where older language records contain a display name for the script.

## Verification boundary

The [disposable stack check](tools/check_language_stack.py) starts PostgreSQL on loopback, checks the foreign keys after SQL 001–003 and runs the language round trip. It exercises the development bootstrap. Issue #38 covers a migration-only installation from an empty database, including how to upgrade existing installations. An ORM update alone cannot establish that upgrade path.
