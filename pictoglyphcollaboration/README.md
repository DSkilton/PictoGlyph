# Collaboration backend foundation

This is an isolated Spring Boot application in the PictoGlyph repository, not a replacement for pictoglyphapi. It does not scan private ingestion, research-import or training controllers. It initially denies every HTTP request. No production or public deployment is configured.

Use the existing Gradle wrapper from repository root:

```sh
./pictoglyphapi/gradlew -p pictoglyphcollaboration test
```

Tests require Java 21 and Docker for the PostgreSQL Testcontainers test. Flyway migration V1 is confined to the separate collaboration database. Runtime migrations are disabled by default. A controlled migration runner/account and restricted runtime grants are still required before starting an application against the database. Do not use the research DB, the database owner as runtime credentials, or enable a public bind address.

The published observation is a snapshot of the source ID, revision and hashes, sanitized metadata, citation and rights clearance. It has no internal file paths or training permissions. Imported image bytes require a separate rights evidence record and checksum verification by the publication service. Staged releases are sealed before exposure; withdrawn releases must be excluded by all API queries. Database checks supplement, but do not replace, application authorization, review-state transition checks, account lifecycle validation and image rights verification.

The Spring Boot version currently matches the private API. Review supported versions and dependency security before staging. No SMTP, account provisioning, sessions, catalogue or review endpoints are implemented yet.
