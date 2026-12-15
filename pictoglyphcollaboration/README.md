# Collaboration backend foundation

This is an isolated Spring Boot application in the PictoGlyph repository, not a replacement for pictoglyphapi. It does not scan private ingestion, research-import or training controllers. It exposes an explicitly allowlisted session-authenticated academic API and denies other routes. No production or public deployment is configured.

Use the existing Gradle wrapper from repository root:

```sh
./pictoglyphapi/gradlew -p pictoglyphcollaboration test
```

Tests require Java 21 and Docker for the PostgreSQL Testcontainers test. Flyway migration V1 is confined to the separate collaboration database. Runtime migrations are disabled by default. A controlled migration runner/account and restricted runtime grants are still required before starting an application against the database. Do not use the research DB, the database owner as runtime credentials, or enable a public bind address.

The published observation is a snapshot of the source ID, revision and hashes, sanitized metadata, citation and rights clearance. It has no internal file paths or training permissions. Imported image bytes require a separate rights evidence record and checksum verification by the publication service. Staged releases are sealed before exposure; withdrawn releases must be excluded by all API queries. Database checks supplement, but do not replace, application authorization, review-state transition checks, account lifecycle validation and image rights verification.

The Spring Boot version currently matches the private API. Review supported versions and dependency security before staging. Email verification and password reset are implemented as opt-in flows. Registration and sending mail are disabled by default. The portal uses exact approved institution domains, BCrypt, single-use SHA-256 digests, session cookies and CSRF protection. Account approval is independent of email verification; administrative endpoints remain denied until the MFA and provisioning workflow is implemented. The published catalogue, draft contributions, revision history, submission and independent review endpoints are implemented; deployment and integration approval remain pending.

## Authentication contract

Use same-origin requests. Obtain a CSRF token from GET /api/auth/csrf, submit it in the returned header, and obtain a fresh token after successful login or logout. POST /api/auth/login accepts form fields username and password. All state-changing operations require CSRF. GET /api/auth/me returns the caller's profile and roles.

Registration requires COLLAB_REGISTRATION_ENABLED=true, COLLAB_MAIL_FROM and configured SPRING_MAIL_HOST/SMTP credentials with TLS. Leave this disabled until rate limits, administrator provisioning/MFA, verified sender, privacy, backups and external security tests are completed. Tokens are sent only by configured mail and never stored as plaintext. No academic institution or account is auto-approved. No admin endpoint is enabled; bootstrap and account approval must be implemented as a controlled operator procedure before the beta. Test fixtures are not production credentials.

## Publication and contributions

Prepare an explicitly reviewed JSON manifest with releaseKey, sourceVersion and observations. Each observation contains sourceObservationId, sourceRevision, sourceSha256, cropSha256, sourceCitation, rightsEvidence and metadataAssertions. Optional human-readable scriptKey, scriptName, languageName and symbolCode may be included. Optional image contains sha256, rightsEvidence and dataBase64 (PNG bytes, at most 2 MB). Metadata assertions allow only approved fields, values, status, evidence and optional scope; do not include private reviewer strings, local paths, raw source records or personal data. The operator must independently clear metadata and image redistribution rights. Syntactic validation is not legal clearance.

Validate offline first (example paths, no production data):

```sh
./pictoglyphapi/gradlew -p pictoglyphcollaboration publicationImport -PpublicationMode=validate -PpublicationManifest=/private/release.json -PpublicationSha256=<reviewed-sha256>
```

Import uses an explicitly authorized operator account supplied as COLLAB_PUBLISH_DB_URL, COLLAB_PUBLISH_DB_USER, COLLAB_PUBLISH_DB_PASSWORD and refuses any database named other than pictoglyph_collaboration. Set publicationMode=import only after rights approval. Import is transactional and seals a versioned release; it is never an HTTP endpoint.

GET /api/catalogue/observations supports releaseId, afterId, limit, script and missingField. The latest published release is selected by default; subsequent pages can pin releaseId. A missing field means no verified or source-recorded non-null assertion in the published snapshot. GET /api/catalogue/observations/{id} and /{id}/image require an active authenticated account and published release. Image bytes are checksum-verified.

POST /api/contributions creates a draft with observationId, sourceRevision, field and draft (proposedValue, rationale, confidence, citations). POST /api/contributions/{id}/revisions requires expectedVersion and draft. Submit and withdraw accept expectedVersion. GET /api/contributions/mine is scoped to the caller. GET /api/reviews/pending and POST /api/reviews/{id}/decision require REVIEWER or ADMIN role, expectedVersion, decision and reason. A reviewer cannot review their own contribution. Approved contributions are not automatically canonical metadata or approved training data.

Offline contributionExport accepts -PreleaseKey and -PexportFile, with separate COLLAB_EXPORT_DB_* read-only credentials. It exports accepted assertions and evidence with source revision, hashes, actor IDs and reviewer reasoning to a new JSON file, prints SHA-256, and does not mutate the private database. The checksum detects corruption but does not prove authenticity; authenticated transfer, signed manifests, export audit and a conflict-aware private import procedure remain release gates.
