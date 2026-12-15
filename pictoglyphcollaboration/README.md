# Collaboration backend foundation

This is an isolated Spring Boot application in the PictoGlyph repository, not a replacement for pictoglyphapi. It does not scan private ingestion, research-import or training controllers. It exposes an explicitly allowlisted session-authenticated academic API and denies other routes. No production or public deployment is configured.

Use the existing Gradle wrapper from repository root:

```sh
./pictoglyphapi/gradlew -p pictoglyphcollaboration test
```

Tests require Java 21 and Docker for the PostgreSQL Testcontainers test. Flyway migration V1 is confined to the separate collaboration database. Runtime migrations are disabled by default. A controlled migration runner/account and restricted runtime grants are still required before starting an application against the database. Do not use the research DB, the database owner as runtime credentials, or enable a public bind address.

The published observation is a snapshot of the source ID, revision and hashes, sanitized metadata, citation and rights clearance. It has no internal file paths or training permissions. Imported image bytes require a separate rights evidence record and checksum verification by the publication service. Staged releases are sealed before exposure; withdrawn releases must be excluded by all API queries. Database checks supplement, but do not replace, application authorization, review-state transition checks, account lifecycle validation and image rights verification.

The Spring Boot version currently matches the private API. Review supported versions and dependency security before staging. Email verification and password reset are implemented as opt-in flows. Registration and sending mail are disabled by default. The portal uses exact approved institution domains, BCrypt, single-use SHA-256 digests, session cookies and CSRF protection. Account approval is independent of email verification; administrative endpoints remain denied until the MFA and provisioning workflow is implemented. No catalogue or contribution endpoints exist yet.

## Authentication contract

Use same-origin requests. Obtain a CSRF token from GET /api/auth/csrf, submit it in the returned header, and obtain a fresh token after successful login or logout. POST /api/auth/login accepts form fields username and password. All state-changing operations require CSRF. GET /api/auth/me returns the caller's profile and roles.

Registration requires COLLAB_REGISTRATION_ENABLED=true, COLLAB_MAIL_FROM and configured SPRING_MAIL_HOST/SMTP credentials with TLS. Leave this disabled until rate limits, administrator provisioning/MFA, verified sender, privacy, backups and external security tests are completed. Tokens are sent only by configured mail and never stored as plaintext. No academic institution or account is auto-approved. No admin endpoint is enabled; bootstrap and account approval must be implemented as a controlled operator procedure before the beta. Test fixtures are not production credentials.
