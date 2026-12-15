# Academic collaboration beta

Integration branch: `feature/academic-collaboration`. Base audit: `c4c4932fecee459099220cb551f74ef14791699d`.

## Boundaries

The academic portal may run on the AI PC initially, or on the VPS later. It must use a separate collaboration database, a rights-reviewed publication snapshot, separate credentials and network. Never expose the private ingestion, observation import, embedding or training endpoints. No public deployment, tunnel, DNS, emails or invitations until owner approval and release checks. Training approval remains separate from metadata review.

## Reuse audit

- `pictoglyphapi/src/main/java/com/pictoglyph/pictoglyphapi/observation/InscriptionObservation.java`: observation IDs, revisions, SHA-256, geometry, structured assertions and training eligibility boundary.
- `ObservationService.java`: transaction, optimistic revision check and original image checksum verification. Keep internal; portal receives only published DTOs.
- `ObservationRepository.java`: JSONB assertions, crop persistence and rights context. Reuse export mapping, not direct access to the private database.
- `ObservationDraft.java`: bounded assertion payload and vocabulary. Reuse validation concepts, but derive contributor/reviewer from authenticated identity rather than a submitted reviewer string.
- `ObservationController.java`, `ObservationEmbeddingController.java`, `ReviewedObservationImportController.java`: internal token-gated APIs. Do not forward or share their tokens with researchers.
- `pictoglyphapi/sql/001_observation_foundation.sql` and `ObservationMigrationTest.java`: append-only revisions and PostgreSQL tests. Keep collaboration migrations separate.
- Existing Spring Boot 3.3.5/Java 21 Gradle, JDBC/JPA, validation, JUnit and Testcontainers. Security and explicit migration runner still required. Production must not use development credentials, schema auto-update or seed settings.
- `pictoglyphui/` is the existing React 19/Vite 7/Tailwind application. Reuse catalogue, crop, assertion, provenance and layout patterns in `src/App.jsx`, `src/styles.css`, and existing frontend tests. `observationProxy.js` and `vite.config.js` intentionally proxy localhost read-only calls with a private import token; never use that proxy or its token in the academic deployment. Build a separate public entry point with a session-authenticated API client.

The public backend must have an explicit allowlisted controller boundary and no private ingestion/training component scanning. A separate small Spring Boot application in this repository is the preferred isolation boundary, sharing publication DTOs and validation patterns rather than running the private API in public mode.

## Ticket sequence

| Issue | Branch suffix | Deliverable |
|---|---|---|
| #55 | 55-infrastructure | Isolated local-only stack and architecture |
| #56 | 56-schema | Versioned schema, publication contract and constraints |
| #57 | 57-authentication | Academic domain allowlist, email verification, approval, roles, sessions |
| #58 | 58-contributions | Catalogue, suggestions, evidence, reviews, controlled export |
| #59 | 59-frontend | Researcher, reviewer and administration UI |
| #60 | 60-release | Staging, rights, privacy, security, backups, deployment gates |
| #61 | 61-beta | Closed cohort, feedback and evaluation |

Each branch uses prefix `feature/academic-collaboration-`. PRs target the integration branch only. Rebase dependent branches on merged integration work before implementing. Do not merge into main before owner review.

## Publication and contribution workflow

1. Private process selects only rights-cleared records and permitted thumbnails. Export stable observation ID, source revision and hashes, controlled metadata, citation and rights record; omit local paths, raw private metadata and secrets.
2. Import a versioned snapshot into the collaboration DB. Published records immutable; new revisions are a new release.
3. Verified, manually approved researcher submits a field-level assertion and evidence linked to the exact published revision.
4. Independent reviewer accepts, rejects or requests clarification. Preserve competing assertions and reasoning.
5. Export accepted contributions with authenticated actor IDs and checksummed manifest; private administrator validates and imports into new observation revisions after conflict/rights review. Never change a frozen training split or release automatically.

## Owner decisions needed before public staging

- Host PC versus VPS, hostname and DNS/Cloudflare account.
- Approved academic institutions/domains, first administrator, SMTP provider and email sender.
- Initial publication release, rights clearance, ethics/consent where appropriate, privacy/retention and contribution licence.
- Backup location and access policy, launch and invitations.

## Release criteria

No unapproved access, no private endpoints or paths, no self-review or client-supplied identity, rights checks, stale revision conflict, no cross-user data leakage, secure sessions and CSRF, rate limits, administrator MFA, tested backup/restore, frozen ML data unchanged. Staging and production remain off until approved.
