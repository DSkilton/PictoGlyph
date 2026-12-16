# Local staging and go-live gates

This is an isolated, loopback-only staging deployment, not production. Registration/email delivery are disabled, TLS cookies are intentionally disabled only for localhost testing, and no Cloudflare tunnel exists. Never expose this configuration externally. The earlier compose.collaboration.yml scaffold is not needed when running this integrated stack; do not run both on the same port.

## Start locally

Use Docker Compose v2 from Linux/WSL. From repository root:

```sh
export COLLAB_SECRET_DIR="$HOME/.config/pictoglyph-collaboration/staging-secrets"
bash infrastructure/collaboration/create-local-secrets.sh
docker compose -f compose.collaboration.staging.yml config --quiet
docker compose -f compose.collaboration.staging.yml up --build -d
docker compose -f compose.collaboration.staging.yml ps
curl --fail http://127.0.0.1:8088/api/auth/csrf
```

Open http://127.0.0.1:8088. Do not open a router port or run a public tunnel. Reuse the existing secrets when restarting (the generator refuses to overwrite files). The secret directory is mode 0700; files are mode 0444 only because Compose file secrets must be readable by non-root container UIDs. The directory must remain private and outside the Git working tree. Production must use an appropriate secrets manager and reviewed secret permissions.

Only NGINX publishes a loopback port. The backend uses a non-root container and restricted database role. Migration, publication, export and operator roles are separated. The collaboration DB is a dedicated PostgreSQL cluster, not the research DB. No private image or dataset directories are mounted. Dockerfiles whitelist the relevant build contexts. Image tags are staging choices, not reviewed/pinned production digests.

## Operator and publication

```sh
docker compose -f compose.collaboration.staging.yml run --rm operator help
docker compose -f compose.collaboration.staging.yml run --rm operator accounts-pending
```

The local operator approves exact institutional domains with explicit evidence, verifies researcher affiliation and independently approves accounts after mailbox verification, assigns/revokes reviewer roles, and suspends accounts. No public admin API exists. Only the trusted host operator may run these commands; restrict Docker access and use a separate identity/account for production operations. For multiple operators, add identifiable MFA-protected administrative actions before deployment.

The publisher/exporter services are available via explicit operations profile or direct compose run. Pass only a rights-reviewed manifest through a narrowly scoped read-only mount, with its independently checked hash. For exports, use a new dedicated write directory and a UID with permission to create the file. Never mount the research volume. Export is checksummed but not yet signed; authenticate transfer and validate each source revision before any private import. Do not automatically merge data or train on contributions.

## Backup and recovery

Use a private backup folder outside Git, restrictive permissions, encryption and off-machine retention. Example local backup:

```sh
umask 077
docker compose -f compose.collaboration.staging.yml exec -T database pg_dump -U collaboration_owner -d pictoglyph_collaboration -Fc > "$HOME/collaboration-backup.dump"
```

Test restoration in a new isolated disposable PostgreSQL cluster before relying on backups. Never restore over the private research database. Store and protect role/secrets recovery information separately. Stop local staging without deleting data using compose down (not down -v).

## Hard launch gates

- Owner confirms host (VPS preferred long term), hostname, DNS and public reverse proxy (or optional tunnel); production config must retain loopback-only origin, secure HTTPS cookies, trusted real-IP/rate limiting, request size limits, no Vite dev server, no internal route, no public DB/ML endpoint.
- Approve exact academic domains and reviewer selection; verify sender/SMTP TLS, account recovery and institutional approval; approve local-operator-only administration or implement MFA-protected named administrators.
- Review dependency support and vulnerabilities, pin image/action digests, run security scans and independent authorization tests; add browser accessibility and E2E checks.
- Review GDPR/data-controller obligations, privacy/retention/erasure procedures, rights clearance for metadata and each thumbnail, contributor licensing, and institutional ethics/consent before studying participants.
- Establish signed/checksummed export, conflict-aware private import, tested backup/restore, operational monitoring, secure logs and incident response.
- Review real publication manifest, staging results and frozen MSc dataset invariants. Obtain explicit owner authorization before enabling registration, public routes, emails, external users or DNS changes.

No go-live approval has been granted by the mere existence of this code.

## Laptop-only synthetic reviewer

From the repository root in WSL/Linux with Docker Compose, run:

```sh
bash infrastructure/collaboration/start-local-reviewer.sh
```

This starts a separate Compose project named `pictoglyph-collaboration-laptop-review` with its own database volume and secrets, creates a synthetic reviewer, and checks login and reviewer access before printing the password. It does not enrol a real academic or send email. It needs port 8088 available; stop other collaboration staging stacks first if necessary, without deleting their data. Re-running reuses existing secrets and the fixture account, and never resets its password. It does not seed any published observations or pending contributions. Do not use this project for external deployment or real academic data.

To use the combined local UI in Windows PowerShell, set `$env:PICTOGLYPH_COLLABORATION_STAGING = '1'` before `npm run dev` in pictoglyphui. Open http://127.0.0.1:3000 and choose Academic. The standalone staging portal at http://127.0.0.1:8088 also works independently. Stop this particular stack using the same secret directory and `docker compose -p pictoglyph-collaboration-laptop-review -f compose.collaboration.staging.yml down` (without -v).

## Preparing external access

See [ACCESS.md](ACCESS.md) for the OVH/Caddy deployment plan. The opt-in compose.collaboration.access.yml overlay binds only 127.0.0.1:8090, enables secure cookies and keeps registration disabled. Local staging remains on 8088; do not run it on the OVH host's occupied 8088. It is not a go-live configuration by itself. Complete the external access gates before creating a published route.
