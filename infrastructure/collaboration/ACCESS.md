# Academic pilot: external access readiness

Status: preparation only. No public hostname, DNS record, tunnel, mail sender, account or paid subscription is created by this change.

## Minimal architecture

Approved browser -> Cloudflare Access (identity and MFA) -> Cloudflare Tunnel (validated Access application token) -> loopback NGINX gateway -> isolated academic Spring Boot API -> isolated PostgreSQL.

The gateway serves the academic-only production build. The private research UI, Vite preview, import token, Python reviewer, ML API, private database and research file system must not be reachable from this hostname. Only rights-cleared published snapshots may enter the academic database. Academic submissions are separately reviewed and exported; they never directly update private research or training data.

Prefer an existing separately maintained VPS if there is sufficient capacity, otherwise consider a dedicated local deployment on the AI machine for a small pilot. Confirm host, operational owner, available resources and domain first. Hosting the portal on a VPS avoids granting the external gateway a route to the AI machine and avoids GPU workloads affecting availability. Neither approach needs a publicly exposed PostgreSQL port.

## Cost and accounts

Cloudflare's published Zero Trust free plan currently lists 50 users, no SLA and limited log retention. Use a domain already owned if appropriate; otherwise domain registration/renewal is a separate expense. NGINX, Docker Engine on Linux, Spring Boot and PostgreSQL need no new application hosting subscription. Existing server, electricity, backup storage, domain and mail costs are not assumed to be zero.

Keep both access layers initially: exact-email allowlist and MFA at Cloudflare, approved accounts and researcher/reviewer roles in PictoGlyph. Do not treat a Cloudflare email header as proof of academic affiliation or permission. No wildcard academic domains, anonymous access, shared accounts or automatic reviewer assignment. Real accounts require approved institutional domains, verified mailboxes and operator approval. Keep registration disabled until the SMTP/approval/recovery workflow has been tested. Never use the synthetic laptop account for external access.

## Configure only after owner approval

1. Choose a hostname, e.g. academic.example.org, using a domain controlled by the project owner. Confirm the deployment host, DNS impact and privacy obligations.
2. Enable MFA on the Cloudflare administrative account. Select the free Zero Trust plan and create a self-hosted Access application protecting the entire intended hostname **before** creating a public tunnel route.
3. Use an exact-email invitation list, require MFA where supported by the selected identity provider/plan, default-deny all others, and use a short session lifetime. Verify MFA enforcement with actual users. Do not create bypass rules or public path overrides.
4. Create a new, remotely managed named Tunnel on the chosen host. Keep its token in host-only secret storage, outside Git and shell history. Use a supported, reviewed cloudflared version. The host connector should forward only to http://127.0.0.1:8088 (if cloudflared is installed on that same host). Enable Protect with Access with the correct team and application audience. Never point the tunnel to port 3000, 3010, 8080, 8089, 8765, 8001 or 5432.
5. Configure the gateway and HTTPS session cookies. Start a fresh pilot Compose project with distinct secrets, storage and no fixture data. Do not run this alongside another gateway bound to port 8088. The access overlay is only preparation, not permission to expose it. Establish trusted client-IP handling/rate limits before launch; the existing local NGINX limit may group tunnel traffic together and must not blindly trust forwarded headers. Ensure private/no-store responses are not cached by Cloudflare.
6. Complete rights, privacy/retention, backup/restore, dependency/image review, and account enrolment and recovery checks. Test all negative and positive access cases from outside the host before inviting users.

## Local configuration verification (no external launch)

From repository root on Linux/WSL with Compose v2, use a distinct secret directory and project. The local test reviewer script is not suitable for the pilot.

```sh
export COLLAB_SECRET_DIR="$HOME/.config/pictoglyph-collaboration/pilot-secrets"
export COLLAB_LOCAL_PORT=8088
docker compose -p pictoglyph-academic-pilot -f compose.collaboration.staging.yml -f compose.collaboration.access.yml config --quiet
```

This checks configuration only. Do not use the command to start a public service until prerequisites are met. Generate new private secrets through the existing create-local-secrets.sh only on the chosen host. HTTPS secure cookies are intentionally incompatible with ordinary non-HTTPS pilot login testing; use existing local staging for local HTTP tests.

## Acceptance and rollback

- Uninvited identity denied at Cloudflare, even when accessing API URLs directly. Test valid/invalid Access tokens and MFA. Verify direct origin is unreachable off-host and no bypass is possible.
- Invited identity still needs an approved PictoGlyph account. Unauthenticated requests receive no catalogue data. Researcher cannot review; reviewer cannot review their own submission. Suspending an account removes application access. Revoking Cloudflare access removes edge access.
- Confirm /research/observations, /api/observations, /api/admin, /api/ingestion, /api/review and /__preview/sign-review are unavailable. No private API, database, ML, review or Vite ports exposed.
- Check secure HttpOnly session cookies, CSRF, caching, rate limits, protected secrets, and sanitized logs. Verify actual HTTPS login and logout in a browser.
- Confirm all published data is rights-cleared, restored backups work, and accepted contributions remain separate from canonical research.
- Emergency rollback: disable the published route or stop the tunnel and revoke its token if compromised; retain the deny-by-default Access policy. Stop the dedicated pilot stack without deleting its database volume. Rotate affected credentials and preserve relevant logs securely.

References (checked 2026-12-16):
- https://www.cloudflare.com/plans/zero-trust-services/
- https://developers.cloudflare.com/cloudflare-one/access-controls/applications/http-apps/self-hosted-public-app/
- https://developers.cloudflare.com/tunnel/reference/origin-parameters/
- https://developers.cloudflare.com/cloudflare-one/access-controls/policies/mfa-requirements/
- https://developers.cloudflare.com/tunnel/get-started/
