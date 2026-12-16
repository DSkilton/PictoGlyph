# Invitation-only academic access (proposed; not deployed)

The smallest acceptable pilot is one named Cloudflare Tunnel, one Access application covering the entire academic hostname, and the existing isolated NGINX/Spring Boot/PostgreSQL stack. Keep the private research API, sign review, Vite preview and ML services off the tunnel. Prefer a dedicated VPS for external collaborators; do not add external traffic to the AI machine while dissertation experiments are running. Publish only rights-cleared snapshots using the existing offline publisher.

## Prepare the origin

Choose an owner-approved hostname, e.g. academic.example.org (placeholder, not a configured domain). Use a distinct Compose project and fresh private secrets for the beta. Do not reuse the laptop synthetic reviewer or staging database. The secure-cookie overlay does not expose anything by itself.

From the repository root on the selected Linux host, after approval and prerequisite checks:

```sh
export COLLAB_SECRET_DIR="$HOME/.config/pictoglyph-collaboration/beta-secrets"
export COLLAB_LOCAL_PORT=8088
# First run only; never overwrite existing secrets.
bash infrastructure/collaboration/create-local-secrets.sh
docker compose -p pictoglyph-collaboration-beta -f compose.collaboration.staging.yml -f compose.collaboration.beta.yml config --quiet
# Start only after completing the local security and data-readiness checklist.
docker compose -p pictoglyph-collaboration-beta -f compose.collaboration.staging.yml -f compose.collaboration.beta.yml up --build -d
```

Do not start staging and beta on the same port. Only NGINX is published on 127.0.0.1:8088; no public listener, database port, or private research mount. Secure session cookies require browser HTTPS, so do not expect HTTP local sign-in to work in beta mode. Keep cloudflared on the same host as the loopback origin. No tunnel credential is stored in Git.

## Cloudflare dashboard (manual, after owner approval)

1. Protect the Cloudflare administrator account with MFA. Confirm that the selected domain is in the owner's Cloudflare account.
2. Create a self-hosted Access application for the entire academic hostname before adding any tunnel route. No path bypasses, wildcard allow rules or broad institutional-domain access. Allow explicitly named, approved email addresses; use an MFA-capable identity provider and enforce MFA for the pilot. Email OTP by itself is not MFA. Choose a short session duration, e.g. 8 hours.
3. Create a named, remotely managed tunnel and install its connector on the approved host. Keep the token in protected host configuration, not source control or shell transcripts. Never use a Quick Tunnel for the beta.
4. Add exactly one published application route to http://127.0.0.1:8088. Enable Protect with Access in the route settings, with the team's name and the exact Access application audience tag. This verifies the signed Access token before forwarding requests. Do not create a public A/AAAA record to the origin or open inbound router ports. TLS terminates at Cloudflare; loopback HTTP is acceptable only on this same trusted host.
5. Disable caching of the entire academic hostname; NGINX also sets Cache-Control: no-store. Keep existing request-size limits and authentication rate limits. The existing NGINX limiter may see a shared connector IP; do not trust arbitrary client-supplied forwarding headers. Review edge rate limiting and trusted real-IP handling before expanding the pilot.
6. Keep the Spring session/CSRF and reviewer permissions in place. Cloudflare is an outer access gate, not an academic identity or role provider. Initially this is two sign-ins. Never derive a reviewer role from a Cloudflare email header. Registration remains disabled until the verified email/account approval flow is ready.

Official references:
- https://developers.cloudflare.com/cloudflare-one/access-controls/applications/http-apps/self-hosted-public-app/
- https://developers.cloudflare.com/cloudflare-one/networks/connectors/cloudflare-tunnel/configure-tunnels/origin-parameters/
- https://developers.cloudflare.com/cloudflare-one/access-controls/policies/mfa-requirements/

## Release gates and acceptance checks

- Complete the security, rights, privacy/retention, ethics, dependency and backup/restore gates in STAGING.md. Pin reviewed image versions/digests. Confirm signed, authenticated transfer and conflict-aware contribution import before transferring real reviews.
- Decide how approved academic accounts will be provisioned and recovered. Current local operator supports approval of already verified accounts, not creation of real accounts without registration. Configure and test the verified SMTP/registration workflow under Access in a controlled environment before enabling it for collaborators. Do not use synthetic fixture accounts.
- From an unapproved device/account, verify the hostname and all API paths are denied at Access. From an approved device, verify MFA and signed-token validation; a valid Access session without an application session must still receive 401 on catalogue and review APIs.
- Verify application cookies are Secure, HttpOnly and SameSite=Strict over HTTPS, CSRF protection rejects unauthenticated writes, researchers cannot review, reviewers cannot review their own submissions, and suspended accounts lose access.
- Verify /research/observations, /api/observations, /api/state, /api/review, /api/admin, /__preview/sign-review, /docs and /actuator are unavailable; no private host ports or development bundles are externally accessible.
- Verify the public hostname is protected, content is not cached, unauthorized images are denied, logs contain no passwords/tokens, backups are encrypted and restoration has been tested. Review known vulnerabilities and browser E2E/accessibility.
- Start with only the owner using synthetic data in a separate approved test environment. Invite real collaborators and publish real snapshots only after explicit launch approval.

## Stop access

Disable the published tunnel route or stop the connector immediately; revoke Access sessions and remove affected email addresses as needed. Suspend affected application accounts through the local operator too. Stop the beta Compose project without deleting its volume. Investigate and restore as appropriate. Revoking only one of the two accounts is not a substitute for incident review.

No hostname, identity provider, account invitation, external connection, registration or publication is created by this change.
