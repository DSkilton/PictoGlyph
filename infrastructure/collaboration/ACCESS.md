# Academic pilot: OVH access readiness

Preparation only. The existing OVH VPS has 4 vCPUs, approximately 2.5 GiB available RAM and 47 GB free disk in the owner's 2026-12-16 inspection. Teesside Bytes already uses Caddy on public ports 80/443 and a loopback gateway on 8088. Reuse the host; no Cloudflare subscription or tunnel is required. No actual DNS, Caddy, firewall, host or account changes are performed here.

## Architecture and ports

Browser -> HTTPS Caddy on OVH -> loopback NGINX 127.0.0.1:8090 -> isolated academic Spring Boot 8089 -> isolated PostgreSQL 5432.

Keep Teesside Bytes on 8088, SSH on its existing port, local laptop staging on 8088, React development on 3000/3010, and the AI machine's research, ML and sign-review services unchanged. Only Caddy accepts public web traffic. Neither database nor private API needs a public port. Do not add UFW rules for 8090, 8089 or 5432. Docker's published-port behaviour is not a substitute for loopback binding.

The academic-only build serves approved, rights-cleared snapshots. Keep the private research DB, ingestion, ML, preview account and sign review out of this deployment. Future AI processing can use scoped outbound authenticated requests to a job API; do not mount private datasets or expose the research DB.

## Local configuration verification

Use Docker Compose 2.24.4 or newer (the port list uses !override so that 8088 is replaced rather than appended). From the repository root on the VPS:

```sh
export COLLAB_SECRET_DIR="$HOME/.config/pictoglyph-collaboration/pilot-secrets"
docker compose -p pictoglyph-academic-pilot -f compose.collaboration.staging.yml -f compose.collaboration.access.yml config --quiet
docker compose -p pictoglyph-academic-pilot -f compose.collaboration.staging.yml -f compose.collaboration.access.yml config --format json | python3 -c 'import json,sys; print(json.load(sys.stdin)["services"]["gateway"]["ports"])'
sudo ss -ltn '( sport = :8090 )'
```

Expect only 127.0.0.1:8090 -> 8080 in the rendered Compose config and no existing listener on 8090 before deployment. The overlay fixes the gateway port independently of COLLAB_LOCAL_PORT. It enables secure cookies, leaves registration disabled and does not change the local staging defaults. Use a fresh project and secrets; never reuse the synthetic laptop reviewer project or the research DB. A fresh secret directory can be created with create-local-secrets.sh after approval. Build images off the VPS if possible; measure CPU, RAM and disk during testing before setting resource limits or admitting users.

## Caddy and DNS (not activated)

The owner intends to register pictoglyph.co.uk. The proposed academic hostname is academic.pictoglyph.co.uk; ownership and DNS are not yet verified. Caddyfile.example contains the proposed site block. Do not activate it until approval and all launch gates are satisfied. Back up the existing Caddyfile and preserve both Teesside Bytes site blocks. Once all launch gates are complete, set the chosen DNS record to the VPS, add the new site block pointing to 127.0.0.1:8090, validate the full file with `sudo caddy validate --config /etc/caddy/Caddyfile --adapter caddyfile`, then reload with `sudo systemctl reload caddy`. Verify both existing sites and the new site. Caddy handles HTTPS automatically with valid DNS and public connectivity. Do not publish a route merely to test local configuration.

## Before opening academic access

- Confirm a tested off-host backup/restore for existing services, review pending security updates and arrange a maintenance restart without interrupting Teesside Bytes unexpectedly.
- Preserve UFW default-deny inbound and key-only SSH; confirm provider firewall and Docker bindings. Consider SSH brute-force protection. Do not change the SSH port or firewall without a tested recovery path.
- Registration remains disabled; verify institutional domains, mailbox verification, operator approval, password recovery and account suspension. Implement and verify MFA or an equivalent independent invitation-only access gate before external academic use. No shared or synthetic accounts.
- Validate HTTPS session cookies, CSRF, authorization, independent review, sanitized logging, request limits and caching. NGINX currently limits authentication by immediate peer IP: behind Caddy this may group users. Keep the conservative limit until trusted client-IP forwarding is explicitly configured and tested; never trust arbitrary client forwarding headers.
- Verify dependency updates and image pinning, security tests, rights clearance, privacy/retention, ethics, backup/recovery and signed or authenticated contribution transfers. No external launch until approved.

## Acceptance and rollback

Confirm that the origin is unreachable off-host on 8090, and that only approved accounts can see catalogue records. Check that /research/observations, /api/observations, /api/admin, /api/ingestion, /api/review and /__preview/sign-review are unavailable. Test direct API access, roles, self-review rejection, account suspension and HTTPS sign-in/out. Confirm Teesside Bytes still works.

For rollback, remove only the new Caddy site block, validate and reload; stop only the pilot Compose project using both configuration files and the same secret directory. Do not use down -v. Preserve data and audit records.

Cloudflare remains an optional future edge protection layer, not a prerequisite. No tunnel or paid service is configured.

References:
- https://docs.docker.com/reference/compose-file/merge/
- https://caddyserver.com/docs/quick-starts/https
- https://caddyserver.com/docs/caddyfile/directives/reverse_proxy

## Existing backup integration

See [BACKUP.md](BACKUP.md). Reuse the verified Teesside Bytes Windows/Restic arrangement with a separate PostgreSQL export key and snapshot tag. Do not install a second Restic repository or backup scheduler on the VPS merely because restic is absent there. Verify the existing job is still healthy before extending it.

## Runtime recovery and bounded logs

The pilot overlay enables `unless-stopped` for the database, backend and gateway only and sets Docker local-driver log rotation (10 MB per file, three files per service). The one-shot migration job remains non-restarting. Apply the changed overlay during a private maintenance window; Compose may recreate containers, but must preserve the named database volume. Never use `down -v`. Docker restart policies are not a readiness guarantee: after any reboot verify database health, migration exit status, gateway and authenticated API readiness. Memory usage should be measured under representative load before enforcing resource caps. Do not add public Caddy access merely because private checks pass.


## Owner-only invitation pilot (SMTP-independent)

Keep Caddy basic authentication active. The default overlay still disables registration. Optional compose.collaboration.invitation.yml enables only exact-address, single-use invitations with 30-minute expiry, no public signup, and no password reset. The operator must independently deliver the code to the exact approved institutional mailbox (not chat, not a shared link). Possession of that code is the mailbox verification step; subsequent operator account approval remains required. Never issue codes for unverified institutional domains. Do not use this as a substitute for mandatory MFA or for public onboarding.

After updating the repository and taking a verified backup, run the existing Compose command with the additional -f compose.collaboration.invitation.yml overlay consistently. Build backend/gateway, stop only the backend/gateway, run the migrate service to successful completion, then start backend/gateway. Verify /api/auth/capabilities reports invitation via the authenticated HTTPS preview. Use operator institution-add <name> <exact-domain> <evidence> only for verified domains; then operator invitation-issue <exact-email> <mailbox-delivery-evidence>. Deliver the output code to that mailbox, do not paste it into logs/chat. The recipient registers on the website with their own password and invitation code. Use accounts-pending then account-approve <id> after checking the account. Real catalogue remains empty until a rights-cleared snapshot is imported. Disable invitation mode after the owner test. No SMTP credentials or Caddy secrets belong in Git.
