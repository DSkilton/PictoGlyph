# Local infrastructure scaffold (not a deployed portal)

Run from repository root after reviewing the Compose configuration. Docker Compose v2 is required.

Create a password file outside the repository, with restrictive permissions (Linux/WSL):

```sh
umask 077
mkdir -p "$HOME/.config/pictoglyph-collaboration"
openssl rand -hex 32 > "$HOME/.config/pictoglyph-collaboration/db-password"
export COLLAB_DB_PASSWORD_FILE="$HOME/.config/pictoglyph-collaboration/db-password"
docker compose -f compose.collaboration.yml config --quiet
docker compose -f compose.collaboration.yml up -d
curl --fail http://127.0.0.1:8088/healthz
docker compose -f compose.collaboration.yml ps
```

The gateway serves a placeholder only, bound to IPv4 loopback; all other paths return 404. It has no route to the database or research services. PostgreSQL has no published port, uses a dedicated named volume and has no research data mount. No tunnel, API, SMTP, user accounts or training service is included. The database bootstrap owner is not intended as the future application account; create a least-privilege role in #56. Never run the stack with the private database volume or credentials.

Stop with `docker compose -f compose.collaboration.yml down` (do not use `-v` unless intentionally deleting the isolated data). Before any staging or public launch, complete #60, pin reviewed image digests, review network/firewall exposure, add tested backup/restore, TLS, and obtain owner approval.

This scaffold has not yet been run with Docker on the target machine.
