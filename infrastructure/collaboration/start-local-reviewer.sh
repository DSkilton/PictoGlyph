#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
export COLLAB_SECRET_DIR="$HOME/.config/pictoglyph-collaboration/laptop-review-secrets"
export COLLAB_LOCAL_PORT=8088
project=pictoglyph-collaboration-laptop-review
compose=(docker compose -p "$project" -f compose.collaboration.staging.yml)
if [[ ! -d "$COLLAB_SECRET_DIR" ]]; then
  bash infrastructure/collaboration/create-local-secrets.sh
fi
for name in owner runtime publisher exporter operator; do
  [[ -f "$COLLAB_SECRET_DIR/$name" && ! -L "$COLLAB_SECRET_DIR/$name" ]] || { echo "Missing or invalid secret: $name" >&2; exit 1; }
done
"${compose[@]}" config --quiet
"${compose[@]}" up --build -d
base=http://127.0.0.1:8088
ready=false
for attempt in $(seq 1 90); do
  if curl -fsS "$base/api/auth/csrf" >/dev/null 2>&1; then ready=true; break; fi
  sleep 2
done
[[ "$ready" == true ]] || { echo 'Local staging failed to become ready; inspect Docker Compose logs.' >&2; exit 1; }

# A synthetic account for this dedicated laptop-only staging project.
# Never use this fixture as proof of real academic affiliation.
credential="$COLLAB_SECRET_DIR/local-reviewer-password"
if [[ ! -e "$credential" ]]; then
  (set -o noclobber; openssl rand -hex 24 > "$credential")
fi
[[ -f "$credential" && ! -L "$credential" ]] || exit 1
password="$(cat "$credential")"
[[ "$password" =~ ^[0-9a-f]{48}$ ]] || { echo 'Invalid fixture password file' >&2; exit 1; }
db=("${compose[@]}" exec -T database psql -v ON_ERROR_STOP=1 -U collaboration_owner -d pictoglyph_collaboration)
existing=$("${db[@]}" -At -c "SELECT count(*) FROM collaboration.user_account WHERE email='reviewer@example.ac.uk'")
if [[ "$existing" == 0 ]]; then
  domain=$("${db[@]}" -At -c "SELECT count(*) FROM collaboration.institution_domain WHERE domain='example.ac.uk'")
  if [[ "$domain" == 0 ]]; then
    "${compose[@]}" run --rm operator institution-add 'Local synthetic review institution' example.ac.uk 'Laptop-only synthetic fixture, no academic affiliation or email verification claimed'
  fi
  "${db[@]}" <<SQL
BEGIN;
CREATE EXTENSION IF NOT EXISTS pgcrypto;
WITH inserted AS (
    INSERT INTO collaboration.user_account(email,email_domain,institution_id,password_hash,email_verified_at,status)
    SELECT 'reviewer@example.ac.uk','example.ac.uk',institution_id,crypt('$password',gen_salt('bf',12)),now(),'PENDING_APPROVAL'
    FROM collaboration.institution_domain WHERE domain='example.ac.uk' AND approved
    RETURNING id
), profile AS (
    INSERT INTO collaboration.researcher_profile(account_id,display_name) SELECT id,'Local test reviewer' FROM inserted
)
INSERT INTO collaboration.user_role(account_id,role) SELECT id,'RESEARCHER' FROM inserted;
COMMIT;
SQL
fi
id=$("${db[@]}" -At -c "SELECT id FROM collaboration.user_account WHERE email='reviewer@example.ac.uk'")
[[ "$id" =~ ^[0-9]+$ ]] || { echo 'Fixture account was not created' >&2; exit 1; }
status=$("${db[@]}" -At -c "SELECT status FROM collaboration.user_account WHERE id=$id")
if [[ "$status" == PENDING_APPROVAL ]]; then "${compose[@]}" run --rm operator account-approve "$id"; fi
roles=$("${db[@]}" -At -c "SELECT count(*) FROM collaboration.user_role WHERE account_id=$id AND role='REVIEWER'")
if [[ "$roles" == 0 ]]; then "${compose[@]}" run --rm operator reviewer-add "$id"; fi
# Verify the generated credentials through the real session/CSRF API.
jar=$(mktemp)
trap 'rm -f "$jar"' EXIT
csrf=$(curl -fsS -b "$jar" -c "$jar" "$base/api/auth/csrf" | python3 -c 'import json,sys; print(json.load(sys.stdin)["token"])')
code=$(printf '%s' "$password" | curl -sS -b "$jar" -c "$jar" -H "X-CSRF-TOKEN: $csrf" --data-urlencode 'username=reviewer@example.ac.uk' --data-urlencode 'password@-' -o /dev/null -w '%{http_code}' "$base/api/auth/login")
[[ "$code" == 204 ]] || { echo 'Fixture login failed; no credentials confirmed.' >&2; exit 1; }
curl -fsS -b "$jar" "$base/api/reviews/pending" >/dev/null
printf '\nLocal synthetic reviewer verified.\nEmail: reviewer@example.ac.uk\nPassword: %s\nPortal: %s\n' "$password" "$base"
printf 'Password file: %s\nNo real academic account has been created. Keep this stack local.\n' "$credential"
