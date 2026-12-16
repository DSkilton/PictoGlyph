#!/usr/bin/env bash
set -euo pipefail
[[ "${CI:-}" == true && "${GITHUB_ACTIONS:-}" == true ]] || { echo 'CI-only disposable fixture test'; exit 1; }
project="pictoglyph-collaboration-ci-${GITHUB_RUN_ID}-${GITHUB_RUN_ATTEMPT}"
work="$(mktemp -d)"
export COLLAB_SECRET_DIR="$work/secrets"
export COLLAB_LOCAL_PORT=18088
compose=(docker compose -p "$project" -f compose.collaboration.staging.yml)
cleanup() {
  "${compose[@]}" logs --no-color --tail=70 || true
  "${compose[@]}" down -v --remove-orphans || true
  rm -rf "$work"
}
trap cleanup EXIT
bash -n infrastructure/collaboration/pg-academic-export.sh
bash infrastructure/collaboration/create-local-secrets.sh
"${compose[@]}" config --quiet
"${compose[@]}" up --build -d
base=http://127.0.0.1:18088
for attempt in $(seq 1 60); do
  if curl -fsS "$base/api/auth/csrf" >/dev/null 2>&1; then break; fi
  sleep 2
done
curl -fsS "$base/api/auth/csrf" >/dev/null
test "$(curl -s -o /dev/null -w '%{http_code}' "$base/api/catalogue/observations")" = 401
test "$(curl -s -o /dev/null -w '%{http_code}' "$base/research/observations")" = 404
for path in /api/observations /api/admin /api/ingestion /api/review /__preview/sign-review; do
  test "$(curl -s -o /dev/null -w '%{http_code}' "$base$path")" = 404
done
"${compose[@]}" -f compose.collaboration.access.yml config --format json | python3 -c 'import json,sys; c=json.load(sys.stdin); s=c["services"]; assert str(s["backend"]["environment"]["COLLAB_COOKIE_SECURE"]).lower()=="true"; assert str(s["backend"]["environment"]["COLLAB_REGISTRATION_ENABLED"]).lower()=="false"; p=s["gateway"]["ports"]; assert len(p)==1 and p[0].get("host_ip")=="127.0.0.1" and str(p[0]["published"])=="8090" and str(p[0]["target"])=="8080"; assert all(not x.get("ports") for n,x in s.items() if n!="gateway"); assert c["networks"]["data"]["internal"]; assert all(s[n]["restart"]=="unless-stopped" and s[n]["logging"]["driver"]=="local" and s[n]["logging"]["options"]=={"max-size":"10m","max-file":"3"} for n in ("database","backend","gateway")); assert s["migrate"]["restart"]=="no"'
status=$(curl -sS -o /dev/null -w '%{http_code}' -H 'Content-Type: application/json' -d '{}' "$base/api/auth/register")
echo "Missing-CSRF registration response: $status"
test "$status" = 403
curl -fsS "$base/api/auth/capabilities" | python3 -c 'import json,sys; assert json.load(sys.stdin)["registrationMode"]=="disabled"'
"${compose[@]}" run --rm operator institution-add 'CI fixture institution' example.ac.uk 'Synthetic CI domain; no email delivery'
invite_output=$("${compose[@]}" run --rm operator invitation-issue invited@example.ac.uk 'Synthetic CI; never delivered')
invite_code="$(printf '%s\n' "$invite_output" | tail -1)"
test "${#invite_code}" = 43
"${compose[@]}" exec -T database psql -At -U collaboration_owner -d pictoglyph_collaboration -c "SELECT count(*) FROM collaboration.account_invitation WHERE email='invited@example.ac.uk' AND consumed_at IS NULL" | grep -qx 1
"${compose[@]}" exec -T database psql -v ON_ERROR_STOP=1 -U collaboration_owner -d pictoglyph_collaboration <<'SQL'
CREATE EXTENSION IF NOT EXISTS pgcrypto;
INSERT INTO collaboration.user_account(email,email_domain,institution_id,password_hash,email_verified_at,status)
SELECT email,'example.ac.uk',d.institution_id,crypt('fixture passphrase',gen_salt('bf',12)),now(),'PENDING_APPROVAL'
FROM collaboration.institution_domain d CROSS JOIN (VALUES ('researcher@example.ac.uk'),('reviewer@example.ac.uk')) v(email)
WHERE d.domain='example.ac.uk';
INSERT INTO collaboration.researcher_profile(account_id,display_name) SELECT id,'CI fixture' FROM collaboration.user_account;
INSERT INTO collaboration.user_role(account_id,role) SELECT id,'RESEARCHER' FROM collaboration.user_account;
SQL
researcher_id=$("${compose[@]}" exec -T database psql -At -U collaboration_owner -d pictoglyph_collaboration -c "SELECT id FROM collaboration.user_account WHERE email='researcher@example.ac.uk'")
reviewer_id=$("${compose[@]}" exec -T database psql -At -U collaboration_owner -d pictoglyph_collaboration -c "SELECT id FROM collaboration.user_account WHERE email='reviewer@example.ac.uk'")
"${compose[@]}" run --rm operator account-approve "$researcher_id"
"${compose[@]}" run --rm operator account-approve "$reviewer_id"
"${compose[@]}" run --rm operator reviewer-add "$reviewer_id"
python3 - "$work/release.json" <<'PY'
import json, sys
from pathlib import Path
record={"sourceObservationId":42,"sourceRevision":2,"sourceSha256":"a"*64,"cropSha256":"b"*64,"scriptKey":"egyptian-hieroglyphic","scriptName":"Egyptian hieroglyphic","sourceCitation":"Synthetic CI fixture","rightsEvidence":"Synthetic metadata, no image","metadataAssertions":[]}
Path(sys.argv[1]).write_text(json.dumps({"releaseKey":"fixture","sourceVersion":"ci","observations":[record]}))
PY
chmod 444 "$work/release.json"
digest="$(sha256sum "$work/release.json" | cut -d' ' -f1)"
"${compose[@]}" run --rm -v "$work/release.json:/manifest.json:ro" publisher import /manifest.json "$digest"
csrf() { curl -fsS -b "$1" -c "$1" "$base/api/auth/csrf" | python3 -c 'import json,sys; print(json.load(sys.stdin)["token"])'; }
login() {
  token="$(csrf "$1")"
  test "$(curl -sS -b "$1" -c "$1" -H "X-CSRF-TOKEN: $token" --data-urlencode "username=$2" --data-urlencode 'password=fixture passphrase' -o /dev/null -w '%{http_code}' "$base/api/auth/login")" = 204
}
write_json() {
  token="$(csrf "$1")"
  curl -fsS -b "$1" -c "$1" -H "X-CSRF-TOKEN: $token" -H 'Content-Type: application/json' -d "$3" "$base$2"
}
touch "$work/researcher.jar" "$work/reviewer.jar"
login "$work/researcher.jar" researcher@example.ac.uk
login "$work/reviewer.jar" reviewer@example.ac.uk
observation="$(curl -fsS -b "$work/researcher.jar" "$base/api/catalogue/observations?missingField=material" | python3 -c 'import json,sys; rows=json.load(sys.stdin)["observations"]; assert len(rows)==1; print(rows[0]["id"])')"
draft="$(write_json "$work/researcher.jar" /api/contributions "{\"observationId\":$observation,\"sourceRevision\":2,\"field\":\"material\",\"draft\":{\"proposedValue\":\"limestone\",\"rationale\":\"Synthetic test\",\"confidence\":\"MODERATE\",\"citations\":[{\"citation\":\"Synthetic source\",\"locator\":\"p.1\"}]}}")"
id="$(python3 -c 'import json,sys; print(json.load(sys.stdin)["id"])' <<<"$draft")"
write_json "$work/researcher.jar" "/api/contributions/$id/submit" '{"expectedVersion":0}' | python3 -c 'import json,sys; assert json.load(sys.stdin)["state"]=="SUBMITTED"'
test "$(curl -sS -b "$work/researcher.jar" -o /dev/null -w '%{http_code}' "$base/api/reviews/pending")" = 403
write_json "$work/reviewer.jar" "/api/reviews/$id/decision" '{"expectedVersion":1,"decision":"ACCEPTED","reason":"Independent CI fixture"}' | python3 -c 'import json,sys; assert json.load(sys.stdin)["state"]=="ACCEPTED"'
mkdir "$work/export"
"${compose[@]}" run --rm --user "$(id -u):$(id -g)" -v "$work/export:/out" exporter fixture /out/contributions.json
python3 - "$work/export/contributions.json" <<'PY'
import json,sys
with open(sys.argv[1]) as f: export=json.load(f)
assert len(export["contributions"])==1
assert export["contributions"][0]["proposedValue"]=="limestone"
assert export["contributions"][0]["review"]["decision"]=="ACCEPTED"
PY
permissions=$("${compose[@]}" exec -T database psql -At -U collaboration_owner -d pictoglyph_collaboration -c "SELECT has_column_privilege('pictoglyph_collaboration_app','collaboration.user_account','approved_at','UPDATE'),has_table_privilege('pictoglyph_collaboration_app','collaboration.published_observation','UPDATE'),has_table_privilege('pictoglyph_collaboration_exporter','collaboration.user_account','SELECT')")
test "$permissions" = 'f|f|f'
"${compose[@]}" exec -T database pg_dump -U collaboration_owner -d pictoglyph_collaboration -Fc > "$work/restore.dump"
"${compose[@]}" exec -T database createdb -U collaboration_owner pictoglyph_collaboration_restore_ci
"${compose[@]}" exec -T database pg_restore -U collaboration_owner -d pictoglyph_collaboration_restore_ci --no-owner --no-privileges < "$work/restore.dump"
test "$("${compose[@]}" exec -T database psql -At -U collaboration_owner -d pictoglyph_collaboration_restore_ci -c "SELECT count(*) FROM collaboration.metadata_contribution WHERE state='ACCEPTED'")" = 1
test "$("${compose[@]}" exec -T database psql -At -U collaboration_owner -d pictoglyph_collaboration_restore_ci -c "SELECT jsonb_array_length(metadata_assertions) FROM collaboration.published_observation WHERE source_observation_id=42")" = 0
echo 'Isolated staging smoke test and disposable restore passed'
