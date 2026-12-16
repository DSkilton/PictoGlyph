#!/bin/bash
set -euo pipefail
[[ $# -eq 0 ]] || { echo 'No arguments accepted' >&2; exit 2; }
[[ ${EUID} -eq 0 ]] || { echo 'Requires the dedicated export privilege' >&2; exit 2; }
export PATH=/usr/bin:/bin
unset DOCKER_HOST DOCKER_CONTEXT DOCKER_CONFIG DOCKER_TLS_VERIFY DOCKER_CERT_PATH
project=pictoglyph-academic-pilot
ids=$(/usr/bin/docker ps --no-trunc --filter "label=com.docker.compose.project=$project" --filter "label=com.docker.compose.service=database" --filter status=running --format '{{.ID}}')
[[ "$ids" =~ ^[a-f0-9]{64}$ ]] || { echo 'Expected exactly one running academic pilot database' >&2; exit 1; }
healthy=$(/usr/bin/docker inspect --format '{{.State.Health.Status}}' "$ids")
[[ "$healthy" == healthy ]] || { echo 'Academic database is not healthy' >&2; exit 1; }
exec /usr/bin/docker exec "$ids" pg_dump --format=custom --no-password --username=collaboration_owner --dbname=pictoglyph_collaboration
