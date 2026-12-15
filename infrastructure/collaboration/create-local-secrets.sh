#!/usr/bin/env bash
set -euo pipefail
: "${COLLAB_SECRET_DIR:?Set COLLAB_SECRET_DIR to a new private directory outside the repository}"
umask 077
mkdir -p "$COLLAB_SECRET_DIR"
chmod 700 "$COLLAB_SECRET_DIR"
for name in owner runtime publisher exporter operator; do
  if [[ -e "$COLLAB_SECRET_DIR/$name" || -L "$COLLAB_SECRET_DIR/$name" ]]; then
    printf 'Refusing to overwrite existing secret: %s\n' "$name" >&2
    exit 1
  fi
done
for name in owner runtime publisher exporter operator; do
  (set -o noclobber; printf '%s' "$(openssl rand -hex 32)" > "$COLLAB_SECRET_DIR/$name")
  chmod 444 "$COLLAB_SECRET_DIR/$name"
done
printf 'Created local staging secrets in the private directory. Never commit these files.\n'
