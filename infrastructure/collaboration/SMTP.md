# Optional SMTP delivery for the academic owner preview

The application already issues one-use verification and password-reset codes. This overlay adds an explicit provider configuration for authenticated SMTP submission with required STARTTLS and hostname verification. It assumes the provider supports port 587 (or another STARTTLS submission port); implicit TLS on 465 or OAuth-only SMTP is not supported by this overlay without a reviewed change. No provider account or mailbox is provisioned by this file.

Keep the Caddy gate enabled, do not enable general external registration until MFA and launch checks pass, and do not combine invitation and SMTP overlays. Confirm the provider's supported submission hostname, port, sender address, authenticated user and whether application-specific credentials are needed. Confirm SPF/DKIM/DMARC for the sending domain and that the VPS can reach the submission port. Never put SMTP credentials in a Git file or conversation.

Set the four non-secret variables in the operator shell, using the confirmed provider values:

    export COLLAB_SMTP_HOST='provider-confirmed-host'
    export COLLAB_SMTP_PORT=587
    export COLLAB_SMTP_USERNAME='provider-confirmed-username'
    export COLLAB_MAIL_FROM='provider-verified-sender'

Create the password file in the existing private secret directory. The parent directory must remain mode 0700. The read prompt does not echo the credential. The mode 0444 file is necessary for the non-root runtime container and is accessible only through the private parent directory and authorized Docker access. Do not print it. Refuse to overwrite an existing file unless intentionally rotating credentials.

    (
      set -euo pipefail
      umask 077
      test -n "$COLLAB_SECRET_DIR"
      test -d "$COLLAB_SECRET_DIR"
      test ! -e "$COLLAB_SECRET_DIR/smtp-password"
      read -rs -p 'SMTP app password: ' password
      printf '\n'
      test -n "$password"
      printf '%s' "$password" > "$COLLAB_SECRET_DIR/smtp-password"
      unset password
      chmod 0444 "$COLLAB_SECRET_DIR/smtp-password"
    )

Use the same project and base/access files as the running pilot, plus -f compose.collaboration.smtp.yml. Validate config without printing secrets; inspect only non-secret settings. Recreate the backend with the same image after any pending application upgrades and migration have completed. Do not delete or recreate the database volume. Check capabilities through the protected HTTPS website, then register a single approved test mailbox, confirm actual delivery, single-use code expiry, manual approval, login, password reset and session revocation. Review logs without disclosing any token, mail credential or session cookie. Test both sites. If SMTP fails, remove the overlay and recreate only the backend with the base/access configuration; the database and existing accounts remain.

The Compose overlay and synthetic email-flow test do not prove that the real provider accepts credentials or delivers mail. No real mail is sent in CI. Email password reset does not substitute for MFA recovery.
