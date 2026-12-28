# Research releases on the academic VPS

The default configuration leaves both services off. Reuse the existing Compose project, secrets, loopback gateway, HTTPS preview gate and account approval. These steps add no schema migration. Confirm the current database backup and schedule a short interruption for the backend and gateway.

## A reviewed release

Only include results cleared for every approved researcher, reviewer and administrator. Recipients can save the JSON. Keep raw data, restricted images, private workbooks and credentials out of the release. A private repository can retain past versions. Keep repository credentials off the browser and outside the Compose containers. An operator may transfer the single reviewed JSON over SSH.

1. Set `COLLAB_FINDINGS_DIR` to a dedicated directory outside the checkout, owned by the deployment user and readable by container UID 10001. Mount the directory instead of an individual file so an atomic replacement is visible without restarting.
2. Test the release using **Open findings file** in the sample. Install the file as `approved.json` with mode 0640 and group 10001, inside a directory of mode 0750 and group 10001. Use a temporary file in the same directory and rename after a successful validation. Keep the last working release in a separate private backup directory.
3. Append `-f compose.collaboration.findings.yml` to all existing Compose invocations, including future updates. The backend reads at most 1 MiB per request and returns uncached JSON for authorised catalogue readers. With no configured file it returns 204. An unavailable configured file returns 503.
4. Optional recognition requires an approved model export. Follow [the exporter instructions](recogniser/README.md), set `COLLAB_MODEL_DIR` to the private directory containing only the model and its manifest, then also append `-f compose.collaboration.recognition.yml`. This adds a CPU service on an internal network with no published port. The backend is the only portal client. Check memory use on the VPS before inviting users. The gateway rate limit is shared behind the reverse proxy.

## Bring up and verify

In the existing pilot shell, keeping its original project, env file and overlays, add the extra options before the Compose subcommand. Build `backend gateway` and, when enabled, `recogniser`. Recreate only the affected services with `up -d --no-deps --no-build`. Do not reset the database. Check the gateway and backend after startup. Keep both overlays in the operator's regular deployment command when both are enabled.

- From the host, `curl -i http://127.0.0.1:8090/api/catalogue/findings` must return 401 without an academic session. The model status endpoint at `/api/catalogue/recogniser` also requires an academic session.
- Sign in as an approved researcher. Open Research findings and verify the release title, date and a known result. Check that the interactive sample cannot read the hosted file. Confirm the gateway still serves only on loopback.
- For recognition, confirm the model version and use an approved development image. Compare the top three labels with local inference. Test a blank crop, a damaged crop, an unrelated sign and a new photograph separately. A rank is a candidate, and the model has no calibrated unknown-class detector. Do not combine phone results with manuscript benchmark scores.
- For rollback restore the prior approved JSON atomically. For the model, restore the prior verified bundle and recreate the recogniser. To switch off either feature, remove its overlay and recreate the backend with the original configuration. Stop the recogniser separately before removing its overlay.

## Data flow

The browser never downloads the model weights. The optional prediction endpoint accepts a JPEG crop of at most 220 KiB, requires the normal catalogue role and CSRF checks and sends only the JPEG to the internal service. The Java and Python handlers do not persist images or feed them into training. Check upstream logging, backups and any additional monitoring in the real deployment before stating a retention policy. Never put credentials or file paths in the URL.

## Release helper for the existing academic pilot

Use this procedure on a pilot already migrated to the invitation release with a verified backup. It assumes the existing pgcompose function or alias selects the correct project, secrets, access, invitation and mail options. Leave the current Caddy access gate in place. Avoid simultaneous deployments. Only use this with data approved for all academic readers. Keep validation packs on the research PC.

Stage approved.json, model.onnx and model.json in a private folder on the VPS. The default is ~/pictoglyph-msc-incoming. Set PG_PHOTO_INCOMING to use a separate staging directory. To verify the transfer against the source, export PG_EXPECTED_MODEL_SHA256 and PG_EXPECTED_REPORT_SHA256 with trusted digests from the research PC. The model must be a reviewed export. Allow for a brief application interruption.

From the updated checkout in the existing pilot Bash shell, run

```bash
source infrastructure/collaboration/activate-photo.sh
pgphoto_release check && pgphoto_release install && pgphoto ps
```

The check reads the staged files and verifies the running project, networks, loopback port and read-only mounts. Install makes a fresh release, builds three versioned images and tests the recogniser before restarting the backend and gateway. It checks model identity, response codes, account protection and the installed report hash. It does not invoke migrations, delete volumes, alter accounts or change Caddy. Wait until the command finishes before starting a second release. After a successful install, source the helper again in new shells and use pgphoto for Compose commands with the active overlays. Keep the original pgcompose unchanged. Standalone pgcompose updates can inadvertently remove the overlays.

Check the Photo and Research findings pages from a real approved account. Compare one known sign with the same crop locally and inspect the three labels, then test an actual photograph separately. If activation stops after making a pending release, inspect pgphoto_release status and run pgphoto_release rollback from the same shell. Rollback uses the previous release images or the original pilot configuration for the first installation. Keep earlier images on disk until this is verified.
