# Academic collaboration portal

Separate Vite entry point in the existing PictoGlyph React workspace. Uses the established observation layout, typography, colour palette, crop previews and assertion/provenance presentation. It does not import observationProxy.js or the local import token. The production build is static and uses same-origin session/CSRF API calls to the isolated collaboration backend.

From pictoglyphui:

```sh
npm ci
npm test
npm run build:collaboration
npm run dev:collaboration
```

Dev server binds 127.0.0.1:3010 and proxies /api only to the isolated backend at 127.0.0.1:8089. The backend needs local-only configuration and a separately migrated collaboration database. Cookies must be secure in staging/production. Do not expose a Vite development server or use the private observation proxy.

The portal includes academic registration/verification/reset, login/logout, researcher profile, catalogue with pinned-release pagination and missing-metadata filtering, evidence views, draft/revision/submit/withdraw, and independent review. Admin provisioning is not exposed over HTTP; it remains an operator/MFA gate. ORCID is format/checksum-validated but self-declared; it does not authenticate expertise.

Build output is dist-collaboration. The existing private app and its scripts are preserved. CI builds the portal and runs the UI unit tests; a real browser end-to-end run is still required before external access.

## Shared frontend, isolated deployment

For trusted local development, `npm run dev` on port 3000 now offers a Research/Academic workspace switch. Only the selected workspace is mounted. The private read-only observation proxy continues to require its local import token; the academic routes proxy to the isolated collaboration backend using session/CSRF authentication. The local switch is not an authentication mechanism and does not grant academic users private access. Switching workspaces discards unsaved form state.

The standalone academic build and port 3010 development entry remain academic-only; the public Docker build copies only shared presentation components and academic source, never the local workspace, private API client or import-token proxy. Do not deploy the combined local build or expose port 3000. Shared header, sign image and evidence assertion components use the same styling in both workspaces. No backend permissions, routes or databases have changed.

The trusted local workspace also includes a Sign review tab embedding the existing Python review page on http://127.0.0.1:8765. Start `python -m pictoglyphml.experiments.pg_review_workspace --pack /path/to/existing/review-pack` in Linux/WSL first. The iframe preserves the review service's own origin and save checks; no write proxy or public build changes are required. Save before navigating away. For a synthetic local reviewer account, see [local staging instructions](../../infrastructure/collaboration/STAGING.md). The combined local UI can route academic APIs through staging on port 8088 by setting PICTOGLYPH_COLLABORATION_STAGING=1.

## Database-free academic preview

From pictoglyphui run `npm run dev:preview` and open http://127.0.0.1:3000. Select Academic and Sign in to preview. This uses a local read-only client with clearly fictional catalogue and contribution fixtures. It does not create an authenticated session, call the collaboration API or save changes. Real sign-in is unchanged when running `npm run dev`. The preview client is only enabled by the explicit Vite development mode and is not imported by the standalone academic entry point. Do not expose the local development server. Research observations and sign review still require their own data/services.

The same `npm run dev:preview` command enables Sign review without Python or a database. It serves the existing review HTML from Vite with two labelled synthetic geometry exercises, a sandboxed iframe and an in-memory practice client. No network requests, real data writes or JSON export are permitted in this preview. Reloading or leaving resets practice reviews. Normal development still uses the original review service and its durable review-pack saves.

## Interactive sample workspace

The academic build includes an explicit browser-only sample workspace, entered from the real sign-in page. It uses a separate in-memory client and synthetic records, no account credentials, no live API calls, no local storage, no real database writes. The sample supports navigation, filters, drafting, revisions, submissions, reviewing an independent fictional contribution and profile editing. Exiting unmounts the sample and discards all changes. The local development read-only preview and research workspace remain separate. Sample mode cannot create an authenticated session or access real catalogue records. Keep the Caddy access gate active for this pilot.
