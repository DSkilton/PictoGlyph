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
