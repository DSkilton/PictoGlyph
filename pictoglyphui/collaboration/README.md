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

## Dashboard and catalogue

The academic dashboard opens after sign-in or when you choose **Explore interactive sample**. In the sample, try the gallery, a distribution bar, or **Find missing materials**. The catalogue supports grid and list views. Search by name, sign code, source observation ID or place. Select **Filters** for language, location, material, object type, image and inclusive date-range filters. Use negative years for BCE. Dates require a recorded start and end.

Live dashboard figures describe the observations loaded for the current published release. The portal labels partial results and keeps subsequent pages pinned to that release. Name, text, image, date and contextual filtering use loaded rows. Script and missing-field searches can query the release directly. If a script is outside the loaded page, enter its exact script key in Filters. The activity counts show a plus sign when more results are available.

Open a record to zoom, rotate and inspect the evidence. Select two or three observations for side-by-side comparison. Overlay any pair with available images, select the layer to move, adjust opacity and drag to align. The arrow keys pan, + and − zoom, R rotates, and 0 resets the selected layer. These visual aids do not measure actual size or infer relationships.

The suggestion form keeps unfinished edits in the mounted workspace's memory. Reopen the same observation or contribution revision to resume editing. **Save draft** or **Save revision** explicitly writes through the session client. Submit a saved draft separately under **My work**. Reload, workspace changes and sign-out discard in-memory edits. Sample changes always disappear on exit. Reviewers inspect the source alongside a proposal and choose a decision explicitly.

## Sample atlas and knowledge graph

The interactive sample has 24 fictional observations, 4 scripts and 13 sites. Atlas markers and the timeline select observations by illustrative site and overlapping dates. The knowledge graph groups records sharing a field value. Select a field and follow another sign or use Back. These two views are restricted to the sample. The isolated academic API supplies real observations in a signed-in session. No private workbench services are required.

The sign illustrations are rendered glyphs from Noto Sans Egyptian Hieroglyphs, Linear B, Cuneiform and Phoenician. The SIL Open Font License and credits are in public/assets/signs/NOTICE.txt. These are illustrations, with invented catalogue descriptions, dates and associations. The atlas uses a clipped and simplified selection of [Natural Earth 1:50m land, lakes and rivers](https://github.com/nvkelso/natural-earth-vector/tree/master/geojson) for modern geographical context. All assets are served locally.

## Research findings

Open **Research findings** from the academic navigation or dashboard. In an authenticated workspace the first visit checks for a configured report at `GET /api/catalogue/findings`. The sample and local preview never fetch a hosted report. When none is available, the build offers eight study methods and a labelled fictional arithmetic example. Use **Open findings file** to inspect a local report. Closing the report, reloading, signing out or exiting the sample clears the imported data. No local file is sent to the server.

Search by study code, script, tablet or entry. Select a tablet face to see the counted entries and written total. A grouping switch changes only the marked rows. The original validation figures stay fixed and changing tablets restores the original grouping. Blocked comparisons have no score. Other results show the method alongside its own control, sample size, signed change, limitations and sources. Changes in rates use percentage points. AUC and average precision stay on their original scale.

Report schema version 1 expects `studyReport`, `kuRoSummary`, `kuRoCases` and `studies`. See `tests/findingsFixture.js` for a complete synthetic example. Amounts are integer quarter units. Scores, baselines and optional coverage are fractions. Report gains are signed and independently rounded. The reader checks structure and arithmetic consistency. Source review is still necessary. Keep unpublished files outside the repository and the portal's static assets.

The optional `archive` extends the original report with entries covering vision, language, sequences, context, methods and data quality. Each record has a unique `id`, a phase or study label, title, category, status, summary, method, limitation, source and up to eight labelled metrics. See `findingsModel.js` for accepted values. Counts describe entries, which can share data. For the original comparison tables, outcomes reflect the direction of the recorded difference against each named control. A positive difference does not establish statistical significance.

## Photograph a sign

**Photo** accepts a camera image or a JPEG, PNG or WebP file. Crop and rotate locally. The baseline compares a thresholded, centred ink pattern with 24 Noto illustrations using cosine similarity on a normalised grid. Scores below 0.68 for the closest candidate produce no match. This is an illustrative rejection rule, with no claim of calibration. Leave an unfamiliar sign unidentified.

An optional service ranks Hiragana classes using the exported research model. It appears only for a signed-in user with a ready model and a user-selected photograph. Sending requires confirmation of the current crop and a fresh CSRF token. Changing the crop clears consent. The browser sends a re-encoded square JPEG without the original file or metadata. Record the model version when evaluating examples. See [private VPS setup](../../infrastructure/collaboration/RESEARCH.md).

## Browser regression checks

From pictoglyphui, run the following after npm ci. Set CHROMIUM_PATH to use an installed Chromium executable instead of the Playwright download.

```sh
npm test
npm run build:collaboration
npx playwright install chromium
npm run test:collaboration:browser
```

Browser checks run against the built portal with the gateway content security policy and simulated academic API responses. They cover local report loading and clearing, the sample, mobile navigation, sign comparison, atlas, graph, draft and review workflows, role visibility and release-pinned pagination. Separately verify the actual academic account and publication release on staging.

## Photo Lab sessions

Open Photo from the navigation or Open Photo Lab from the signed-in dashboard. Identify supports camera and gallery images. Fit sign preserves the whole image with white padding. Centre fills the square. Changing the crop, comparison or expected sign clears the upload confirmation. Sign suggestions use uncalibrated scores. The linked manuscript study appears only if its recorded export fingerprint matches the running model version.

**Photo log** keeps retries, mistakes and failures in tab memory while navigating the workspace. Download it as JSON before signing out or reloading. It excludes images and original filenames. Expected labels are optional and stay in the browser. The log excludes local shape comparisons and validation examples.

**Validation** accepts saved paired results in both sample and authenticated workspaces. Counts are recomputed from the individual predictions, including failures in each denominator. A reviewed results object may also be provided as the optional photoValidation field of a private findings release. To run live comparisons, use the [private validation generator](../../infrastructure/collaboration/recogniser/README.md) and open the resulting file in the signed-in tab. Inspect a single sign or approve the paired run. Each record produces two square JPEG requests. A full run takes about three minutes to respect the shared gateway limit. Cancel or navigate away to stop. Use Clear local file when finished. The sample cannot submit crops, and saved comparisons contain no images.

Use development examples to check the workflow. Evaluation on new phone images requires separate labelled trials. A shortlist match cannot establish meaning or translation.
