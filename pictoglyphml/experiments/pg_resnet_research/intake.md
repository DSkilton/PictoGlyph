# P132 · Which images enter this study?

The default run works offline. It verifies the previous P124–P131 study, reconciles the original coverage with its tile counts and streams the retained 24 × 24 images into a separate directory. It skips generated review sheets and manifest images identified by `triage-results` and `manifests` folders or contact-sheet names. This is a path filter. It cannot detect an unmarked contact sheet by inspecting its pixels.

The original labelled training rows stay at the front in their original order. Inventory and Parquet tiles follow. The labelled calibration and validation arrays remain in the previous study. No new label gets assigned to a line, page or anonymous archive image. Keep both study directories together on the research drive.

## Read the counts

| File under the new study | What it records |
| --- | --- |
| `pool/audit.json` | Previous exclusions and local holds, source and current plan checksums, Bullinger split audit, removals, reviewed additions by archive and final training rows |
| `pool/coverage.csv` | P132 decisions grouped by stream, collection and reason |
| `pool/counts.json` | Scanned and retained counts for each stream and separate labelled split sizes |
| `pool/index.sqlite3` | The source archive, member, original index and hash for every retained tile |
| `pool/tiles.u8` | One 576-byte greyscale tile per SQLite row, indexed from zero |

The original QA audit counted candidate images. A training pass counts retained tiles, including supervised crops and separately checked Parquet rows. For this run, `total = source_total - removed + added`. The prior hold count groups rows with a final P125 decision of `LOCAL_HOLD`. Rows rejected earlier for another reason appear under that reason. The old exclusions remain in the original `pool/coverage.csv`. P132 only scans previously retained rows plus candidates for any newly reviewed paths.

## Optional extra sources

Skip this step to keep all prior holds. To add an archive after review, create a **separate private CSV** with columns `path,action,evidence`. Use the exact inventory path from the original decision file and give the basis for local training and scoring in `evidence`. Only originally held, pending paths can receive `LOCAL_TRAIN_AND_SCORE`. Other holds remain in effect. Each newly reviewed path must contribute at least one usable tile. A changed scope requires a fresh study directory.

Expansion takes longer. It verifies the original index and source fingerprints, rebuilds the supervised panels offline, checks them against their saved arrays and excludes matching raw hashes and processed tiles across all three splits. It checks aliases, protected hashes, reserved names, archive membership and the P125 source rules before adding eligible canonical candidates. Exact matching cannot detect every near-duplicate or establish writer or document separation where records lack identifiers. Resolve those questions during source review.

The `bullinger` field carries the previous publisher partition audit even on a default run. A `READY` audit reports eligible letter, line, page and writer locators **before** archive permissions, deduplication and image checks. A blocked audit includes its reason. Expansion rechecks the published split evidence. The HTR test letters and writer-retrieval test letters exclude all associated training material, including matching hashes. Lines, pages and writer images have separate scope decisions. See the [full-library study](../pg_full_library/README.md) for the original review process.

## Recovery

After an interruption the same study can resume from `.building-p132`. Committed tile blocks, provenance and plan identity are rechecked. Any incomplete trailing bytes are discarded. A changed committed block stops the build. The new `pool` appears only once the streams reconcile. Keep these data, logs and decisions private.
