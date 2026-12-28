# Image streaming and the Bullinger split

`stream.batches(library, batch=8192, start=0, permit=gate)` walks the December preparation index in SQLite binary order by source path, member name and original inventory row. Each selected candidate produces one result, including every exclusion. The resume offset counts **all results** already committed. Keep the same source snapshot, decisions and code when resuming.

Each result is a tuple of inventory row, SHA-256, collection, path, member, decision and tile. Only `PASS` and `RECOVERED` supply pixels. Each tile contains 576 bytes of ink intensity in row order. The other decisions carry no tile. The pool may apply further duplicate checks.

The reader checks the protected set, selected locator, blocked paths, reserved names, ambiguous locations, size and prior QA issues. It asks the caller's source gate before retrieving an image. The gate returns an exclusion reason or `None`. Never omit the gate for a study. The pool supplies both the source decisions and the reserved image exclusions.

The reader verifies byte count and SHA-256 before decoding. The limits are 32 MiB per image, 60 million pixels and a minimum side of eight. Pending QA and earlier low-contrast, size and decode flags get a fresh bounded check. A meaningful low-contrast image may be recovered by flattening transparency or stretching contrast. Uniform images stay excluded. Cropping, polarity and padding use the same 24 × 24 conversion as the labelled cohorts. A readable tile still needs appropriate scope and a reliable parent split to support evaluation.

## Large archives

- The original database opens read-only. SQLite uses temporary files for sorting. Keep temporary disk space available on the WSL filesystem. The temporary database cache target is 48 MiB alongside the original index cache, the current image and the output batch.
- The ZIP reader streams individual central directory entries to a temporary SQLite index. It supports ZIP64 and reuses CPython's header, CRC and overlap checks when reading members. It skips split archives and directories above 2 GiB or ten million entries. An archive with several million names can require several GiB of temporary disk. The reader uses private CPython ZIP interfaces. Run the ZIP64 test when changing Python versions.
- TAR archives are sequential. The reader passes over the compressed stream once, retaining only requested names, decisions and eligible tiles in a temporary SQLite database. This allows detection of duplicate member names before delivering results in a stable order. No file is extracted to a named destination. Large TARs can take time before the first batch is available. Resuming partway through an archive rebuilds its temporary index or spool.
- A checksum or decoder failure excludes the affected row. A corrupt directory can exclude an archive. A changed index, storage error or inconsistent candidate count stops the stream. Check the resulting coverage by source and decision before interpreting scores.

## BullingerDB

`bullinger.prepare(library)` returns a callable membership filter plus a JSON-ready `.summary`. It checks the three HTR TSVs against the publisher fingerprints and expected counts used in the earlier [BullingerDB review](https://doi.org/10.5281/zenodo.19728926). Keep one original copy each of `train.tsv`, `freq_test.tsv` and `nonfreq_test.tsv` under `overnight-images-batch2/bullingerdb` in the original data root.

The filter checks complete writer-retrieval membership in the occurrence index, including reserved **names**. If that list is incomplete it can verify the original `bullingerdb-wr.tar.gz` against its publisher checksum while walking TAR headers. This reads the compressed container without extracting or decoding any test image. If evidence is missing, changed, contradictory or incomplete, the filter reports `BLOCKED` and excludes the indexed Bullinger hashes even when they occur in other collections.

An eligible line must belong to the exact HTR training list. Its parent letter must occur in neither HTR test list nor the writer-retrieval test list. Pages must contain an eligible training line. Writer retrieval additionally requires the exact training page. The filter suppresses indexed byte aliases of excluded images. These checks establish membership only. The three archives have independent source decisions. No transcription is used to assign a character label.
