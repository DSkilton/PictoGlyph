# Local Parquet images

The training pool can include line crops from CATMuS and standardised Maya graph drawings. This reader uses existing downloads only. It leaves the original files, review ledger and earlier held-out panels untouched. Keep the study and local image index private. Install PyArrow in the active PictoGlyph environment if the original Parquet shards are present.

| Source | Training folder under the data root | Pinned training files |
| --- | --- | ---: |
| [CATMuS Medieval](https://huggingface.co/datasets/CATMuS/medieval/tree/e11965909ba89dea89476f665fc4d8541b0bf7a1) | `overnight-images-batch2/catmus-medieval/train` | 252 |
| [CATMuS Modern](https://huggingface.co/datasets/CATMuS/modern/tree/a23ea5136db7512c1d9ef08698aac8335c3e3be0) | `overnight-images-batch2/catmus-modern/data/train` | 168 |
| [TWKM via tadad](https://huggingface.co/datasets/tadad/twkm-maya-glyphs/tree/73fe9da1d975a5f1e588c7d42c952dfda53cefd0) | `scripts/maya-twkm-huggingface/snapshot/73fe9da1d975a5f1e588c7d42c952dfda53cefd0/data/graphs` | 1 |

The pin list was generated from the existing verified download manifest for CATMuS and the recorded graph drawing shard fingerprint for TWKM. Each row in `parquet.sha256` gives the complete content SHA-256, public collection name, byte size and first 24 hex digits of the SHA-256 of the UTF-8 basename. The reader verifies the pin file itself. It rejects linked files and paths outside the named direct training folders. Unavailable files, changed names, unexpected sizes and unreadable footers appear in the plan's `parquet.issues`. Unreadable files have no reliable row count and stay outside the row totals. Partial, individually verified training collections are supported.

## What reaches training

- **CATMuS** publishes both collections under CC BY 4.0. Credit the creators and contributing projects listed on the respective cards. Check applicable item restrictions and keep any unresolved sources on hold in the local scope review. Primary validation, development and test shards are absent from the pins. A comparison of manuscript names in the original training and held-out filenames found no shared identifiers. The publisher's alternate `gen_split` divides lines within each manuscript. Only rows marked `train` in that field and any additional split field qualify. This line-level filter cannot establish independent writers or manuscripts for the alternate split.
- The adapter requires a shelfmark and source project. It excludes entire manuscripts from every local `post-submission/context-*/catmus-staged*` panel, including prior training manuscripts, using the case-folded, whitespace-normalised shelfmark. The staged CSV must match the SHA-256 recorded by its staging report. Without this evidence the medieval panel requires local review. This comparison cannot recognise every shelfmark alias or identify unrecorded local experiments.
- **Maya** uses only standardised drawings by Christian Prager, Text Database and Dictionary of Classic Mayan, University of Bonn, [TWKM](https://classicmayan.org/portal/signcatalog), CC BY 4.0. Rows require this creator, a CC BY 4.0 drawing licence, graph number and matching image SHA-256. Missing images, catalogue-only records and other licences contribute no pixels. The reader never follows external image URLs. It excludes translations, catalogue metadata and artefact imagery from training.
- Both sources yield unlabelled greyscale crops, scaled and padded to 24 × 24. CATMuS provides entire lines, which can lose fine detail at that resolution. A picture of a line supplies visual training evidence only. No transcription, character segmentation, Maya translation or language identification is learned directly from these inputs.

## Accounting and restart

The plan records row counts from local footers. Each streamed shard is checked against its pinned SHA-256 before any training row can pass. Mismatches exclude all rows in that file. The reader projects only the image and fields needed to verify the split, parent or drawing. Arrow reads up to 16 rows at a time with prefetch and threading disabled. The local scope, protected-set and duplicate checks run before image decoding. The shared decoder records recovered low contrast, blank, oversized and unreadable images separately.

The output cursor counts every scanned row, including refusals. Its sequence number starts at one, while the row locator within each file starts at zero. Restart uses the same source plan, file identities and order. A changed input or interrupted read stops the stream so an incomplete shard cannot masquerade as a finished result. The pool records inclusion and exclusion totals by collection in `coverage.csv`.
