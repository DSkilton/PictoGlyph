# PictoGlyph post-submission spatial research and library preparation

This branch adds new modules without changing the live marathon or academic submission. Use a separate Git worktree. All experiments exclude the reserved test partition.

## 1. CATMuS pilot review

The 509 staged lines are from eight independently identified manuscripts and the publisher train files of the pinned CATMuS revision. The dataset card declares CC BY 4.0. Institutional item rights, attribution and parent manuscript/near-duplicate overlap are separate concerns. This workflow is scoped to private non-commercial research. It never asserts that all image rights have been cleared simply because the dataset card is open.

Audit verifies staged image bytes, scans protected CSV manifests and optional JSONL records, scans the existing library inventory for exact byte overlaps, and creates a manuscript-level rights review CSV. JSONL values that look like SHA-256 digests are conservatively compared, not assumed to be image hashes. Exact checks cannot establish parent or perceptual disjointness. Provide any additional protected materials and source evidence before approval.

For each manuscript fill the generated rights-review.csv only after reviewing the actual item rights and original-source evidence. Use rights_decision=APPROVED_LOCAL_RESEARCH, parent_and_near_overlap_review=REVIEWED_NO_KNOWN_OVERLAP, the reviewer name, and actual item-specific rights evidence; do not fill by assumption. Unresolved manuscripts block the full pilot. If some cannot be approved, create a separately reviewed cohort maintaining at least two independent manuscripts per partition. Approval uses existing phase2 safeguards, constructs line-ink and gradient caches and creates a development-only config. P4–P8 can then be run with that config; tasks without evidence will be BLOCKED_DATA. In particular, CATMuS does not itself supply reviewed cross-script parallel citations. No production graph or dissertation release is changed.

## 2. Library audit and QA

The 7,565,399 count is hashed image occurrences in a historical inventory, not an eligible unique training cohort. The index reads the 1.8 GB inventory sequentially into SQLite, stores original source/member locators, conservatively excludes exact protected hashes (all supplied protected releases) and train/validation ambiguities signaled by test/validation/benchmark naming, and selects one representative per remaining exact hash. It maintains all indexed occurrences for provenance and source review. The CSV ledger of previously reviewed sources is imported only for evidence and progress reporting, not automatic approval. Indexing can resume using the exact same pinned arguments and --resume.

The QA phase reads eligible representative images in place, uses sequential TAR traversal and ZIP member reading, checks image byte counts/hash, pixel and size bounds, decoding and basic contrast, and stores durable per-hash outcomes. Unsupported/nested archives, ambiguous ZIP members, inaccessible locators and failures are reported rather than silently promoted. No originals are copied or rewritten. The PAUSE file stops QA at a committed batch; remove it and repeat the QA command to resume. Start with --limit 10000 for a pilot. After checking failures, run without a limit. Archive traversal can be expensive and pause may wait until a processing boundary. No train manifest is produced: per-source rights, publisher splits, parent groups, consent, near-duplicates and protected overlap need review. The earlier QA database has not been located, so this is a new audit; it does not claim to merge the 4.99M previous QA results. If available, an independently verified QA database can be integrated later.

## 3. Neural cellular automata / grid-based restoration

Twelve runs: a feedforward CNN control, deterministic recurrent grid, stochastic local NCA (8 updates), and NCA (16 updates) over seeds 17, 42, 73. Each uses exactly the same 10,000 train and 2,000 validation records sampled from the original Hiragana development partitions, no labels during restoration, 64 x 64 normalized grayscale, identical deterministic synthetic square-mask seeds, a weighted masked BCE objective and early stopping on validation masked MAE. Compare against blank filling, report parameter counts, masked MAE/MSE, ink IoU/recall/precision and sensitivity to mask fractions 0.25/0.4/0.6 and recurrent update counts. Model parameter counts are reported, not exactly matched. Iterations and synthetic damage are exploratory, not proof of reading actual damaged historical writing. Exact visible pixels are preserved by compositing known input pixels. Validation masks are fixed independently of initialization; all original protected test rows remain excluded.

The generated examples.png columns from left to right are original glyph, damaged input, missing-region mask (dark represents missing), restored prediction. The experiment checkpoints at each epoch and supports cooperative PAUSE; no automatic crash recovery. Run after the existing marathon using --after-queue; a paused/failed predecessor is not treated as complete. The same GPU lock prevents competing training. If the RTX 8000 arrives, pause at a safe boundary and plan the two-GPU allocation separately rather than change locks while running.

Run tests on your training machine before dispatch:

    python -B -m unittest discover -s pictoglyphml/experiments/pg_spatial_research/tests -v

The local packaging environment has no PyTorch, so the neural gradient and end-to-end training smoke tests must run in your WSL environment. CPU fixture tests cover exact protected/deduplication, archive QA, queue planning and the pending manuscript approval gate.
