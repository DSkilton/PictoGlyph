# PictoGlyph — extended research, 21 December 2026

**Git branch installation:** this namespace is included on research/post-submission-multimodal-lab; after checkout skip the old ZIP extraction/copy commands below. Run the tests and use verified local paths.

An additive, opt-in research suite for work beyond the dissertation freeze. No existing PictoGlyph files, datasets, approval manifests, databases, training queues, checkpoints or dissertation text are replaced. The new Python namespace is `pictoglyphml.experiments.pg_extended_research`. The original GlyphCNN class is copied unchanged from the earlier visual research drop-in. This allows a new controlled baseline, rather than assuming previous results from a different training run are exactly comparable.

## 1. Installation and verification

Extract the archive into a temporary directory first. Review its files and run the SHA-256 check there. Then copy the new namespace into your repository without overwriting anything.

```bash
cd /mnt/e/ml/projects/pictoglyph
conda activate pictoglyph
mkdir -p /tmp/pg-extended-review
unzip -n ~/Downloads/PictoGlyph_extended_research_2026-12-21.zip -d /tmp/pg-extended-review
(cd /tmp/pg-extended-review && sha256sum -c SHA256SUMS)
test ! -e pictoglyphml/experiments/pg_extended_research && cp -r /tmp/pg-extended-review/pictoglyphml/experiments/pg_extended_research pictoglyphml/experiments/
python -B -m unittest discover -s pictoglyphml/experiments/pg_extended_research/tests -v
python -B -m pictoglyphml.experiments.pg_extended_research --help
```

If the namespace already exists, don't overwrite it; compare versions deliberately. Adapt Downloads to wherever you actually save the zip. The suite relies on the existing Python 3.11+ environment: numpy, scipy, scikit-learn, threadpoolctl, matplotlib, Pillow; PyTorch for vision; umap-learn optional for UMAP. No TensorFlow installation necessary. No dependencies are automatically installed or upgraded. Check your versions first; the packaged tests used synthetic fixtures, not the actual dataset. The two PyTorch tests were skipped here because torch was unavailable. On your AI machine these should pass before any GPU runs. Review test output, including any UMAP warnings.

## 2. Release and outputs

Set these variables to **actual verified local paths**, do not guess. Use the independently recorded manifest digest from your approved release, not a digest generated blindly from an unverified manifest.

```bash
export PICTOGLYPH_RESEARCH_ROOT=/srv/research/PictoGlyph/research
RELEASE=/actual/path/to/approved/release/manifest.csv
RELEASE_SHA=the_independently_recorded_manifest_sha256
IMAGES=/actual/path/to/the/image/root
OUT="$PICTOGLYPH_RESEARCH_ROOT/extended-research/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"
sha256sum "$RELEASE"
PG=(python -B -m pictoglyphml.experiments.pg_extended_research)
RELEASE_ARGS=(--manifest "$RELEASE" --release-sha256 "$RELEASE_SHA")
```

The manifest uses the existing visual research contract: id, image_path, sha256, label, group, partition (train/validation/test), training_approved and any additional source fields. The loader verifies the manifest digest, exact duplicate identifiers/image hashes and group separation; image training checks selected development image bytes. Test metadata may be inspected for exclusion and split integrity, but the test images are never opened or evaluated. Use one sign-label namespace per release or an explicitly qualified label across scripts. For development-only unsupervised learning, blank training labels are allowed only in an otherwise training-approved release. Exploration-only data can be used with --analysis-only and an explicit analysis_approved=true field; this never enables classifier training or label propagation. Approval and rights must be determined externally. The software cannot validate historical labels, rights or near-duplicate document separation by itself.

The output directory for EVERY command must be a new directory outside the manifest directory. No database writes or label promotions are performed. The immutable release and all its existing published benchmark results remain independent of this work. Treat train/validation results as exploratory/development results, even if the same validation set has been used before.

## 3. First experiment: baseline and optimiser comparison

Start with a short single-arm CPU or GPU smoke run on your machine. Limit cohort sizes and use the same limits throughout a paired comparison; the fixed --cohort-seed means seeds change model training, not which rows are sampled.

For CUDA, supply the ALREADY EXISTING lock shared by your current GPU queue. Do not create a separate lock pretending it protects the old runner. Confirm the path from the running process/queue settings and wait until your current jobs are complete.

```bash
GPU_LOCK=/actual/existing/shared/gpu/lock
VISION_ARGS=( "${RELEASE_ARGS[@]}" --image-root "$IMAGES" --device cuda --gpu-lock "$GPU_LOCK" --cpu-threads 6 --workers 4 --batch-size 64 )
"${PG[@]}" vision "${VISION_ARGS[@]}" --output "$OUT/smoke" --epochs 2 --patience 2 --max-train 256 --max-validation 128 --optimiser adamw --lr 0.001 --export-embeddings
```

CPU alternative: use --device cpu, omit --gpu-lock, set --workers 0 and small cohorts; no queue is started by the smoke tests.

Plan the main optimiser comparison first. This creates an inspectable plan.json only, with 6 optimisers × 2 learning rates × 3 seeds = 36 runs.

```bash
"${PG[@]}" matrix "${VISION_ARGS[@]}" --output "$OUT/optimiser-plan" --epochs 20 --patience 5 --max-train 10000 --max-validation 2000
```

Only after inspecting the plan and checking the GPU lock, start the matrix in a **new** output directory:

```bash
"${PG[@]}" matrix "${VISION_ARGS[@]}" --output "$OUT/optimiser-runs" --epochs 20 --patience 5 --max-train 10000 --max-validation 2000 --execute
```

Set either limit to 0 to use all training or validation rows respectively (potentially expensive). A bounded uniform sample may leave some classes unsupported; the output counts these. AdamW, Adam, SGD (no momentum), SGD + momentum, SGD + Nesterov accelerated gradient and RMSprop each get an equal-sized LR grid suited to their family. RMSprop defaults to no momentum; momentum for SGD/NAG defaults to 0.9. Adam/AdamW regularisation semantics differ; equal numerical weight decay is not equal mathematical regularisation. The grid is deliberately small. Record seed variability, convergence, compute, top-k, MRR, support and macro-F1. Early stopping and schedules are common policies but actual compute costs can differ.

## 4. Pretraining, generative augmentation and pruning

The full matrix adds three pretraining arms × three seeds, a GAN arm × three seeds and a magnitude-pruning arm × three seeds: 51 runs with the default optimiser grid. Plan first and use --execute only when ready. Instead of repeating the optimiser grid once it is complete, restrict the matrix to --optimisers adamw --adaptive-lrs .001 --sgd-lrs .01. This produces 18 runs including the matched AdamW baseline for that learning rate and three seeds.

```bash
"${PG[@]}" matrix "${VISION_ARGS[@]}" --output "$OUT/additional-plan" --max-train 10000 --max-validation 2000 --optimisers adamw --adaptive-lrs .001 --sgd-lrs .01 --include-pretraining --include-gan --include-pruning
# When ready, use the same command with a NEW --output and --execute.
```

Or run one individual arm via vision:
- --pretrain masked: patch masking reconstruction, loss only on removed pixels (CNN encoder, not a claim of a ViT MAE reproduction).
- --pretrain denoise: reconstruct from mild brightness/noise corruptions.
- --pretrain contrastive: two views of each image and NT-Xent-style instance contrastive loss.
- --allow-synthetic --synthetic-fraction .25: class-conditioned GAN, trained only on labelled training images. Replaces 25% of supervised batch slots, preserving batch count. Synthetic preview is labelled as such. Review fidelity/diversity and compare with the no-GAN baseline; no generated image enters the evidence library. No guarantee of historical fidelity, no GAN-based decipherment claim.
- --prune-fraction .3: global L1 weight pruning after the baseline checkpoint. Compares development metrics before/after, reports fraction zero and dense checkpoint bytes. The dense architecture is unchanged; zero weights on their own don't reduce allocated RAM, model FLOPs or latency. Structured compression/deployment is a subsequent engineering experiment.

All SSL arms use the same GlyphCNN encoder as the baseline and the same supervised training settings; SSL adds extra pretraining compute. Keep annotated and unlabelled examples training-approved, same release. No newly generated labels/artefacts are approved automatically. Test whether the gain is worth the extra compute. The GAN is an intentionally small exploratory implementation, not a production synthesiser. Sequence SSL (next-sign and masked-sign learning) remains a separate task in the prior sequence work and is not reimplemented here.

Use --export-embeddings to save the selected baseline or SSL checkpoint's development-only normalised representations, a SHA-pinned index and profile; optional and uses additional disk. With a full matrix, storing every embedding is unnecessary: export the selected baseline and selected methods. The suite saves the best weights and logs; interrupted runs must be restarted in a fresh directory (no automatic checkpoint resume). The matrix executes serially, stops at the first failure, and records exit status. Inspect each job log and run remaining exact plan argv individually if needed; never overwrite completed runs or reuse their output directory.

## 5. Frozen SigLIP 2 and embedding-space comparisons

Use an already generated, development-only cache representing the approved manifest. Input NPZ must contain vectors and a string ID array (default key ids); use --cache-key record_ids if that's the actual array. For large caches use memory-mapped NPY plus an index CSV (with id or sha256), verified digests and a named profile. No cache containing reserved test IDs is accepted. Do not merge arbitrary library embeddings by filename. The profile name documents which encoder produced the supplied cache; check it against the original generation record, rather than merely asserting compatibility.

```bash
VECTORS=/actual/development-only/cache.npz
VECTOR_SHA=the_verified_cache_sha256
CACHE_ARGS=( "${RELEASE_ARGS[@]}" --vectors "$VECTORS" --vectors-sha256 "$VECTOR_SHA" --cache-key record_ids --profile siglip2-frozen-verified --max-train 3000 --max-validation 1000 --cpu-threads 8 )

"${PG[@]}" probe "${CACHE_ARGS[@]}" --output "$OUT/frozen-probe"
"${PG[@]}" geometry "${CACHE_ARGS[@]}" --output "$OUT/geometry" --dimensions 512,256,128,64,32 --clusters 8,16,32,64 --cluster-methods kmeans full-kmeans dbscan --dbscan-max 3000 --eps .2,.4,.6 --image-root "$IMAGES"
"${PG[@]}" visualise "${CACHE_ARGS[@]}" --output "$OUT/visualisations" --visual-max 2000
"${PG[@]}" compress "${CACHE_ARGS[@]}" --output "$OUT/compression"
"${PG[@]}" propagate "${CACHE_ARGS[@]}" --output "$OUT/simulated-review" --simulated-review --review-budget 64 --neighbours 12 --threshold .85
```

For the NPY export from the CNN, replace CACHE_ARGS with:
```bash
EMB="$OUT/smoke/embeddings"
cat "$EMB/profile.json"
# Substitute the independently verified checksums from the profile.
CACHE_ARGS=( "${RELEASE_ARGS[@]}" --vectors "$EMB/vectors.npy" --vectors-sha256 VERIFIED_VECTOR_SHA --vector-index "$EMB/index.csv" --vector-index-sha256 VERIFIED_INDEX_SHA --cache-key id --profile cnn-baseline --max-train 3000 --max-validation 1000 --cpu-threads 8 )
```

Compare frozen SigLIP 2 and CNN retrieval/probe results **only after verifying the cohort CSVs contain identical IDs, partitions, labels and order**. A missing cache row can change the cohort even when the manifest is identical. Neither probe nor retrieval implies SigLIP understands ancient scripts. The probe uses fixed vectors and a trained logistic classifier; the CNN head is not the exact same model. For isolated representation comparisons use identical linear probes and nearest-neighbour scoring on matched vectors. A probe is not a fine-tuned encoder.

### Geometry and unsupervised learning
- Gaussian and sparse random projections; compare against PCA and unchanged embeddings. The JL bound is calculated for specified distortions and total paired cohort size. It bounds pairwise squared-distance distortion probabilistically, not preservation of exact ranking of neighbouring examples. A theoretical sufficient dimension may exceed the original 768-dimensional space. Use measured rank correlation, top-k overlap and identity retrieval to decide practical reduced dimensions. t-SNE and UMAP are exploratory only.
- K-means++ initialisation in MiniBatchKMeans (scalable) and optional full KMeans (bounded). DBSCAN with Euclidean distance on normalised vectors; noise fraction recorded. To compare fairly use the SAME cohort, e.g. max-train <= dbscan-max, because DBSCAN has potentially quadratic memory cost. Try alternative eps / min-samples and K values rather than assuming a best setting. Original dimensions are used for cluster fitting; PCA plots only display them.
- Silhouette coefficient and silhouette diagrams (noise excluded; no score when fewer than two valid clusters or all singleton clusters). AMI is not implemented; ARI and NMI diagnostics compare available class/script/source/material metadata, not historical lineage. Check source clustering as a bias warning. Don't select a model solely on silhouette.
- Centroid-nearest, peripheral and some noise representative images, with review CSVs and optional checksum-verified contact sheets. Mixed clusters require human investigation.
- Simulated equal-budget representative vs random reviewed seeds, followed by graph LabelPropagation and LabelSpreading. The training graph only sees training vectors, validation is predicted separately. Validation labels evaluate, rather than fit, the graph. The simulator uses known training labels to emulate reviewing representatives, not new expert annotations. Compare accuracy among accepted candidates, coverage, support, and accuracy when abstention counts as a failure. Graph posterior scores are not calibrated archaeological probabilities.
- Real review: fill decision=confirmed, reviewed_label (same qualified namespace), reviewer, evidence in the representative CSV; retain the original id and sha256. Supply --reviews /actual/review.csv --reviews-sha256 VERIFIED_SHA instead of --simulated-review, using the same bounded training cohort so the reviewed IDs are present. The output candidate_assertions.csv contains ONLY unreviewed candidates or abstentions, with training_approved=false; it is NOT an importer or a replacement sign inventory. Competing assertions must be resolved outside this suite.

### Vector storage
The compression experiment compares stored float32, float16 and per-dimension symmetric int8 codes. Fit scales on reference only. It includes bytes for the scales, reconstruction quality, original-space neighbourhood overlap and retrieval. The suite reconstructs float32 vectors for scoring; therefore on-disk size is not demonstrated runtime RAM saving. Memory mapping, bounded caches, MiniBatchKMeans and blockwise ranking avoid unnecessary all-at-once loading; still monitor memory, particularly the full NPZ decompressed array and graph operations. Model pruning is separate from pruning data. No historical record is deleted.

## 6. Outputs and reporting

```bash
"${PG[@]}" report --runs "$OUT/optimiser-runs" --output "$OUT/optimiser-summary"
```

Each run includes configuration, status, checksums, software/code versions, selected cohort IDs, loss history, best checkpoint, timestamps/elapsed training time, support-aware metrics, peak parent process RSS and peak CUDA allocation when applicable. RSS is Linux parent-process high-water mark, not worker tree/system consumption; CUDA allocation not total board usage. The combined report produces per-run and grouped CSVs, including mean and standard deviation over seeds for identical configurations and cohorts, plus pruning results where available. Report each matrix separately; an accumulated root with repeated seed/configuration is deliberately rejected. Geometry outputs include projection metrics, assignments, representative contact sheets, and silhouette plots. Compression and propagation produce separate JSON/CSV evidence. These are suitable for later inclusion in the unrestricted research report. Do not add fabricated findings to the dissertation.

## 7. Hardware and sensible scheduling

Keep the research queue and dissertation artefacts separate; these are development-only runs, with a new prospective holdout needed for later confirmatory research. Start with 1–2 epochs, then a 3-seed bounded study. Train one GPU job at a time on the RTX 5070; CPU analyses may coexist only if memory and storage I/O permit. On the current Ryzen system, begin with 4–6 CPU threads and 2–4 data-loader workers. If the 64-core Threadripper becomes available, start with 12–16 threads for CPU analyses, benchmark 24/32 and measure wall time/RSS before increasing. More workers can reduce performance and exhaust RAM. Upgrade checks are outside the code: verify exact CPU/motherboard model, memory type, channel configuration, BIOS and supported DIMMs. No blanket 64-thread or RAM allocation is set.

## 8. Pre-submission vs later research
The original dissertation file is unchanged. For the large report, report the methodology above as proposed until original results exist. Preserve a table of the release hash, profile, cohorts, parameters, seeds, per-seed scores, computational cost, confusion/error examples, and validation limits. Use a separate table for the later research and never quietly replace or retune the frozen dissertation benchmark.
