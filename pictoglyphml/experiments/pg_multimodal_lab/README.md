# PictoGlyph: Post-submission multimodal research lab

Research-only, additive and opt-in. Never rewrite the MSc results, tune on the reserved dissertation test set, alter source approvals or promote model-generated annotations automatically. Results are exploratory until independently replicated on a prospective untouched holdout.

## Experiment programme

| Programme | Implementation | Research question |
|---|---|---|
| Visual representations | Raw 16×16/32×32 ink; frozen or specialist embeddings; single and multiview concatenation; matched logistic probes and nearest neighbours | What is learned beyond shape? Does an original image preserve information lost by the crop? |
| Context fusion | Metadata-only and source-only; real, missing and within-source shuffled contexts; time, geography, material/style, source subsets | Is an apparent gain due to context or source shortcuts? |
| Image–text alignment | Character/word TF-IDF/SVD and optional external text embeddings; bidirectional ridge, CCA, optional InfoNCE and sigmoid dual projections; real/shuffled/source controls | Can an image retrieve its associated text and vice versa? |
| Representation geometry | Linear CKA, representational similarity (Spearman), neighbourhood overlap, source-matched cross-artefact pairs and shuffle null | Which relationships are shared by visual and linguistic spaces? |
| Historical association | Within-source, cross-artefact pairs, within-script where relevant; date-band, geography, material, style, script, language, damage; blocked shuffle | Does a representation retain historical structure not explicitly included as input? |
| Clustering | Training-only K-means and PCA; held-out ARI/NMI and representative-distance CSV | Do images group by identity, style, script, source, material or damage? |
| Sequence modelling | Unigram, variable-window n-gram, optional small transformer; causal left-only or two-sided masked; shuffled training contexts | Predict known next/missing signs beyond frequency. |
| Visual-neighbour prediction | Only surrounding crop vectors; causal or masked; shuffled and visual+transcribed-neighbour arms | Can visual sequence context predict a missing target without its image or oracle neighbour labels? |
| Ordered visible crop decoding | Image classifier + beam search with training-only n-gram prior; greedy control; token/segment exact and sign error rate | Can a language prior improve recognition without oracle previous predictions? |
| Partial target restoration | Explicit partially visible target cache and sequence score across three fusion weights | Does remaining visual evidence help a damaged sign? Separate from image-free missing sign. |
| Graph | Reference-only aggregation over independently attested parallel links; zero/shuffled controls | Does the specified evidence relation improve ranking? |
| Cross-script | Retrieve independently attested parallels across scripts | Can a documented parallel be retrieved without equating visual similarity and meaning? |
| Confidence | Top-k/MRR, support, macro scores, artefact-block bootstrap intervals, ties, classifier ECE and risk/coverage | Which cases fail or require abstention? |
| Graph viewer | Self-contained HTML/SVG + JSON; inspect observations, evidence, predictions and links | Which records support a proposed relationship? |

The sibling [extended research pack](../pg_extended_research/README.md) includes the earlier 51-run optimiser/self-supervision/GAN/pruning matrix, clustering, dimensionality reduction, annotation propagation, representation probes, compression, and visualisation. Its code and tests are included as previously delivered, with a branch-specific documentation note.

## 1. Checkout and smoke test

From the root of the PictoGlyph repository in WSL:

    conda activate pictoglyph
    git fetch origin
    git switch --track origin/research/post-submission-multimodal-lab
    python -B -m pytest pictoglyphml/experiments/pg_multimodal_lab/tests pictoglyphml/experiments/pg_extended_research/tests -q
    python -B -m pictoglyphml.experiments.pg_multimodal_lab --help

If the local branch already exists, switch to it instead of creating it again. CPU dependencies: Python 3.11+, NumPy, SciPy, scikit-learn, Pillow, threadpoolctl, pytest. The sibling suite additionally uses matplotlib, optional umap-learn, and PyTorch. PyTorch is needed only for neural arms / existing vision training; set deep=false for CPU-first studies. No automatic installs or dependency upgrades.

The lab uses thin CLI orchestration, an immutable cohort contract, independent experiment strategies, shared ranking metrics and separate report/view adapters. It never writes to the production database.

## 2. Linked, provenance-aware inputs

One row represents **one occurrence OR one passage**. Use separate release/config files for the two levels. A passage transcription or translation cannot by itself establish sign-by-sign correspondence.

Required CSV fields: id, group, partition, sha256, training_approved, source, script, label. The existing approved release image_path is needed for raw-ink arms. Group identifies a physical artefact or best independent manuscript/document grouping; partition is train/validation/test. Label is within-script catalogue label; the loader prefixes script and ::. Unknown labels are blank. If catalogues differ, qualify the label with catalogue before export. All development rows require training_approved=true. Test rows are inspected only for exclusions and split integrity, never evaluated. Do not move the dissertation test material into development. Each row requires an independent image checksum. Exact duplicates are rejected; near duplicates require independent review and trustworthy duplicate_cluster/group fields.

Optional columns:
- unit: occurrence or passage, consistent across release.
- text, text_evidence: independently tied transcription, translation or scholarly description and citation. Text may contain the sign for alignment; it is **not** used by the isolated-label classifier or sequence predictor.
- sequence_id, position, sequence_evidence: unique sequence ID, integer position (zero- or one-based, consistent), and evidence of reading order. Position gaps stay gaps; uncertain ordering should not be approved.
- parallel_id, parallel_evidence: independently reviewed matching passage/observation assertion. Never construct this from visual similarity, model predictions or a shared multilingual artefact ID alone. It is never a direct predictive feature.
- language, style, region, material, religion, document_type, date_min, date_max, latitude, longitude, damage, duplicate_cluster, source_reference. Use signed numeric BCE/CE values under a documented convention; coordinates in degrees. Date-band association uses date_min as a limited proxy; further date-range sensitivity analysis is necessary. Do not populate context from guessed predictions. Metadata must originate from reviewed source evidence.

Do not change your original manifest. Create a reviewed contextual sidecar with id, sha256, reviewer, evidence and mapped fields:

    PG=(python -B -m pictoglyphml.experiments.pg_multimodal_lab)
    "${PG[@]}" adapt --manifest /actual/approved/manifest.csv --manifest-sha256 VERIFIED_SHA --context /actual/reviewed-context.csv --context-sha256 VERIFIED_CONTEXT_SHA --output /srv/research/PictoGlyph/post-submission/approved-linked/manifest.csv

The adapter writes a new file only. It rejects conflicting labels/fields, unknown IDs, test-sidecar rows, unapproved development, split leakage and duplicate images. Review the derived file and returned digest. Rights, historical assertions and real physical independence still require independent verification. Map earlier date_start/date_end fields explicitly rather than guessing.

Embedding caches must be development-only: NPZ with ids and vectors arrays (configurable id_key/vector_key) or memory-mapped NPY with CSV index and index_sha256. Every selected ID must exist in each compared cache; missing IDs cause a failure rather than silently changing the cohort. Text_views use the same cache schema and distinct names; use genuine independently documented text-encoder outputs. A full-artefact cache must represent the same unit IDs with documented source-to-crop mapping. Every encoder requires uses_target_labels=false (supervised training on train labels is allowed, but query-label-derived feature input is not). A partial_target cache must be generated from a partly visible target and flagged partial_target=true; never substitute a clean crop.

Copy config.example.json to an independent local config. Remove views if you do not have them. Replace placeholder paths/digests with independently verified ones. Record exact encoder checkpoint, training release and preprocessing profiles. image_root is optional (delete to omit ink arms); add text_views and holdout_sources when verified. Source holdout uses exact source values, excludes complete groups from training and never reopens test; it may reassign original development validation material to an alternative development fold.

## 3. Audit, plan, run

    export PICTOGLYPH_RESEARCH_ROOT=/srv/research/PictoGlyph/research
    CONFIG=/actual/post-submission/config.json
    OUT="$PICTOGLYPH_RESEARCH_ROOT/post-submission-$(date +%Y%m%d-%H%M%S)"
    PG=(python -B -m pictoglyphml.experiments.pg_multimodal_lab)
    "${PG[@]}" audit --config "$CONFIG"
    "${PG[@]}" plan --config "$CONFIG" --output "$OUT/preview"
    "${PG[@]}" run --config "$CONFIG" --output "$OUT/runs" --family visual --limit 1 --stop-on-failure
    "${PG[@]}" run --config "$CONFIG" --output "$OUT/runs" --resume --family alignment --limit 6 --stop-on-failure
    "${PG[@]}" run --config "$CONFIG" --output "$OUT/runs" --resume
    "${PG[@]}" report --runs "$OUT/runs" --output "$OUT/summary"

Plan does not train. Run verifies checksums and pins its own executable plan, then executes jobs serially. Each saves its exact cohort, per-query ranking, configuration/code/package hashes, elapsed time, and status. Resume refuses changed config, code or core library versions. Completed, failed, blocked and interrupted jobs are skipped; fix blocked inputs and use a new root, with --job pgx-NNNNN to select specific jobs. Missing linked/parallel/sequence evidence can block an arm; invalid or constant evidence can fail explicitly. Report records results, not-started and incomplete jobs; seed summary groups only identical arm/cohort digests, and control deltas match the same seed and cohort. Repeated seeds of deterministic arms are not independent evidence.

Keep sample sizes bounded. Sampling includes whole groups in fixed order, not stratified or class-balanced. Inspect available class support. Exact retrieval is O(query × reference × dimension); CKA is O(validation²) memory. NPY uses mmap; NPZ has a decompression bound. Use deep=true and device=cuda for optional neural runs only after the PyTorch smoke tests pass and point gpu_lock at the **same existing lock file used by your original GPU queue**. This non-blocking lock is held for the invocation. Do not start multiple GPU arms. CPU-first config is the default.

## 4. View your knowledge graph

### Existing PictoGlyph SQLite snapshot (no linked manifest needed)

    GRAPH=/srv/research/PictoGlyph/research/annotations/knowledge-graph-20261216-114355/knowledge-graph.sqlite3
    "${PG[@]}" sqlite-graph --database "$GRAPH" --sha256 VERIFIED_GRAPH_SHA --output "$OUT/existing-graph" --limit 600
    wslpath -w "$OUT/existing-graph/index.html"

Check actual path and use a stable checksum-verified snapshot, not a live DB. The default schema matches training/knowledge_graph.py: node(id,kind,properties), edge(id,source,relation,target,properties). The viewer opens it read-only and rejects a WAL file. It exports the first N sorted edges, not the complete graph. Use --search "part of a label or assertion" to retrieve incident edges for up to 100 matching nodes across the full snapshot, --relation EXACT_RELATION to restrict edge kinds, --focus 'exact-node-id' for a specific node, --limit up to 2000, or --schema custom.json for other explicitly mapped schemas (see graph_viewer.PICTOGLYPH_SCHEMA). The snapshot viewer may include reserved annotations; it is entirely separate from predictive experiments. Node properties may contain source paths; keep output private.

### New linked development cohort graph

    "${PG[@]}" graph --config "$CONFIG" --output "$OUT/linked-graph" --limit 300

Optionally overlay candidate links from a retrieval job:

    "${PG[@]}" graph --config "$CONFIG" --output "$OUT/candidate-graph" --limit 400 --candidates "$OUT/runs/pgx-NNNNN/label_retrieval.csv" --candidates-sha256 VERIFIED_PREDICTIONS_SHA

Open index.html locally. Search, filter by node or relationship type, zoom/pan, select nodes to inspect their properties and evidence, focus on a node's neighbourhood, follow connected nodes. Orange dashed links mark unreviewed/model-derived candidates. The bounded selection keeps the browser responsive; use smaller ego views for dense graphs. graph.json provides the data for other visualisations. HTML is self-contained with no live API/CDN calls and no writeback.

## 5. Suggested progression

1. Approve one linked occurrence cohort on known script and one independent passage-level corpus. Audit metadata missingness and inspect examples.
2. Compare ink, CNN and SigLIP2 representations, geometry, same-cohort retrieval and context controls. Look for source dominance and rare-class support.
3. Fit ridge/CCA before deep alignment. Compare both directions and independent parallel relevance, not just exact pairs.
4. Evaluate source-held-out and chronology/geography/material associations. The dependent-pair permutation null is exploratory, not causal evidence of historical transmission.
5. Compare unigram and n-gram before transformers, separately for causal next-sign and image-free masked prediction. Partial-image restoration is its own experiment. Visual-neighbour experiments use linked neighbouring crop vectors instead of their transcribed labels; the target crop is absent. Visible-crop decoding predicts ordered sequences with an image classifier and a training-only language prior, using previous beam predictions instead of oracle previous labels. It assumes already correctly segmented, ordered crops, not unrestricted OCR or translation.
6. Explore cross-script retrieval and the graph reference-only controls. A multilingual translation key assists only when independently aligned passages are available. No automatic decipherment claims.
7. Review ambiguous results in the KG. Keep publisher annotations, reviewed assertions, and model candidates separate. Freeze a prospective holdout and seek independent specialist assessment before a feedback/retraining or production rollout.

## Limitations

These are bounded baselines rather than a production VLM or trained decipherment system. Dual projection uses in-batch positives and may treat semantic parallels as false negatives. Exact-pair retrieval can have ties from identical text; tie counts are recorded. CCA can be unstable with few samples; n-gram smoothing is deliberately simple. Confidence is not proof of identity or historical meaning. No real data, expert validation, independent holdout, or GPU measurements were available in this workspace. Synthetic tests cover mechanics only; optional torch checks must pass on the AI machine.
