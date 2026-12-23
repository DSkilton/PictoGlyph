# PictoGlyph: P4–P8 contextual research

Separate follow-on to the post-submission lab. All outputs are developmental; no automatic promotion of assertions, no change to the dissertation release, no reserved test evaluation.

| Priority | Implemented | Evidence requirement |
|---|---|---|
| P4 | Held-out artefact centroid similarity; 100/200/500-year interval bands; source/script-blocked **artefact-level** permutation; exclude ambiguous interval pairs | Dated production/copy/manuscript ranges with explicit date basis/evidence, not publication dates |
| P5 | Bidirectional ridge/CCA; char and word TF-IDF; real, source-shuffled and within-manuscript-shuffled alignments; RSA/CKA; optional InfoNCE/sigmoid | Independent image–line links; automated alignments separately flagged |
| P6 | Passage-level causal/masked Unicode-codepoint n-grams, unigram and shuffled controls; occurrence-level sign n-grams and image-only neighbour prediction | Transcribed lines for text-only; verified crop IDs, positions and reading order for visual context |
| P7 | Cross-script retrieval against independently reviewed parallel citations | Same granularity, different scripts and cross-artefact references |
| P8 | Training-only artefact-membership smoothing for recorded metadata-edge prediction; no graph vs real vs shuffled; reviewed parallel-reference aggregation and candidate retrieval | Existing documented metadata links, or reviewed parallel assertions; unreviewed pairs are unknown |

P4 reduces pseudo-replication by treating artefacts as units. A pair is definitely near if every possible difference is within the band; definitely distant if no possible difference is within the band; otherwise excluded. Permutation is exploratory, not causal. P6 line transcription is not a sequence of individually aligned crop images. P8 reference retrieval is not prediction of unseen historical links; it tests ranking a known reference relation for a different artefact. Predicted links are not historical facts.

## Acquisition

The runtime dependencies are inherited from the existing lab. Only acquisition/staging requires `huggingface_hub` and `pyarrow`; no automatic installation. In your existing conda environment, check first:

    python -c 'import pyarrow, huggingface_hub; print(pyarrow.__version__, huggingface_hub.__version__)'

If missing, install in a cloned environment or install only the missing packages after checking dependency changes. No PyTorch reinstall is needed.

    PH=(python -B -u -m pictoglyphml.experiments.pg_multimodal_lab.phase2)
    P2="$PICTOGLYPH_RESEARCH_ROOT/post-submission/context-$(date +%Y%m%d-%H%M%S)"
    mkdir -p "$P2"
    "${PH[@]}" fetch --dataset catmus --output "$P2/catmus-source" --max-shards 32 --max-gib 3
    "${PH[@]}" stage --download "$P2/catmus-source" --output "$P2/catmus-staged" --per-group 120 --max-rows 8000

CATMuS Medieval: https://huggingface.co/datasets/CATMuS/medieval ; source corpus documentation https://catmus-guidelines.github.io/datasets.html . The dataset card reports CC BY 4.0; retain original project/source credits and confirm underlying manuscript rights. The adapter downloads **publisher train only**, pins the resolved 40-character revision and hashes every retrieved file. Its new development partitions are formed by normalized manuscript shelfmark. Century is represented by its inclusive year range, interpreted as the source's manuscript century, not writing-event precision. Project is treated as source; different Latin handwriting styles are not different writing systems. Shard selection is a bounded, century-diversified pilot, not a representative sample. More shards may be required for chronological contrasts.

Optional Japanese pilot:

    "${PH[@]}" fetch --dataset honkoku --output "$P2/honkoku-source" --max-shards 4 --max-gib 6
    "${PH[@]}" stage --download "$P2/honkoku-source" --output "$P2/honkoku-staged" --per-group 60 --max-rows 8000

Honkoku-Lines: https://huggingface.co/datasets/yuta1984/honkoku-lines . Crowdsourced transcriptions with automatic line alignment; not manually verified line/crop correspondences. Publisher train/val partitions are preserved by item; shards may physically contain test records but their images/transcriptions are not extracted into the cohort. The adapter accepts approved bundled image licence types only, requires normalized edit distance under .1, omits repeated same-page plain-text matches and records automatic alignment provenance. The published source specifies CC-BY-SA 4.0 for transcriptions and separate per-image licences. No automatic IIIF requests for unbundled images, and no use for commercial purposes without your rights review. If too few validation items survive the bounded shard selection, stage a larger separate acquisition; never move publisher test rows.

## Explicit human review and protection

Review `staging.json` and samples from `manifest-staged.csv` plus publisher/source rights; inspect dates, group identity, near duplicates and possible manuscript overlap with **all** original protected releases (including the reserved datasets). Staging alone does not enable training. The exact hash check below is not a perceptual near-duplicate audit and namespaced shelfmarks can differ across datasets. Do not claim overlap has been cleared without independent review. The approval command records your review; it does not itself verify rights.

    cat "$P2/catmus-staged/staging.json"
    sha256sum "$P2/catmus-staged/manifest-staged.csv"
    # Assign independently verified original release manifest paths and digests.
    "${PH[@]}" approve --staged "$P2/catmus-staged" --manifest-sha256 STAGED_SHA \
      --protected "$HIRAGANA_MANIFEST" "$HIRAGANA_SHA" \
      --protected "$MODERN_MANIFEST" "$MODERN_SHA" \
      --reviewer "REVIEWER" --review-reference "LOCAL_REVIEW_RECORD_REFERENCE" \
      --output "$P2/catmus-approved"

Repeat --protected for each protected release. The approval step reads protected manifest identities/hashes, not original test images. It rejects exact collisions, validates referenced staged files, writes two fixed aspect-preserving line feature caches (ink and pooled directional gradients) and creates a ready-to-use config. No labels are used for these cache inputs. Additional externally verified image-only embedding caches can be added using the existing view spec.

## Run

    "${PH[@]}" audit --config "$DIVERSE_CNN_CONFIG"
    "${PH[@]}" run --config "$DIVERSE_CNN_CONFIG" --output "$P2/hiragana-runs" --priority 4 --priority 8 --view cnn-baseline
    "${PH[@]}" audit --config "$P2/catmus-approved/config.json"
    "${PH[@]}" plan --config "$P2/catmus-approved/config.json"
    "${PH[@]}" run --config "$P2/catmus-approved/config.json" --output "$P2/catmus-runs" --limit 1 --stop-on-failure
    "${PH[@]}" run --config "$P2/catmus-approved/config.json" --output "$P2/catmus-runs" --resume
    "${PH[@]}" report --runs "$P2/catmus-runs" --output "$P2/catmus-report"

Plan arguments (priorities/views) must match on resume; `--limit`/ `--only-job` are execution selectors only. Resume skips existing job folders; interrupted jobs are reported as RUNNING and require a separate output root for reruns. Use a new config/output for changes. A blocked evidence gate is expected, not a software failure. CPU jobs run serially, with thread limits; deep arms optional via config deep=true, device=cuda and the existing shared gpu_lock. The same queue lock is used. Reports include metrics and diagnostics by arm, cohort identities, exact configurations/code hashes and separate statuses.

## Cross-script and graph review

CATMuS and Honkoku are not mutual translations. Do not infer parallel links between them. The Homer Multitext project (https://www.homermultitext.org/digital/) supplies Greek manuscript passage URNs with linked images; this is a same-script graph evidence candidate, not a cross-script benchmark. U-DIADS-Bib (https://ai4ch.uniud.it/udiadsbib/) contains pages of Latin and Syriac Biblical manuscripts with layout annotations, not verified verse-level links. These are candidates for human-reviewed image-region/parallel exports, subject to source rights; do not treat shared work titles or Bible chapter numbers as sign equivalence.

For an existing approved development release, use the lab's adapt command with a reviewed CSV containing:
    
    id,sha256,reviewer,evidence,parallel_id,parallel_evidence,parallel_kind,date_basis,date_evidence,date_min,date_max,sequence_id,position,sequence_evidence,text,text_evidence

Leave non-applicable cells blank. `parallel_kind` must be passage_alignment or sign_correspondence, matching the release unit. Date bases accepted: manuscript_century, production, creation, inscription_date, copy_date. Do not overwrite existing conflicting dates; review and produce a fresh independent manifest if correction is required. Include bibliographic source/region coordinates, evidence of alignment, reviewer and stable assertion ID. The adapter rejects test rows, identity changes and conflicting fields. For a new local reviewed multiscript passage export, use the same staged-manifest contract as the acquired corpora, with relative image_path, exact image SHA, source_reference, licences, training_approved=false and source partition provenance. Run the explicit approval gate; it creates line features and config. For occurrence-level exports use the original lab's manifests/embedding caches. Use reference galleries with actual reviewed links in both partitions. An absent or unsupported link sets BLOCKED_DATA, not an invented positive.

Candidate CSVs are suitable for the graph viewer's candidate overlay with a checksum. Do not auto-approve or write to production. Graph viewer output stays private and local; original data and citations are not committed to GitHub.

## Test

    python -B -m unittest pictoglyphml.experiments.pg_multimodal_lab.tests.test_phase2 -v

Fixtures cover download selection, interval bounds and artefact permutation, target masking, reviewed links, metadata-edge ranking, staged Parquet import, exact protected overlap rejection and real execution of CCA/ridge-compatible controls. They do not validate historical assertions, rights, upstream network availability or GPU throughput.
