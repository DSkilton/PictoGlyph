# PictoGlyph RQ2 pilot — 17 December 2026

Integrated candidate modules. Run from the reviewed PictoGlyph source root in the pictoglyph environment, after the refactor is deployed. Do not run production jobs against the isolated review tree. Outputs must be new directories. Keep existing manifests and test sets frozen.

## CPU: inventory and protected hash staging

```bash
cd /mnt/e/ml/projects/pictoglyph
source ~/pictoglyph-env.sh
conda activate pictoglyph
mountpoint -q /srv/research || exit 1
ROOT="$PICTOGLYPH_RESEARCH_ROOT"
STAMP=$(date +%Y%m%d-%H%M%S)
mkdir -p "$ROOT/logs"
nohup nice -n 5 python -B -u -m pictoglyphml.datasets.acquisition.source_audit --research "$ROOT" --data /mnt/i/PictoGlyph/data/research-datasets --other-research /mnt/i/PictoGlyph/research --other-research "$PWD/research" --hash-parquet --output "$ROOT/annotations/rq2-source-audit-$STAMP" > "$ROOT/logs/rq2-source-audit-$STAMP.log" 2>&1 < /dev/null &
```

PyArrow required for Parquet. Reports errors rather than silently treating unsupported files as empty. Scans metadata and hashes embedded binary image candidates from any top-level struct with bytes/path; no archive recursion or image decoding. Candidate hashes are NOT eligible images, and may repeat hashes from old runs. Reconcile and review before any embedding or training. SQLite inspection uses read-only connections and reports schemas, size and filesystem identity only. Do not delete or merge stores based on that report.

## GPU: sequence development pilot

Requires a genuinely reviewed, hash-matched JSONL corpus. One row per ordered line/inscription; do not sort isolated glyph labels or infer reading order from filenames. A row has `id`, `group` (document/work/tablet; group aliases must be resolved), `partition` (train/validation/test), `signs` (list of canonical sign strings), `source` (evidence), `reading_order_verified` (true after review), and optional `context` with region, period, material, genre, language, script, date_start/date_end (signed years, same calendar convention, null for unknown). Use one coherent sign tokenisation and record date semantics. Do not include target identity, translations of the target, source IDs or split IDs as predictive features. A reviewed approval JSON must contain `training_approved: true`, `sha256` of release bytes, real `reviewer`, and `checks` with true values for rights, reading_order, canonical_signs, group_disjoint, near_duplicates, reserved_holdouts and context_leakage. These are attestations, not automated checks; never manufacture them. Exact sequence overlap across splits is rejected conservatively; review formulaic repetition before devising another protocol.

The CPU count baseline uses backoff context counts with add-0.1 smoothing; the neural pilot uses a small Transformer encoder over windows excluding the target, with the same architecture in three separately trained modes (missing, genuine, shuffled). Shuffling occurs independently within each partition at sequence-record level. It may retain some correlations, so this is an initial control, not a conclusive causal test. OOV targets count as misses in top-k/MRR; supported-only perplexity and coverage are separate. Validation selects best NLL; no test scoring. Three seeds and both tasks can be run sequentially with the existing GPU resource manager. This script is standalone, not registered with the training queue; it uses the queue's lock API as found on the remote branch, and must be smoke-tested against the local checkout before production. Confirm no other uncoordinated GPU workload. The implementation builds arrays in RAM; use a reviewed bounded pilot first, not millions of lines. No automatic resume. No guaranteed throughput. Run CPU baseline first, then use GPU launcher only after approval.

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
RELEASE="$ROOT/releases/sequence-v1-approved/sequences.jsonl"
APPROVAL="$ROOT/releases/sequence-v1-approved/approval.json"
python -B -m pictoglyphml.training.sequence.pilot --release "$RELEASE" --approval "$APPROVAL" --output "$ROOT/experiments/sequence-next-baseline-$STAMP" --task next --baseline-only
for TASK in next restore; do
  for SEED in 17 42 73; do
    python -B -u -m pictoglyphml.training.sequence.gpu_launch --release "$RELEASE" --approval "$APPROVAL" --output "$ROOT/experiments/sequence-$TASK-$SEED-$STAMP" --task "$TASK" --seed "$SEED" --device cuda || break 2
  done
done
```

The synthetic tests are not research evidence. The original metrics export belongs in external research storage, not in this source package. No final test results.

## Local integration work remaining

Do not auto-approve existing PLANNED jobs; queue approvals must be job-specific and tied to code and release checksums. No real GPU or local corpus execution has been performed in ChatGPT.
