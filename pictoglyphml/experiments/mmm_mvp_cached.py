from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from pictoglyphml.experiments import mmm_mvp as mvp


def load_inputs(manifest, cache):
    split_path = cache / 'split.csv'
    summary = json.loads((cache / 'split_summary.json').read_text())
    profile = json.loads((cache / 'embedding_profile.json').read_text())
    key = profile.pop('profile_sha256')
    mvp.require(key == hashlib.sha256(json.dumps(profile, sort_keys=True).encode()).hexdigest(), 'Profile hash mismatch')
    mvp.require(summary['manifest_sha256'] == mvp.sha(manifest), 'Manifest changed')
    mvp.require(profile['split_sha256'] == mvp.sha(split_path), 'Split changed')
    rows = mvp.read_csv(split_path)
    originals = mvp.read_csv(manifest)
    original_by_path = {r['relative_path']: r for r in originals}
    mvp.require(len(original_by_path) == len(originals) == len(rows) == len({r['relative_path'] for r in rows}), 'Manifest/split count mismatch')
    groups = {k: defaultdict(set) for k in ('source_document', 'document_component', 'sha256')}
    by_hash = defaultdict(set)
    for row in rows:
        mvp.require(row['relative_path'] in original_by_path and all(row.get(k) == v for k, v in original_by_path[row['relative_path']].items()), 'Manifest/split row mismatch')
        mvp.require(row['partition'] in ('reference', 'validation', 'test') and row['benchmark_status'] in ('ELIGIBLE', 'DUPLICATE', 'CONFLICTING_LABELS'), 'Invalid partition/status')
        for field, values in groups.items():
            mvp.require(bool(row[field]), f'Missing {field}')
            values[row[field]].add(row['partition'])
        by_hash[row['sha256']].add(row['gardiner_label'])
    mvp.require(all(len(parts) == 1 for values in groups.values() for parts in values.values()), 'Cross-partition leakage')
    active = [r for r in rows if r['benchmark_status'] == 'ELIGIBLE']
    mvp.require(len({r['sha256'] for r in active}) == len(active), 'Duplicate eligible image hash')
    mvp.require(all(len(by_hash[r['sha256']]) == 1 and r['gardiner_label'] for r in active), 'Conflicting or missing eligible label')
    mvp.require(dict(Counter(r['benchmark_status'] for r in rows)) == summary['counts'], 'Status counts changed')
    for part in ('reference', 'validation', 'test'):
        mvp.require(sum(r['partition'] == part for r in active) == summary['partitions'][part]['images'] > 0, f'Invalid {part} count')
    return active, summary, key


def load_vectors(cache, rows, key):
    required = {(r['sha256'], variant) for r in rows for variant in ('rgb', 'shape')}
    vectors = {}
    uri = (cache / 'embeddings.sqlite3').resolve().as_uri() + '?mode=ro'
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        for h, v, d, b in conn.execute('SELECT checksum, variant, dimension, vector FROM vectors WHERE profile=?', (key,)):
            if (h, v) not in required:
                continue
            mvp.require(d > 0 and len(b) == d * 4, 'Invalid cached vector size')
            x = np.frombuffer(b, dtype='<f4')
            mvp.require(np.isfinite(x).all() and np.isfinite(np.linalg.norm(x)) and np.linalg.norm(x) > 0, 'Invalid cached vector')
            vectors[h, v] = x
    mvp.require(set(vectors) == required, 'Missing cached reference/validation vectors')
    for variant in ('rgb', 'shape'):
        mvp.require(len({len(x) for (h, v), x in vectors.items() if v == variant}) == 1, 'Inconsistent vector dimension')
    return vectors


def fingerprint(manifest, cache, key):
    return {'manifest_sha256': mvp.sha(manifest), 'split_sha256': mvp.sha(cache / 'split.csv'), 'profile_sha256': key, 'mvp_code_sha256': mvp.sha(Path(mvp.__file__)), 'preparation_code_sha256': mvp.sha(Path(__file__))}


def prepare(manifest, cache, output):
    rows, summary, key = load_inputs(manifest, cache)
    active = [r for r in rows if r['partition'] != 'test']
    vectors = load_vectors(cache, active, key)
    refs = [r for r in active if r['partition'] == 'reference']
    val = [r for r in active if r['partition'] == 'validation']
    labels = {s: i for i, s in enumerate(sorted({r['gardiner_label'] for r in refs}))}
    styles = {s: i for i, s in enumerate(sorted({r['style'] for r in refs if r['style']}))}
    output.mkdir(parents=True, exist_ok=False)
    mvp.write_json(output / 'label_mapping.json', labels)
    mvp.write_json(output / 'style_mapping.json', styles)
    with (output / 'encoded_metadata.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['relative_path', 'sha256', 'source_document', 'document_component', 'partition', 'gardiner_label', 'label_id', 'style', 'style_id'])
        writer.writerows((r['relative_path'], r['sha256'], r['source_document'], r['document_component'], r['partition'], r['gardiner_label'], labels.get(r['gardiner_label'], -1), r['style'], styles.get(r['style'], -1)) for r in active)
    x, vx = mvp.features(refs, vectors), mvp.features(val, vectors)
    report = {**fingerprint(manifest, cache, key), 'seed': summary['seed'], 'reference_shape': list(x.shape), 'validation_shape': list(vx.shape), 'feature_dtype': str(x.dtype), 'labels': len(labels), 'reference_styles': len(styles), 'validation_unknown_labels': sum(r['gardiner_label'] not in labels for r in val), 'validation_unknown_styles': sum(r['style'] not in styles for r in val), 'test_vectors_loaded': False, 'source_bytes_reverified': False, 'trainingDataApproved': False, 'note': 'Combined feature matrices validated in memory; existing SQLite cache remains the canonical storage. No model fitting or evaluation performed. Encoded metadata is a candidate only.', 'created_utc': datetime.now(timezone.utc).isoformat()}
    report['output_hashes'] = {p.name: mvp.sha(p) for p in output.iterdir() if p.is_file()}
    mvp.write_json(output / 'summary.json', report)
    print(json.dumps(report, indent=2), flush=True)


def train_from_audit(manifest, cache, output, audit_dir):
    rows, summary, key = load_inputs(manifest, cache)
    audit_path = audit_dir / 'summary.json'
    audit = json.loads(audit_path.read_text())
    ids = fingerprint(manifest, cache, key)
    for field in ('manifest_sha256', 'split_sha256', 'profile_sha256'):
        mvp.require(audit.get(field) == ids[field], f'Audit {field} mismatch')
    compatible_audit_hashes = {ids['mvp_code_sha256'], '4cd5e5b38c9defd5fd2b9186af6eee014ed35bae71e25e7f1f55cedd3bf000e5'}
    mvp.require(audit.get('code_sha256') in compatible_audit_hashes, 'Unrecognised audit implementation')
    mvp.require(audit.get('source_bytes_verified') == len(rows) and audit.get('document_hash_overlap') == 0 and audit.get('cached_variants_complete') is True, 'Incomplete audit')
    mvp.require(audit.get('counts') == summary['counts'] and audit.get('seed') == summary['seed'], 'Audit count or seed mismatch')
    release = audit_dir / 'release.csv'
    mvp.require(audit.get('release_sha256') == mvp.sha(release) and mvp.read_csv(release) == rows, 'Audited release differs from current split')
    for part in ('reference', 'validation', 'test'):
        mvp.require(audit['partitions'][part]['images'] == summary['partitions'][part]['images'], 'Audit partition mismatch')
    active = [r for r in rows if r['partition'] != 'test']
    vectors = load_vectors(cache, active, key)
    output.mkdir(parents=True, exist_ok=False)
    report = {**audit, **ids, 'audit_summary_sha256': mvp.sha(audit_path), 'trainingDataApproved': False, 'databaseImportApproved': False, 'technical_audit_passed': True, 'training_requested': True, 'training_completed': False, 'source_bytes_reverified_this_run': False, 'source_byte_verification_inherited_from_utc': audit['created_utc'], 'cache_vectors_revalidated': True, 'created_utc': datetime.now(timezone.utc).isoformat(), 'limitations': audit['limitations'] + ['Source image bytes were verified by the preceding audit; this cache-only training run assumes the source and cache have not changed since then. Cache vectors are validated but prior audit did not hash their contents.']}
    report.pop('approval_note', None)
    report.pop('approval_scope', None)
    (output / 'release.csv').write_bytes(release.read_bytes())
    mvp.write_json(output / 'summary.json', report)
    mvp.train(active, vectors, output, summary['seed'])
    report['training_completed'] = True
    mvp.write_json(output / 'summary.json', report)
    mvp.write_json(output / 'output_hashes.json', {p.name: mvp.sha(p) for p in output.iterdir() if p.is_file()})


def main():
    parser = argparse.ArgumentParser(description='Prepare encoded MMM metadata or train from an already completed MMM audit')
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--audit', type=Path)
    args = parser.parse_args()
    mvp.require(not args.output.exists() and not args.output.resolve().is_relative_to(args.cache.resolve()) and not args.output.resolve().is_relative_to(args.manifest.parent.resolve()), 'Choose a new output directory outside the cache and manifest folder')
    if args.audit is None:
        prepare(args.manifest, args.cache, args.output)
    else:
        mvp.require(not args.output.resolve().is_relative_to(args.audit.resolve()), 'Output must be outside audit directory')
        train_from_audit(args.manifest, args.cache, args.output, args.audit)


if __name__ == '__main__':
    main()
