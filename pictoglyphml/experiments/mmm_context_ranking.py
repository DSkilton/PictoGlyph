from __future__ import annotations

import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from pictoglyphml.experiments import mmm_mvp as mvp
from pictoglyphml.experiments import mmm_mvp_cached as cached
from pictoglyphml.provenance.capture import capture


def context_lifts(refs, classes, strength):
    mapping = {label: i for i, label in enumerate(classes)}
    global_counts = np.zeros(len(classes), dtype=np.float64)
    counts = {}
    for row in refs:
        idx = mapping[row['gardiner_label']]
        global_counts[idx] += 1
        if row['style']:
            counts.setdefault(row['style'], np.zeros(len(classes), dtype=np.float64))[idx] += 1
    prior = global_counts / global_counts.sum()
    mvp.require((prior > 0).all(), 'Every class must occur in reference')
    return {style: np.log(((values + strength * prior) / (values.sum() + strength)) / prior) for style, values in counts.items()}


def visual_scores(refs, queries, vectors, classes):
    mapping = {label: i for i, label in enumerate(classes)}
    order = np.argsort([mapping[r['gardiner_label']] for r in refs], kind='stable')
    ordered = [refs[i] for i in order]
    ids = np.array([mapping[r['gardiner_label']] for r in ordered])
    starts = np.r_[0, np.flatnonzero(np.diff(ids)) + 1]
    mvp.require(np.array_equal(ids[starts], np.arange(len(classes))), 'Reference class coverage mismatch')
    reference = mvp.features(ordered, vectors)
    result = []
    for start in range(0, len(queries), 128):
        x = mvp.features(queries[start:start + 128], vectors)
        result.append(np.maximum.reduceat(x @ reference.T, starts, axis=1))
    return np.concatenate(result)


def adjust(scores, queries, lifts, alpha):
    offsets = np.stack([lifts.get(row['style'], np.zeros(scores.shape[1])) for row in queries])
    return scores + alpha * offsets


def paired_report(queries, classes, baseline, contextual):
    y = np.asarray([r['gardiner_label'] for r in queries])
    classes = np.asarray(classes)
    a = classes[np.argmax(baseline, axis=1)] == y
    b = classes[np.argmax(contextual, axis=1)] == y
    def counts(mask):
        return {'queries': int(mask.sum()), 'visual_top_1': float(a[mask].mean()), 'context_top_1': float(b[mask].mean()), 'helped': int((mask & ~a & b).sum()), 'harmed': int((mask & a & ~b).sum())}
    return {'overall': counts(np.ones(len(y), dtype=bool)), **{field: {value: counts(np.array([r[field] == value for r in queries])) for value in sorted({r[field] for r in queries})} for field in ('style', 'document_component')}}


def verify_audit(manifest, cache, audit_dir, rows, summary, key):
    path = audit_dir / 'summary.json'
    audit = json.loads(path.read_text())
    ids = cached.fingerprint(manifest, cache, key)
    for field in ('manifest_sha256', 'split_sha256', 'profile_sha256'):
        mvp.require(audit.get(field) == ids[field], f'Audit {field} mismatch')
    mvp.require(audit.get('code_sha256') in {ids['mvp_code_sha256'], '4cd5e5b38c9defd5fd2b9186af6eee014ed35bae71e25e7f1f55cedd3bf000e5'}, 'Unrecognised audit implementation')
    mvp.require(audit.get('source_bytes_verified') == len(rows) and audit.get('document_hash_overlap') == 0 and audit.get('cached_variants_complete') is True, 'Incomplete audit')
    release = audit_dir / 'release.csv'
    mvp.require(audit.get('release_sha256') == mvp.sha(release) and mvp.read_csv(release) == rows, 'Audit release mismatch')
    mvp.require(audit.get('counts') == summary['counts'] and audit.get('seed') == summary['seed'], 'Audit counts or seed mismatch')
    return audit, mvp.sha(path)


def fingerprints(manifest, cache, key, audit_hash, vectors, **sources):
    digest = hashlib.sha256()
    for (checksum, variant), vector in sorted(vectors.items()):
        digest.update(f'{checksum}:{variant}:{len(vector)}:'.encode())
        digest.update(vector.astype('<f4', copy=False).tobytes())
    code = {f'{name}_code_sha256': mvp.sha(Path(path)) for name, path in sources.items()}
    return {**cached.fingerprint(manifest, cache, key), **code, 'audit_summary_sha256': audit_hash, 'vectors_sha256': digest.hexdigest()}


def capture_validation(output, experiment, seed, hashes, parameters, selection):
    inputs = {name: hashes[f'{name}_sha256'] for name in ('manifest', 'split', 'profile', 'audit_summary', 'vectors')}
    implementation = {k.removesuffix('_code_sha256'): v for k, v in hashes.items() if k.endswith('_code_sha256')}
    if 'context' not in implementation:
        implementation['context'] = mvp.sha(Path(__file__))
    return capture(output, experiment=experiment, seeds=[seed], inputs=inputs, parameters=parameters,
                   selection=selection, implementation=implementation)


def complete_validation(output, record, report, names, results):
    report['output_hashes'] = {name: mvp.sha(output / name) for name in names}
    mvp.write_json(output / 'summary.json', report)
    record.complete(results=results, files=['summary.json', *report['output_hashes']])


def run(manifest, cache, audit_dir, output):
    mvp.require(not output.exists() and not any(output.resolve().is_relative_to(p.resolve()) for p in (cache, audit_dir, manifest.parent)), 'Choose a new output directory outside inputs')
    rows, summary, key = cached.load_inputs(manifest, cache)
    audit, audit_hash = verify_audit(manifest, cache, audit_dir, rows, summary, key)
    refs = [r for r in rows if r['partition'] == 'reference']
    queries = [r for r in rows if r['partition'] == 'validation']
    classes = sorted({r['gardiner_label'] for r in refs})
    vectors = cached.load_vectors(cache, refs + queries, key)
    hashes = fingerprints(manifest, cache, key, audit_hash, vectors, context=__file__)
    alpha, strength = .05, 20.
    parameters = {'alpha': alpha, 'prior_strength': strength}
    output.mkdir(parents=True, exist_ok=False)
    with capture_validation(output, 'mmm_context_ranking', summary['seed'], hashes, parameters, {'kind': 'none'}) as record:
        lifts = context_lifts(refs, classes, strength)
        scores = visual_scores(refs, queries, vectors, classes)
        contextual = adjust(scores, queries, lifts, alpha)
        y = [r['gardiner_label'] for r in queries]
        report = {**hashes, 'seed': summary['seed'], 'partition': 'validation', 'reference_images': len(refs), 'query_images': len(queries), 'classes': len(classes), 'alpha': alpha, 'prior_strength': strength, 'score_definition': 'max cosine per label; contextual = visual + alpha * log(smoothed P(label|style) / P(label)); missing or unseen style adds zero', 'unknown_style_queries': sum(r['style'] not in lifts for r in queries), 'test_vectors_loaded': False, 'source_bytes_reverified_this_run': False, 'trainingDataApproved': False, 'databaseImportApproved': False, 'python': platform.python_version(), 'numpy': np.__version__, 'created_utc': datetime.now(timezone.utc).isoformat(), 'limitations': audit['limitations'] + ['Source-provided style assumed available at inference; not inferred from query images. Style is confounded with document and may not be independently known. Only validation evaluated; label-level ranking differs from earlier image-level retrieval. Prior and visual score are not calibrated probabilities. Source/cache immutability since audit is assumed.']}
        report['visual'] = mvp.metrics(scores, y, classes, queries, output / 'visual_predictions.csv')
        report['contextual'] = mvp.metrics(contextual, y, classes, queries, output / 'contextual_predictions.csv')
        report['paired'] = paired_report(queries, classes, scores, contextual)
        mvp.write_json(output / 'style_log_lifts.json', {'classes': classes, 'styles': {k: v.tolist() for k, v in sorted(lifts.items())}})
        results = {f'{name}_{metric}': report[name]['all_queries'][metric] for name in ('visual', 'contextual') for metric in ('top_1', 'mrr')}
        results.update({key: report['paired']['overall'][key] for key in ('helped', 'harmed')})
        complete_validation(output, record, report, ['visual_predictions.csv', 'contextual_predictions.csv', 'style_log_lifts.json'], results)
    print(json.dumps({k: {m: v for m, v in report[k].items() if m != 'per_label'} for k in ('visual', 'contextual')}, indent=2), flush=True)
    print(json.dumps(report['paired'], indent=2), flush=True)
    print(f'Reports: {output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description='MMM validation-only contextual label ranking from audited cached embeddings')
    for name in ('manifest', 'cache', 'audit', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    run(args.manifest, args.cache, args.audit, args.output)


if __name__ == '__main__':
    main()
