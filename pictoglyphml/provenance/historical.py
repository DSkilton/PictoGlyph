"""Inventory historical development evidence. This module never constructs a decision."""

from collections import Counter, defaultdict
from os.path import abspath
from pathlib import Path

from .capture import verify_capture
from .files import encode, linked, read, sha256, write_bundle
from .fusion_audit import audit_fusion
from .historical_metrics import audit_legacy
from .mmm_audit import audit_mmm
from .observations import SCORES, load_comparison
from .recognition_audit import audit_recognition
from .specialist_audit import audit_specialist


def _summaries(directory, depth=0):
    summary = directory / 'summary.json'
    if summary.is_file() or linked(summary):
        yield summary
    if depth < 3 and not (directory / 'evaluation_manifest.json').exists():
        for child in sorted(directory.iterdir()):
            if not child.name.startswith('.') and child.is_dir() and not linked(child):
                yield from _summaries(child, depth + 1)


def _protected(directory, summary):
    status = str(summary.get('status', '')).upper().replace('-', '_')
    partition = str(summary.get('partition', '')).lower()
    return (any(word in status for word in ('RESERVED', 'FROZEN', 'HELD_OUT', 'HOLDOUT', 'POST_HOC', 'FINAL_TEST'))
            or partition in {'test', 'holdout', 'held_out', 'held-out', 'reserved', 'final'}
            or any(summary.get(flag) is not False for flag in ('test_evaluated', 'test_vectors_loaded',
                                                             'reserved_test_evaluated') if flag in summary)
            or (directory / 'evaluation_manifest.json').exists())


def _observation(directory, summary):
    config, config_sha = read(directory / 'configuration.json', 32 << 20)
    seeds = config['arguments']['seeds']
    run = load_comparison(directory, seeds[0])
    hashes = {'configuration': config_sha, 'dataset': sha256(run.dataset)}
    for seed in seeds:
        _, hashes[f'comparison_{seed}'] = read(directory / f'seed-{seed}' / 'comparison.json')
    return {'status': 'verified', 'seeds': len(seeds), 'metrics_checked': len(summary['aggregate']) * len(SCORES),
            'evidence_sha256': hashes, 'warnings': ['No decision policy or contemporaneous selection verified.']}


def _checker(directory, summary):
    if _protected(directory, summary):
        return 'protected', None
    if directory.name in ('fusion_metadata', 'fusion_surrounding'):
        parent, _ = read(directory.parent / 'summary.json')
        if _protected(directory.parent, parent):
            return 'protected', None
    partition = summary.get('partition')
    if partition not in (None, 'validation', 'development_validation'):
        return 'other', None
    if 'evaluation_count' in summary and 'comparisons' in summary:
        return 'recognition', audit_recognition
    if 'classifier_per_seed' in summary or directory.name in ('fusion_metadata', 'fusion_surrounding'):
        return 'fusion', audit_fusion
    if partition == 'validation':
        if 'output_hashes' in summary and 'query_images' in summary:
            return 'mmm', audit_mmm
        if 'learned_visual' in summary.get('aggregate', {}) or (directory / 'vector_index.json').is_file():
            return 'observation', _observation
    if 'modality_fusion' in summary:
        return 'parent', None
    development = summary.get('status') in ('DEVELOPMENT_ONLY', 'DEVELOPMENT_VALIDATION_ONLY', 'PROVISIONAL_DEVELOPMENT_ONLY')
    if development or partition == 'validation':
        if isinstance(summary.get('experiment'), dict) and 'runs' in summary['experiment']:
            return 'pilot', audit_legacy
        if 'aggregate' in summary and 'per_seed' in summary:
            return 'aggregate', audit_legacy
    if partition is None and 'raw_image_control' in summary and 'learned_image_control' in summary:
        return 'fusion_pilot', audit_legacy
    return 'other', None


def _inspect(path):
    record = {'kind': 'unknown', 'status': 'unreadable'}
    try:
        summary, record['summary_sha256'] = read(path, 32 << 20)
        if not isinstance(summary, dict):
            raise ValueError
        kind, check = _checker(path.parent, summary)
        record.update(kind=kind, status='protected' if kind == 'protected' else 'unassessed')
        folder = path.parent / 'provenance'
        if kind != 'protected' and (folder.exists() or linked(folder)):
            if not (folder / 'finish.json').is_file():
                record.update(status='incomplete', issues=['Missing final capture.'])
                return record
            start, finish = verify_capture(path.parent)
            record['capture'] = {'start_sha256': finish['start_sha256'], 'outcome_sha256': finish['content_sha256'],
                                 'status': finish['status'], 'selection': start['selection']['kind']}
            if finish['status'] != 'COMPLETED' or finish['artifacts'].get('summary.json') != record['summary_sha256']:
                record.update(status='incomplete', issues=['No completed capture for this summary.'])
                return record
        if check:
            record.update(check(path.parent, summary))
            if summary.get('status') == 'PROVISIONAL_DEVELOPMENT_ONLY':
                record['provisional'] = True
            flags = ('training_approved', 'historical_context_validated', 'trainingDataApproved', 'databaseImportApproved')
            record.setdefault('negative_declarations', []).extend(k for k in flags if summary.get(k) is False)
    except (KeyError, FileNotFoundError, OSError):
        record.update(status='incomplete', issues=['Required evidence is missing or inaccessible.'])
    except (TypeError, ValueError, IndexError, AttributeError, ArithmeticError, RecursionError):
        record.update(status='mismatch' if record['kind'] != 'unknown' else 'unreadable',
                      issues=['Malformed evidence or inconsistent scores.'])
    return record


def _combine(name, copies):
    first = copies[0]
    if len(copies) > 1 and ('summary_sha256' not in first or any(item != first for item in copies[1:])):
        return {'name': name, 'copies': len(copies), 'status': 'conflict', 'variants': copies,
                'issues': ['Archives disagree on summary, supporting evidence or audit outcome.']}
    return {'name': name, 'copies': len(copies), **first}


def _local(path):
    for part in (path.absolute(), *path.absolute().parents):
        if linked(part):
            raise ValueError('Linked input or output paths are excluded')
    return Path(abspath(path))


def audit_history(roots: list[Path], specialist: Path | None = None, output: Path | None = None):
    roots = [_local(root) for root in roots]
    if not roots or any(not root.is_dir() for root in roots):
        raise ValueError('Expected accessible local experiment directories')
    if any(a.is_relative_to(b) for i, a in enumerate(roots) for j, b in enumerate(roots) if i != j):
        raise ValueError('Use distinct, non-overlapping experiment roots')
    if output is not None:
        output = _local(output)
        if any(output.is_relative_to(root) for root in roots):
            raise ValueError('Choose an output outside the input archives')
        if output.exists():
            raise FileExistsError
    groups = defaultdict(list)
    for root in roots:
        base = root.parent if (root / 'summary.json').is_file() else root
        for path in _summaries(root):
            name = path.parent.relative_to(base).as_posix()
            groups[name].append(_inspect(path))
    if not groups:
        raise ValueError('No summary.json files in scope')
    records = [_combine(name, copies) for name, copies in sorted(groups.items())]
    verified = [row for row in records if row['status'] == 'verified']
    totals = {'summary_files_seen': sum(map(len, groups.values())), 'distinct_paths': len(groups),
              'matching_copies': sum(r['copies'] - 1 for r in records if r['status'] != 'conflict'),
              'statuses': dict(Counter(r['status'] for r in records)), 'decisions_created': 0}
    for field in ('metrics_checked', 'ranking_queries_checked', 'prediction_rows_checked'):
        totals[field] = sum(row.get(field, 0) for row in verified)
    report = {'schema': 1, 'mode': 'historical-audit', 'totals': totals, 'records': records,
              'unverified': ['Independent prior selection policy', 'Item-level usage rights',
                             'Registered dataset and output revisions', 'Authority to import decisions']}
    if specialist is not None:
        report['specialist'] = audit_specialist(_local(specialist), roots)
    if output is not None:
        write_bundle(output, {'audit.json': encode(report)})
    return report
