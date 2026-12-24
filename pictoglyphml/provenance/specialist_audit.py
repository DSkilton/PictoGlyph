import csv
import io
import re
import stat
from pathlib import Path

from .files import digest, encode, read, sha256


_METRICS = ('top_1', 'top_5', 'top_10', 'mrr', 'macro_top_1')
_SOURCES = {
    'views': ('summary.json', 'summary.csv', 'augmentation_audit.json'),
    'augmentation_training': ('summary.json', 'summary.csv', 'configuration.json'),
    'moe': ('summary.json', 'configuration.json'),
    'gate': ('report.json', 'subset-comparison.csv'),
}


class _Protected(Exception):
    pass


def _safe(path):
    for component in (*reversed(path.absolute().parents), path.absolute()):
        try:
            info = component.lstat()
        except FileNotFoundError:
            return False
        if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError('Linked evidence is excluded')
    return True


def _source(path):
    if not _safe(path) or not path.is_file():
        return None
    if path.suffix == '.json':
        return read(path)
    with path.open('rb') as stream:
        raw = stream.read((8 << 20) + 1)
    if len(raw) > 8 << 20:
        raise ValueError('Oversized CSV')
    rows = csv.DictReader(io.StringIO(raw.decode('utf-8'), newline=''), strict=True)
    if not rows.fieldnames or len(rows.fieldnames) != len(set(rows.fieldnames)):
        raise ValueError('Invalid CSV header')
    return list(rows), sha256(raw)


def _moe(summary, legacy):
    if summary['partition'] != 'validation' or summary.get('test_vectors_loaded', False) is not False:
        raise _Protected
    if not legacy:
        aggregate = summary['aggregate']
        if set(aggregate) != {'dense', 'moe'}:
            raise ValueError('Unexpected model set')
        return [dict(method=name, metric=key, mean=aggregate[name][key]['mean'], std=aggregate[name][key]['std'])
                for name in ('dense', 'moe') for key in _METRICS]
    if summary['test_vectors_loaded'] is not False or summary['training_completed'] is not True:
        raise ValueError('Incomplete expert comparison')
    learned = summary['models']['learned']
    methods = {'uniform': summary['models']['uniform']['metrics'], 'learned': learned['metrics'],
               'equal_gate_ablation': learned['equal_gate_ablation_metrics'],
               'rgb_expert': learned['rgb_expert_metrics'], 'shape_expert': learned['shape_expert_metrics']}
    rows = []
    for name, metrics in methods.items():
        scores = metrics['all_queries']
        if scores['queries'] != summary['query_images']:
            raise ValueError('Query count changed')
        for key in _METRICS:
            score = metrics['macro_top_1_supported'] if key == 'macro_top_1' else scores[key]
            if type(score) not in (int, float) or not 0 <= score <= 1:
                raise ValueError('Unexpected metric')
            rows.append(dict(method=name, metric=key, mean=score, std=None))
    return rows


def _reconstruct(kind, sources):
    if kind == 'gate':
        report = sources['report.json']
        if report['test_evaluated'] is not False:
            raise _Protected
        if report['status'] != 'COMPLETE':
            raise ValueError('Incomplete gate')
        rows = sources['subset-comparison.csv']
        maximum = max(int(row['expert_count']) for row in rows)
        fields = ('fraction', 'accuracy', 'balanced_accuracy', 'macro_f1', 'oracle_accuracy')
        return [dict(subset=r['subset'], method=r['method'], **{k: float(r[k]) for k in fields})
                for r in rows if int(r['expert_count']) == maximum and r['quality_policy'] == 'image-and-availability']
    summary = sources['summary.json']
    if kind == 'moe':
        return _moe(summary, len(sources) == 1)
    if summary['status'] != 'DEVELOPMENT_VALIDATION_ONLY':
        raise _Protected
    if kind == 'views':
        audit = sources['augmentation_audit.json']
        if audit['validation_augmented'] != 0 or audit['test_augmented'] != 0:
            raise _Protected
    elif (summary['primary_gallery'], summary['secondary_gallery']) != ('original_gallery', 'pooled_gallery'):
        raise ValueError('Unexpected gallery protocol')
    return [dict(method=row['method'], cohort=row['cohort'], support=int(row['support']), queries=int(row['queries']),
                 mrr=float(row['mrr']), top_1=float(row['top_1'])) for row in sources['summary.csv']]


def _verify(kind, run, roots, result):
    folder = run['folder']
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,119}', folder):
        raise ValueError('Unsafe directory name')
    names = ('summary.json',) if kind == 'moe' and folder == 'mmm-moe-v1' else _SOURCES[kind]
    hashes = run['source_sha256']
    if not isinstance(hashes, dict) or set(hashes) != set(names) or not result['rows']:
        raise ValueError('Unexpected source declarations')
    expected = {name: digest(hashes[name]) for name in names}
    candidates = [Path(root) for root in roots]
    if kind == 'gate':
        candidates.extend(root.parent / 'annotations' for root in tuple(candidates) if root.name == 'experiments')
    matching, conflicts, partial = set(), set(), False
    sources = {}
    for root in dict.fromkeys(candidates):
        directory = root / folder
        if not _safe(directory) or not directory.is_dir():
            continue
        if (directory / 'evaluation_manifest.json').exists():
            raise _Protected
        result['copies'] += 1
        for name in names:
            source = _source(directory / name)
            if source is None:
                partial = True
            elif source[1] != expected[name]:
                conflicts.add(name)
            else:
                matching.add(name)
                sources[name] = source[0]
    result['verified_files'] = len(matching - conflicts)
    if conflicts:
        result.update(status='mismatch', issues=['One or more source copies differ from the recorded digests.'])
    elif partial or not sources:
        result.update(status='incomplete', issues=['Original specialist files are missing or incomplete.'])
    elif encode(_reconstruct(kind, sources)) != encode(run['rows']):
        result.update(status='mismatch', issues=['Reconstructed specialist rows differ from the recorded report.'])
    else:
        result.update(status='verified', verified_rows=result['rows'])


def audit_specialist(path: Path, roots: list[Path]) -> dict:
    if not _safe(path):
        raise ValueError('Missing specialist report')
    report, fingerprint = read(path)
    if (not isinstance(report, dict) or report.get('schema') != 1 or not isinstance(report.get('runs'), dict)
            or not report['runs'] or not set(report['runs']) <= _SOURCES.keys()):
        raise ValueError('Invalid specialist report')
    results = {}
    for kind, run in report['runs'].items():
        if not isinstance(run, dict) or not isinstance(run.get('rows'), list):
            raise ValueError('Invalid specialist records')
        files = 1 if kind == 'moe' and run.get('folder') == 'mmm-moe-v1' else len(_SOURCES[kind])
        result = dict(rows=len(run['rows']), verified_rows=0, files=files, verified_files=0, copies=0, issues=[])
        try:
            _verify(kind, run, roots, result)
        except _Protected:
            result.update(status='protected', issues=['Development-only conditions are unconfirmed.'])
        except OSError:
            result.update(status='incomplete', issues=['Specialist evidence is inaccessible.'])
        except (ValueError, KeyError, TypeError, AttributeError, csv.Error, OverflowError, RecursionError):
            result.update(status='mismatch', issues=['Unsafe or malformed specialist evidence.'])
        results[kind] = result
    totals = {key: sum(r[key] for r in results.values()) for key in ('rows', 'verified_rows', 'files', 'verified_files')}
    return dict(**totals, runs=results, sha256=fingerprint)
