"""Read prior multimodal development diagnostics separately from restoration."""

import json
import re
from collections import Counter
from pathlib import Path


_FAMILIES = {4: ('chronology',), 5: ('alignment', 'geometry'),
             6: ('text_sequence', 'occurrence_sequence', 'visual_neighbour'),
             7: ('parallel',), 8: ('metadata_graph', 'parallel')}
_TASKS = {'metadata_graph': 'metadata_edge_retrieval', 'parallel': 'reviewed_parallel_retrieval'}
_FIELDS = ('label', 'style', 'region', 'language', 'document_type')
_BLOCKS = {
    'Fewer than four held-out artefacts with reviewed production-date intervals',
    'Fewer than four held-out dated, consistently documented artefacts',
    'No cross-artefact dates within matching source/script',
    'Date intervals do not supply at least two definite near and distant artefact pairs',
    'Insufficient recorded target-edge classes',
    'Need independent artefacts in both partitions',
    'No multi-occurrence reference artefacts',
    'No known target edge in reference vocabulary',
    'Reviewed parallel assertions missing; supply evidence sidecar',
    'No independently reviewed parallel assertions in both partitions',
    'No independent cross-artefact reference edges to aggregate',
    'No held-out queries with an attested eligible gallery parallel',
    *(f'Need at least two recorded {field} values in both partitions' for field in _FIELDS),
}


def _read(path):
    if path.is_symlink():
        raise ValueError('Unexpected link in contextual results')
    if not path.exists():
        return None
    if not path.is_file() or path.stat().st_size > 8 * 1024**2:
        raise ValueError('Invalid contextual results file')
    data = json.loads(path.read_text(encoding='utf8'))
    if not isinstance(data, dict) or data.get('reserved_test_evaluated') is not False:
        raise ValueError('Expected development-only contextual results')
    return data


def _row(root, job):
    family, field, priority = job.get('family'), job.get('field'), job.get('priority')
    band, control, weight = job.get('band'), job.get('control'), job.get('weight')
    if (type(priority) is not int or family not in _FAMILIES.get(priority, ())
            or field not in (_FIELDS if family == 'metadata_graph' else (None,))
            or band not in (None, 100, 200, 500) or control not in (None, 'real', 'shuffle', 'group_shuffle')
            or weight not in (None, 0, .25, 1)):
        raise ValueError('Unexpected contextual job specification')
    directory = root / job['id']
    if directory.is_symlink() or (directory.exists() and not directory.is_dir()):
        raise ValueError('Invalid contextual job directory')
    record = _read(directory / 'status.json')
    if record is not None and record.get('job') != job:
        raise ValueError('Contextual status differs from plan')
    status = record.get('status') if record is not None else 'NOT_STARTED'
    if status not in ('NOT_STARTED', 'RUNNING', 'COMPLETE', 'BLOCKED_DATA', 'FAILED'):
        raise ValueError('Unexpected contextual job status')
    reason, scores = '', {}
    if status == 'BLOCKED_DATA':
        reason = record.get('reason')
        if not isinstance(reason, str) or reason not in _BLOCKS:
            reason = 'See original contextual job for data requirements'
    if status == 'FAILED':
        reason = 'See original contextual job for error details'
    if status == 'COMPLETE' and family in _TASKS:
        scores = record
        for key in ('results', 'metrics', _TASKS[family]):
            scores = scores.get(key, {})
            if not isinstance(scores, dict):
                raise ValueError('Malformed contextual retrieval scores')
    top1, rr = scores.get('top1'), scores.get('rr')
    if any(x is not None and (type(x) not in (float, int) or not 0 <= x <= 1) for x in (top1, rr)):
        raise ValueError('Invalid contextual retrieval score')
    return dict(job_id=job['id'], priority=priority, family=family, field=field, band=band, control=control,
                weight=weight, status=status, reason=reason, top1=top1, rr=rr)


def audit(root: Path | None):
    """Summarise prior phase-two status records without loading their config paths or examples."""
    result = dict(status='NOT_AVAILABLE', reserved_test_evaluated=False, counts={}, rows=[],
                  summary={'complete': {}, 'blocked': {}},
                  note='Prior multimodal development diagnostics only. No contextual features enter restoration.')
    if root is None:
        return result
    if '..' in root.parts or any(p.is_symlink() for p in (root, *root.parents)):
        raise ValueError('Unsafe contextual root')
    plan = _read(root / 'plan.json')
    if plan is None:
        return result
    jobs = plan.get('jobs')
    if not isinstance(jobs, list) or not jobs or not all(isinstance(job, dict) for job in jobs):
        raise ValueError('Expected contextual jobs')
    ids = [job.get('id') for job in jobs]
    if not all(isinstance(k, str) and re.fullmatch(r'ctx-[0-9]{5}', k) for k in ids) or len(set(ids)) != len(ids):
        raise ValueError('Invalid or duplicate contextual job IDs')
    rows = [_row(root, job) for job in jobs]
    counts = Counter(f"P{r['priority']}:{r['status']}" for r in rows)
    for label, status in [('complete', 'COMPLETE'), ('blocked', 'BLOCKED_DATA')]:
        result['summary'][label] = dict(Counter('/'.join(filter(None, (r['family'], r['field'])))
                                                  for r in rows if r['status'] == status))
    return dict(result, status='AUDITED', rows=rows, counts=dict(counts))
