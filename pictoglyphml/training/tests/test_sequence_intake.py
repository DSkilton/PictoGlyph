import csv
import json
from pathlib import Path

import pytest

from pictoglyphml.training.sequence.intake import MEH_FIELDS, SOURCE_STATUS, prepare_meh, profile_manifest
from pictoglyphml.training.sequence.pilot import CHECKS, digest, load_release
from pictoglyphml.training.sequence.release import publish
from pictoglyphml.training.sequence.statistical import BackoffModel, evaluate, run


def manifest(tmp_path, invalid=None):
    source = tmp_path / 'source'
    source.mkdir()
    path = source / 'meh.csv'
    rows = []
    for i, sequence in enumerate((['A1', 'A2', 'A1', 'A2'], ['A2', 'A1', 'A3', 'A2'], ['A1', 'A1', 'A2', 'A2'])):
        raw_signs = [{'label': 'Hieroglyph', 'text': s} for s in sequence]
        parent = dict.fromkeys(MEH_FIELDS, '')
        parent.update(dataset='MEH', annotation_file='annotations.json', annotation_sha256='a'*64, record_index=str(i), split_group=f'page-{i}', status=SOURCE_STATUS, image_sha256=str(i)*64)
        rows.append(dict(parent, level='page'))
        line = dict(parent, level='line', line_index='0', direction='rtl', raw_annotation=json.dumps({'hieroglyphs': raw_signs}))
        rows.append(line)
        signs = [dict(line, level='sign', sign_index=str(j), source_label='Hieroglyph', gardiner=s['text'], raw_annotation=json.dumps(s)) for j, s in enumerate(raw_signs)]
        if i == 0:
            if invalid == 'gap': signs.pop(1)
            if invalid == 'status': signs[1]['status'] = 'REVIEW_REQUIRED'
            if invalid == 'duplicate': signs[1]['sign_index'] = '0'
            if invalid == 'token': signs[1]['gardiner'] = 'Z9'
            if invalid == 'direction': signs[1]['direction'] = 'ltr'
        rows.extend(reversed(signs))
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted(MEH_FIELDS))
        writer.writeheader()
        writer.writerows(rows)
    return path


def prepared(tmp_path):
    path = manifest(tmp_path)
    out = tmp_path / 'candidate'
    report = prepare_meh(path, out)
    rows = [json.loads(line) for line in (out / 'candidates.jsonl').read_text().splitlines()]
    return out, report, rows


def review_file(out, rows, tmp_path):
    location = tmp_path / 'review'
    location.mkdir()
    review = location / 'review.json'
    data = {'candidate_sha256': digest(out / 'candidates.jsonl'), 'training_approved': True, 'reviewer': 'synthetic fixture only', 'checks': dict.fromkeys(CHECKS, True), 'approved_ids': [r['id'] for r in rows], 'group_assignments': {r['provisional_group']: {'group': f'doc-{i}', 'partition': p} for i, (r, p) in enumerate(zip(rows, ('train', 'validation', 'test')))}}
    review.write_text(json.dumps(data))
    return review, data


def test_prepare_and_profile(tmp_path):
    path = manifest(tmp_path)
    profile = profile_manifest(path)
    assert profile['counts']['level'] == {'page': 3, 'line': 3, 'sign': 12}
    report = prepare_meh(path, tmp_path / 'candidate')
    rows = [json.loads(s) for s in (tmp_path / 'candidate' / 'candidates.jsonl').read_text().splitlines()]
    assert report['candidate_lines'] == 3 and report['signs'] == 12
    assert rows[0]['signs'] == ['A1', 'A2', 'A1', 'A2']
    assert all(r['reading_order_verified'] is False and r['training_approved'] is False and 'partition' not in r for r in rows)
    assert digest(path) == report['source_sha256']
    with pytest.raises(ValueError):
        prepare_meh(path, tmp_path / 'candidate')


@pytest.mark.parametrize('invalid', ['gap', 'status', 'duplicate', 'token', 'direction'])
def test_reject_entire_invalid_line(tmp_path, invalid):
    path = manifest(tmp_path, invalid)
    report = prepare_meh(path, tmp_path / 'candidate')
    assert report['candidate_lines'] == 2 and report['rejected_lines'] == 1


def test_release_and_baselines(tmp_path):
    out, _, rows = prepared(tmp_path)
    review, _ = review_file(out, rows, tmp_path)
    release = tmp_path / 'approved'
    report = publish(out / 'candidates.jsonl', review, release)
    assert report['rows'] == 3 and report['test_evaluated'] is False
    loaded = load_release(release / 'sequences.jsonl', release / 'approval.json')
    assert len(loaded) == 3
    for task, modes in [('next', 3), ('restore', 4)]:
        result = run(release / 'sequences.jsonl', release / 'approval.json', tmp_path / task, task)
        assert len(result['results']) == modes
        assert result['vocabulary_size'] == 2 and result['test_evaluated'] is False
        for metric in result['results'].values():
            assert metric['supported'] == metric['targets'] - 1
            assert metric['macro_group_top1_all'] == metric['top1_all']
    changed = [dict(r, signs=['Z9', 'Z8', 'Z7']) if r['partition'] == 'test' else r for r in loaded]
    assert evaluate(changed, 'next') == evaluate(loaded, 'next')


@pytest.mark.parametrize('invalid', ['hash', 'approval', 'group', 'unknown', 'checks', 'protected'])
def test_release_rejects_invalid_review(tmp_path, invalid):
    out, _, rows = prepared(tmp_path)
    review, data = review_file(out, rows, tmp_path)
    if invalid == 'hash': data['candidate_sha256'] = 'invalid'
    if invalid == 'approval': data['training_approved'] = False
    if invalid == 'group': data['group_assignments'][rows[1]['provisional_group']]['group'] = 'doc-0'
    if invalid == 'unknown': data['approved_ids'].append('does-not-exist')
    if invalid == 'checks': data['checks']['rights'] = False
    if invalid == 'protected':
        rows[0]['source_split'] = 'test'
        path = out / 'candidates.jsonl'
        path.write_text('\n'.join(map(json.dumps, rows)))
        data['candidate_sha256'] = digest(path)
    review.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        publish(out / 'candidates.jsonl', review, tmp_path / 'approved')
    assert not (tmp_path / 'approved').exists()


def test_sparse_ranking_matches_dense():
    examples = [('g', (2,), (), 2), ('g', (2,), (), 2), ('g', (2,), (), 4), ('g', (3,), (), 3)]
    model = BackoffModel('bigram', 6).fit(examples)
    counts = {2: 2, 4: 1}
    ordered = sorted(range(2, 8), key=lambda t: (-counts.get(t, 0), t))
    for target in range(2, 8):
        assert model.predict_rank((2,), (), target)[0] == ordered.index(target) + 1
    assert model.predict_rank((2,), (), 1) == (None, None)


def test_lire_profile(tmp_path):
    pa = pytest.importorskip('pyarrow')
    pq = pytest.importorskip('pyarrow.parquet')
    from pictoglyphml.training.sequence.intake import profile_lire
    path = tmp_path / 'lire.parquet'
    pq.write_table(pa.table({'LIST-ID': ['1', '2'], 'clean_text_conservative': ['ABC', None], 'not_before': [-50, None]}), path)
    report = profile_lire(path)
    assert report['rows'] == 2 and report['nonempty']['clean_text_conservative'] == 1
    assert report['training_approved'] is False
