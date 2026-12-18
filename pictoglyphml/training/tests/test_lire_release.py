import json
import random
import string
from pathlib import Path

import pytest

from pictoglyphml.training.sequence.lire import prepare
from pictoglyphml.training.sequence.lire_release import draft, partition_components, publish
from pictoglyphml.training.sequence.pilot import CHECKS, digest, load_release
from pictoglyphml.training.sequence.statistical import evaluate


def fixture(tmp_path):
    rng = random.Random(13)
    texts = [''.join(rng.choices(string.ascii_uppercase, k=40)) for _ in range(30)]
    texts += [texts[0], texts[1][:-1] + ('A' if texts[1][-1] != 'A' else 'B')]
    rows = [{'LIST-ID': str(i), 'EDCS-ID': str(i), 'EDH-ID': None, 'trismegistos_uri': None, 'language': 'L', 'clean_text_conservative': text, 'province_label_clean': 'Roma', 'material_clean': None, 'not_before': 10, 'not_after': 100} for i, text in enumerate(texts)]
    records, summary = prepare(rows)
    source = tmp_path / 'candidates'
    source.mkdir()
    path = source / 'candidates.jsonl'
    path.write_text(''.join(json.dumps(r) + '\n' for r in records))
    summary.update(candidates_sha256=digest(path), source_sha256='synthetic')
    (source / 'summary.json').write_text(json.dumps(summary))
    return path


def approved(directory):
    path = directory / 'review-template.json'
    review = json.loads(path.read_text())
    review.update(reviewer='synthetic-test-only', training_approved=True, approve_all_remaining_rows=True, checks=dict.fromkeys(CHECKS, True), evidence=dict.fromkeys(CHECKS, 'synthetic fixture only'))
    path.write_text(json.dumps(review))
    return path


def test_draft_reproducible_and_grouped(tmp_path):
    path = fixture(tmp_path)
    a, b = tmp_path / 'draft-a', tmp_path / 'draft-b'
    result = draft(path, a, limit=31)
    draft(path, b, limit=31)
    assert result['selected_rows'] == 31
    assert result['similar_pairs'] >= 1
    assert result['final_components'] < 31
    assert (a / 'draft.jsonl').read_bytes() == (b / 'draft.jsonl').read_bytes()
    rows = [json.loads(line) for line in (a / 'draft.jsonl').read_text().splitlines()]
    groups = {}
    for row in rows:
        assert row['training_approved'] is False
        assert groups.setdefault(row['group'], row['proposed_partition']) == row['proposed_partition']
    assert len({r['provisional_group'] for r in rows}) == len(rows)
    assert {r['proposed_partition'] for r in rows} == {'train', 'validation', 'test'}


def test_publish_and_existing_baselines(tmp_path):
    directory = tmp_path / 'draft'
    draft(fixture(tmp_path), directory, limit=31)
    output = tmp_path / 'release'
    result = publish(directory, approved(directory), output)
    assert result['rows'] == 31 and result['test_evaluated'] is False
    rows = load_release(output / 'sequences.jsonl', output / 'approval.json')
    for task in ('next', 'restore'):
        summary, groups = evaluate(rows, task)
        assert summary['test_evaluated'] is False and groups
        assert summary['results']['trigram']['coverage'] == 1


@pytest.mark.parametrize('failure', ['unapproved', 'missing_evidence', 'changed_draft', 'changed_pairs', 'unknown_exclusion'])
def test_release_refuses_invalid_review(tmp_path, failure):
    directory = tmp_path / 'draft'
    draft(fixture(tmp_path), directory, limit=31)
    review = directory / 'review-template.json'
    if failure != 'unapproved':
        review = approved(directory)
        data = json.loads(review.read_text())
        if failure == 'missing_evidence':
            data['evidence']['reserved_holdouts'] = ''
        elif failure == 'unknown_exclusion':
            data['excluded_ids'] = ['nonexistent']
        elif failure == 'changed_draft':
            with (directory / 'draft.jsonl').open('a') as stream:
                stream.write('\n')
        else:
            with (directory / 'similar_pairs.csv').open('a') as stream:
                stream.write('\n')
        review.write_text(json.dumps(data))
    output = tmp_path / 'release'
    with pytest.raises(ValueError):
        publish(directory, review, output)
    assert not output.exists()


def test_candidate_checksum(tmp_path):
    path = fixture(tmp_path)
    with path.open('a') as stream:
        stream.write('\n')
    with pytest.raises(ValueError, match='checksum'):
        draft(path, tmp_path / 'draft')


def test_transitive_near_duplicate_components(monkeypatch):
    rows = [{'id': str(i), 'provisional_group': str(i), 'signs': list('ABCDEF')} for i in range(6)]
    monkeypatch.setattr('pictoglyphml.training.sequence.lire_release.similar_pairs', lambda rows, threshold: [(0, 1, .9), (1, 2, .9)])
    partition_components(rows, 17, .85)
    assert len({r['group'] for r in rows[:3]}) == 1
    assert len({r['proposed_partition'] for r in rows[:3]}) == 1
