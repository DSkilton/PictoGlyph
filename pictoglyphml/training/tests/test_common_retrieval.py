import hashlib

import numpy as np
import pytest

from pictoglyphml.evaluation.common_retrieval import aggregate, evaluate, prepare_vectors


def fixture(tmp_path, extra=False):
    rows = [{'id': 'a', 'label': 'x', 'group': 't', 'partition': 'train'}, {'id': 'b', 'label': 'y', 'group': 't', 'partition': 'train'}, {'id': 'q', 'label': 'y', 'group': 'v', 'partition': 'validation'}, {'id': 'u', 'label': 'z', 'group': 'v', 'partition': 'validation'}, {'id': 'test', 'label': 'x', 'group': 'holdout', 'partition': 'test'}]
    path = tmp_path/'vectors.npz'
    ids = ['q', 'b', 'u', 'a'] + (['test'] if extra else [])
    np.savez(path, ids=np.array(ids), identity=np.array([[1., 0.]]*len(ids), dtype=np.float32))
    return {'vector_path': path, 'vector_key': 'identity', 'summary': {'job_id': 'example', 'vectors_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}}, rows


def test_manifest_ties_and_unsupported(tmp_path):
    run, rows = fixture(tmp_path)
    summary, detail = evaluate(run, rows)
    assert [r['rank'] for r in detail] == [2, 0]
    assert [r['nearest_id'] for r in detail] == ['a', 'a']
    assert summary['mrr'] == 0.25 and summary['top_5'] == 0.5 and summary['top_1'] == 0
    assert aggregate('example', detail, 'group')[0]['mrr'] == .25


def test_holdout_rejected(tmp_path):
    run, rows = fixture(tmp_path, extra=True)
    with pytest.raises(ValueError, match='exactly the development IDs'):
        prepare_vectors(run, rows)
