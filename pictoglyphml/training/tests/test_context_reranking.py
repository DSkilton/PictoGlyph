import pytest
import torch

from pictoglyphml.evaluation.context_reranking import context_score, document_context, group_scores, exact_rank
from pictoglyphml.training.extended.metrics import ranks


def test_metadata_missing_and_dates():
    a = ('printed_text', 'Edo', (1700, 0))
    assert context_score(a, a) == 1
    assert context_score(a, ('', '', None)) == 0
    assert context_score(a, ('printed_text', 'Edo', (1720, 0))) > context_score(a, ('printed_text', 'Edo', (1850, 0)))
    assert context_score(a, ('handwritten_text', 'Meiji', (1900, 0)), True) == 1


def test_document_control():
    a, b = ('printed_text', 'Edo', (1700, 0)), ('handwritten_text', '', None)
    matrix, refs, queries, mapping = group_scores({'a': a, 'b': b}, {'c': a, 'd': b}, 'shuffled', 17)
    assert mapping == {'c': 'd', 'd': 'c'}
    assert matrix[queries['d'], refs['a']] == 1
    with pytest.raises(ValueError):
        group_scores({'a': a}, {'a': a}, 'visual', 17)
    with pytest.raises(ValueError):
        document_context([{'id': 'x', 'group': 'a'}], {})


def test_exact_ranking():
    ref = torch.tensor([[1., 0.], [1., 0.], [0., 1.]])
    qry = torch.tensor([[1., 0.], [0., 1.]])
    rl, ql = torch.tensor([0, 1, 2]), torch.tensor([1, -1])
    rg, qg = torch.tensor([0, 1, 1]), torch.tensor([0, 0])
    scores = torch.tensor([[-1., 1.]])
    _, expected, nearest = ranks(ref, qry, rl, ql, query_batch=1, reference_batch=1)
    assert exact_rank(ref, qry, rl, ql, rg, qg, scores, 0., 1, 1) == (expected, nearest)
    assert exact_rank(ref, qry, rl, ql, rg, qg, scores, .05, 1, 1) == ([1, 0], [1, 2])
