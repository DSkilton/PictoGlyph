import torch
from pictoglyphml.evaluation.hierarchical_pooling import PrototypeBank, class_ranks, evaluate, MODES


def test_document_balancing_and_fallback():
    vectors = torch.tensor([[1., 0.]]*8 + [[0., 1.], [-1., 0.]])
    labels = torch.tensor([0]*9+[1])
    bank = PrototypeBank(vectors, labels, ['a']*8+['b','c'], {'a':'printed','b':'handwritten','c':'printed'})
    assert bank.flat[0,0] > .99
    assert torch.allclose(bank.document[0], torch.tensor([.7071068,.7071068]))
    assert torch.allclose(bank.matched['handwritten'][1], bank.document[1])
    assert torch.allclose(bank.matched['handwritten'][0], torch.tensor([0.,1.]))
    scores = bank.scores(torch.tensor([[0.,1.]]), ['unknown'])
    assert torch.equal(scores['representation-matched-mean'], scores['document-balanced-mean'])


def test_rank_ties_and_unsupported():
    ranks, preds = class_ranks(torch.tensor([[.5,.5,.1],[.5,.5,.1],[.2,.4,.1]]), torch.tensor([1,0,-1]))
    assert ranks.tolist() == [2,1,0]
    assert preds.tolist() == [0,0,1]


def test_matched_evaluation():
    vectors = torch.tensor([[1.,0.],[.9,.1],[0.,1.],[.1,.9]])
    bank = PrototypeBank(vectors, torch.tensor([0,0,1,1]), ['a','b','a','b'], {'a':'printed','b':'handwritten'})
    result = evaluate(bank, torch.tensor([[1.,0.],[0.,1.]]), torch.tensor([0,1]), ['printed','handwritten'], query_batch=1)
    assert set(result) == set(MODES)
    assert all(ranks == [1,1] and predicted == [0,1] for ranks,predicted in result.values())
