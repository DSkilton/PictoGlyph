import pytest
import torch

from pictoglyphml.evaluation.context_ablation import CONDITIONS, FEATURES, feature_scores, paired_metrics, score_matrix


def test_feature_isolation():
    a = ('printed_text','Edo',(1700,0))
    b = ('handwritten_text','Edo',(1800,0))
    train, val = {'a':a},{'b':b}
    assert feature_scores(a, ('','',None)) == dict.fromkeys(FEATURES, 0.)
    matrices = {name:score_matrix(train,val,fields)[0] for name,fields in CONDITIONS.items()}
    assert matrices['representation'].item() == pytest.approx(-1/3)
    assert matrices['period'].item() == pytest.approx(1/3)
    assert matrices['chronology'].item() < 0
    assert torch.allclose(matrices['all'], matrices['representation']+matrices['period']+matrices['chronology'])
    assert torch.allclose(matrices['all'], matrices['without-representation']+matrices['representation'])
    assert matrices['visual'].item() == 0
    with pytest.raises(ValueError):
        score_matrix(train,train,FEATURES)


def test_paired_counts():
    result = paired_metrics([2,1,8,1,0], [1,3,6,1,0])
    assert result['corrected'] == result['regressed'] == 1
    assert result['improved'] == 2 and result['worsened'] == 1
    assert result['unchanged'] == 2 and result['net_top1'] == 0
    assert result['unsupported'] == 1
    with pytest.raises(ValueError):
        paired_metrics([0],[1])
