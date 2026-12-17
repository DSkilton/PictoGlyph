import csv
import json

import pytest

from pictoglyphml.evaluation.expert_contributions import analyse, shapley


def test_shapley():
    values = {frozenset(): 0.0, frozenset(['a']): 0.6, frozenset(['b']): 0.2, frozenset(['a', 'b']): 0.7}
    assert shapley(['a', 'b'], values) == pytest.approx({'a': 0.55, 'b': 0.15})
    del values[frozenset(['a'])]
    with pytest.raises(ValueError):
        shapley(['a', 'b'], values)


def test_report(tmp_path):
    report = {'names': ['a', 'b'], 'fractions': [0, 0.5], 'status': 'COMPLETE', 'strategy': 'all', 'test_evaluated': False, 'combinations': 3}
    (tmp_path/'report.json').write_text(json.dumps(report))
    path = tmp_path/'subset-comparison.csv'
    with path.open('w', newline='') as stream:
        fields = ['subset', 'expert_count', 'fraction', 'method', 'quality_policy', 'accuracy', 'balanced_accuracy', 'macro_f1']
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for fraction in report['fractions']:
            for subset, count, score in [('a', 1, .6), ('b', 1, .2), ('a+b', 2, .7)]:
                writer.writerow(dict(subset=subset, expert_count=count, fraction=fraction, method='soft_gate', quality_policy='image-and-availability', accuracy=score, balanced_accuracy=score, macro_f1=score))
            writer.writerow(dict(subset='a+b|image-quality-only', expert_count=2, fraction=fraction, method='soft_gate', quality_policy='image-only', accuracy=.9, balanced_accuracy=.9, macro_f1=.9))
    result, best = analyse(tmp_path, tmp_path/'output')
    assert len(result) == 12 and len(best) == 12
    assert result[0]['shapley_pp'] == pytest.approx(55)
    assert (tmp_path/'output'/'shapley.csv').exists()
    lines = path.read_text().splitlines()
    path.write_text('\n'.join(lines[:-2])+'\n')
    with pytest.raises(ValueError, match='Missing coalition'):
        analyse(tmp_path, tmp_path/'incomplete')
