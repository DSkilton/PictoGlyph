import json
import unittest

from pictoglyphml.experiments.pg_baselines.interpretation_metrics import summarise


def row(group, truth, scores, decision='abstain', ambiguous=False, supported=True):
    candidates = [dict(value=value, score=score) for value, score in scores]
    return dict(group=group, truth=truth, candidates=candidates, decision=decision, ambiguous_symbol=ambiguous, supported=supported)


class InterpretationMetrics(unittest.TestCase):
    def test_ties_share_remaining_places_even_when_abstaining(self):
        rows = [
            row('a', 'z', [('x', 1), ('y', 1), ('w', 1), ('z', 1)], ambiguous=True),
            row('b', 'z', [('x', 3), ('y', 2), ('w', 1), ('z', 1)]),
        ]
        report = summarise(rows)
        self.assertEqual((report['top1'], report['top3']), (0.125, 0.625))
        self.assertEqual((report['ambiguous_scored'], report['ambiguous_top1']), (1, 0.25))
        self.assertEqual(report['coverage'], 0.0)
        self.assertIsNone(report['suggestion_accuracy'])

    def test_unknown_truth_excluded_and_unseen_or_empty_ranks_miss(self):
        rows = [
            row('a', 'z', [('z', 1)], 'suggest'),
            row('b', 'x', [('z', 1)], supported=False),
            row('b', 'y', []),
            row('c', None, [('z', 1)], 'suggest', ambiguous=True, supported=False),
        ]
        report = summarise(iter(rows))
        self.assertEqual((report['scored'], report['groups'], report['unseen']), (3, 2, 1))
        self.assertEqual((report['top1'], report['top3'], report['group_macro_top1']), (1/3, 1/3, 0.5))
        self.assertEqual((report['coverage'], report['suggestion_accuracy']), (1/3, 1.0))
        self.assertIsNone(report['ambiguous_top1'])

    def test_no_reviewed_answers_returns_null_rates(self):
        report = summarise([row('a', None, [], supported=False)])
        for key, value in report.items():
            if key in {'scored', 'groups', 'unseen', 'ambiguous_scored'}:
                self.assertEqual(value, 0)
            else:
                self.assertIsNone(value)
        json.dumps(report, allow_nan=False)
