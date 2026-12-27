from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

import numpy as np

from pictoglyphml.experiments.pg_discovery_research import history as h


def record(key, lines, place, a, b, split='train'):
    seq = [list(line) for line in lines]
    return dict(group=key, sequence_ids=[key] * len(seq), split=split, sequences=seq,
                tokens=[x for row in seq for x in row], region=place, language='grc', ordered=True,
                region_basis='origPlace_modern_locality', date_min=a, date_max=b, date_basis='origDate')


def sample():
    return {'sicily-greek': [record('a', ['αγγ', 'αβ'], 'A', -200, -150),
                             record('b', ['ββ'], 'B', -3, -1),
                             record('c', ['αγ'], 'A', 1, 40),
                             record('d', ['αβ'], 'C', 40, 41),
                             record('q', ['γβ', 'αβ'], 'A', 1, 11, 'validation'),
                             record('r', ['βγ'], 'B', 1, 20, 'validation'),
                             record('s', ['αδ'], 'B', -300, -201, 'validation')]}


class HistoryTests(unittest.TestCase):
    def test_strict_history_year_zero_and_controls(self):
        train, val = h._panels(sample(), 'sicily-greek', 'full')
        weights, audit = h._weights(train, val[0])
        self.assertEqual((audit['earlier'], audit['local'], audit['closest_lag']), (2, 1, 1))
        for column, row in enumerate(train):
            if row['date_max'] >= 1:
                self.assertFalse(weights[:, column].any())
        previous, time, place, both, shuffled = weights
        np.testing.assert_allclose(previous, [1, 1, 0, 0])
        self.assertGreater(time[1], time[0])
        self.assertAlmostEqual(place[0] / place[1], 3.)
        np.testing.assert_allclose(sorted(both), sorted(shuffled))
        self.assertFalse(h._weights(train, val[2])[0].any())

    def test_period_intervals_and_boundaries(self):
        item = record('a', ['αβ', 'βα'], 'A', -200, -1)
        self.assertEqual(h._pairs(item), [('α', 'β'), ('β', 'α')])
        cells = list(h._periods([item, dict(item, date_max=2)]))
        self.assertEqual(len(cells), 1)
        self.assertEqual((cells[0]['date_min'], cells[0]['date_max']), (-200, -1))
        self.assertEqual(cells[0]['training_groups'], ['a'])
        for change in [dict(date_max=0), dict(region=''), dict(date_min=12, date_max=-1),
                       dict(region_basis='modern_storage'), dict(region='Sicily')]:
            data = sample()
            data['sicily-greek'][0].update(change)
            self.assertEqual(len(h._panels(data, 'sicily-greek', 'full')[0]), 3)

    def test_disjoint_records_and_order(self):
        for change in [dict(split='test'), dict(ordered=False), dict(group='q'), dict(language='Latin'),
                       dict(sequence_ids=['r', 'r']), dict(tokens=['γ'])]:
            data = sample()
            data['sicily-greek'][0].update(change)
            with self.assertRaises(ValueError):
                h._panels(data, 'sicily-greek', 'full')

    def test_abstention_ties_and_unseen(self):
        scores = np.array([[0., 0.], [1., 1.], [1., 1.], [0., 1.]])
        labels = np.array([0, 1, -1, 0])
        np.testing.assert_allclose(h._credit(scores, labels, 1), [0, .5, 0, 0])
        np.testing.assert_allclose(h._credit(scores, labels, 3), [0, 1, 0, 0])

    @unittest.skipUnless(find_spec('torch'), 'Requires PyTorch')
    def test_same_queries_forecast_and_audit(self):
        with TemporaryDirectory() as tmp:
            stage = Path(tmp)
            full = h.p55(sample(), 'full', 'cpu', stage)
            before = (stage/'sicily-greek-evolution-audit.jsonl').read_text()
            data = sample()
            data['sicily-greek'][2] = record('c', ['αζ'], 'A', 1, 40)
            self.assertEqual(full, h.p55(data, 'full', 'cpu', stage))
            self.assertEqual(before, (stage/'sicily-greek-evolution-audit.jsonl').read_text())
            data['sicily-greek'][4] = record('q', ['γζ', 'αδ'], 'A', 1, 11, 'validation')
            h.p55(data, 'full', 'cpu', stage)
            audit = [json.loads(r) for r in (stage/'sicily-greek-evolution-audit.jsonl').read_text().splitlines()]
            self.assertEqual(audit[0]['leaders'], json.loads(before.splitlines()[0])['leaders'])
            self.assertFalse(any(audit[0]['top1'].values()))
            self.assertFalse(any(audit[2]['top1'].values()))
            selected = h.p55(sample(), 'selected-17', 'cpu', stage)
            self.assertEqual(len({r['eval_sha256'] for r in full + selected}), 1)
            self.assertEqual({r['n'] for r in full + selected}, {4})
            self.assertTrue(all(r['status'] == 'BLOCKED_DATA' for r in selected if r['method'] == 'combined'))
