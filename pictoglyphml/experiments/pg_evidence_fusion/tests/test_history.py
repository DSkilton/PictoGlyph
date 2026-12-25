import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from pictoglyphml.experiments.pg_evidence_fusion import history


def row(key, site, start, end=None, token='α', split='train'):
    return dict(group=key, region=site, date_min=start, date_max=start if end is None else end, tokens=[token],
                split=split, region_basis='catalogue', date_basis='origDate', ids=[key])


class HistoryTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        self.val = [row(g, 'A', 200, split='validation') for g in ['q1', 'q2']]
        self.train = [row('a', 'A', 50), row('b', 'B', 199, token='β'), row('c', 'C', 49, token='γ')]

    def run_arm(self, train, val):
        return history.run(train, val, None, None, 17, self.out)

    def test_joint_previous_interval_control_and_unsupported_tie(self):
        extra = [row('d', 'A', 200, token='β'), row('e', 'B', 120, 201), row('f', 'C', 49, 101)]
        val = self.val + [row('q3', 'C', 100, split='validation')]
        a = self.run_arm(self.train + extra, val)
        self.assertEqual(a['P25']['status'], 'BLOCKED_DATA')
        self.assertEqual(a['P24']['value'], 1/3)
        self.assertEqual(a['P24']['n'], 3)
        self.assertEqual(a['P24']['supported'], 2)
        self.assertEqual(a['P24']['supported_means']['recent_only'], .5)
        b = self.run_arm(self.train[:1], val)
        self.assertEqual(b['P24']['status'], 'BLOCKED_DATA')
        self.assertEqual(a['P24']['validation_keys_sha256'], b['P24']['validation_keys_sha256'])

    def test_nearest_recent_distinct_place(self):
        rows = self.train + [row('x', 'D', 100), row('y', 'E', 48, token='β')]
        x = dict(a=0, b=1, c=2, x=.8, y=.3, q1=0, q2=0)
        locations = {g: ((37, lon), set(), {}) for g, lon in x.items()}
        with patch.object(history.networks, '_places', return_value=locations):
            result = history.run(rows, self.val, 'mock', None, 17, self.out)['P24']
        self.assertEqual(result['value'], .5)
        self.assertEqual(result['supported_means']['local_past'], 0.)
        detail = json.loads((self.out / 'place-time.jsonl').read_text().splitlines()[0])
        self.assertEqual((detail['recent_site'], detail['past_site']), ('D', 'E'))

    def test_time_supported_layers_use_training_links_and_name_stripped_profiles(self):
        rows = [row('a', 'A', 175, 200), row('b', 'B', 200, 225), row('c', 'C', 200)]
        places = {'a': ((0, 0), {'one'}, {'α': 1.}),
                  'b': ((0, 1), {'one'}, {'α': 1.}),
                  'c': ((0, 1.1), {'two'}, {'β': 1.}),
                  'q1': ((0, 0), {'two'}, {'α': 1.}),
                  'q2': ((0, 0), set(), {'α': 1.})}
        path = self.out / 'empty.zip'
        ZipFile(path, 'w').close()
        coast = {frozenset(('A', 'C'))}
        with patch.object(history.networks, '_places', return_value=places), \
                patch.object(history.routes, '_routes', return_value=({'A': (0, 0)}, coast)), \
                patch.object(history.routes, '_site', side_effect=lambda r, *_: r['region']), \
                patch.object(history.isicily, '_verified'):
            result = history.run(rows, self.val, path, self.out, 17, self.out)['P25']
        self.assertEqual(result['both_layers'], 2)
        self.assertEqual(result['value'], 0.)
        self.assertEqual(result['layers']['coastal']['value'], -1.)
        self.assertEqual(result['layers']['shared_name']['value'], 1.)
        readout = json.loads((self.out / 'historical-links.jsonl').read_text().splitlines()[0])
        self.assertEqual(readout['layers']['shared_name'][0]['evidence']['training_groups'], ['a', 'b'])
        for replacement in [dict(date_min=201), dict(region='A')]:
            changed = [rows[0], rows[1] | replacement, rows[2]]
            self.assertFalse(history._name_graph(changed, places))
        places['c'] = ((0, 2), {'two'}, {'β': 1.})
        result = history._graph(rows, self.val, places, path, None, self.out)
        self.assertEqual(result['status'], 'BLOCKED_DATA')
        self.assertEqual(result['supported'], 0)

    def test_rejects_mixed_sources_bad_intervals_and_shared_components(self):
        for update in (dict(split='test'), dict(group='q1'), dict(ids=['q1']), dict(date_max=12),
                       dict(region_basis='different'), dict(date_basis='different')):
            with self.subTest(update=update), self.assertRaises(ValueError):
                self.run_arm([self.train[0] | update], self.val)
