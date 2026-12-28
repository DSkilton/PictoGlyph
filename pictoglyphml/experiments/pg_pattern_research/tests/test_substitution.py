import json
import tempfile
import unittest
from pathlib import Path

from pictoglyphml.experiments.pg_pattern_research import substitution as sub


def parent(number, *runs, site='HT', split='train'):
    return dict(group=f'linear-a:{site} {number}', split=split, meta=dict(site=site),
                ordered=True, sequences=[list(r) for r in runs], tokens=list(''.join(runs)))


class SubstitutionTests(unittest.TestCase):
    def setUp(self):
        self.train = [parent(1, 'AXB'), parent(2, 'AYB')]
        self.held = [parent(3, 'AXB', split='validation')]

    def test_links_require_different_parents_and_respect_gaps(self):
        self.assertFalse(sub._links([parent(1, 'AXB', 'AYB')]))
        self.assertFalse(sub._links([parent(1, 'AX', 'B'), parent(2, 'AYB')]))
        pair, = sub._links(self.train)
        self.assertEqual(pair['signs'], ('X', 'Y'))
        self.assertEqual(pair['frames'], [('A', 'B')])

    def test_ties_and_unseen_without_training_on_answers(self):
        seen, = sub._score(self.train, self.held, 'cpu')
        changed = [parent(3, 'AZB', split='validation')]
        unseen, = sub._score(self.train, changed, 'cpu')
        self.assertEqual(seen['leaders'], ['X', 'Y'])
        self.assertEqual(seen['leaders'], unseen['leaders'])
        self.assertEqual(seen['scores']['substitution'], .5)
        self.assertEqual(seen['scores']['counts'], .5)
        self.assertFalse(unseen['supported'])
        self.assertTrue(all(v == 0 for v in unseen['scores'].values()))

    def test_long_formula_ignores_answer_and_filters_either_direction(self):
        train = [parent(1, 'LAXBR'), parent(2, 'RBYAL'), parent(3, 'AOB')]
        for answer in ('X', 'Q'):
            held = [parent(4, 'LA'+answer+'BR')]
            record = sub._score(train, held, 'cpu')[1]
            self.assertEqual(list(record['omitted']), [r['group'] for r in train[:2]])
            self.assertEqual(record['leaders'], ['O'])
        no_donors = sub._score(train[:2], held, 'cpu')[1]
        self.assertFalse(no_donors['leaders'])
        self.assertEqual(no_donors['scores']['substitution'], 0.)

    def test_permutations_match_site_and_training_frequency(self):
        train = [parent(1, 'XXYZ'), parent(2, 'P', site='ZA')]
        runs = sub._permutations(train, ['X', 'Y', 'Z', 'P'])
        self.assertTrue(all(p[0] == 0 and p[3] == 3 and sorted(p) == list(range(4)) for p in runs))
        self.assertIn([0, 2, 1, 3], runs.tolist())

    def test_fixed_panel_and_reserved_split_guard(self):
        data = {'linear-a': self.train+self.held}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [sub.run('P93', data, arm, 'cpu', root) for arm in ('selected-17', 'full')]
            self.assertEqual(len({r['eval_sha256'] for arm in rows for r in arm}), 1)
            self.assertTrue(all(r['n'] == 1 for arm in rows for r in arm))
            audit = json.loads((root/'p93.json').read_text())
            self.assertEqual(len(audit['candidates']), 1)
            self.held[0]['split'] = 'test'
            with self.assertRaises(ValueError):
                sub.run('P93', data, 'full', 'cpu', root)
