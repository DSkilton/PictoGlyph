import json
import tempfile
import unittest
from pathlib import Path

from pictoglyphml.experiments.pg_pattern_research import context


def parent(number, signs, site='HT', split='train'):
    meta = dict(site=site, object='tablet', period=None, hand=None)
    return dict(group=f'linear-a:{site} {number}', split=split, ordered=True, meta=meta,
                sequences=[signs], tokens=signs)


def annotated(row, words):
    items = [dict(kind='syllable', series='AB', number=int(token[2:]), word=word)
             for token, word in zip(row['tokens'], words, strict=True)]
    return [dict(attestations=items)]


class ContextTests(unittest.TestCase):
    def setUp(self):
        self.first = parent(1, ['AB1', 'AB2'])
        self.second = parent(2, ['AB1', 'AB3'], 'ZA')
        self.train = [self.first, self.second]
        self.query = parent(3, ['AB1', 'AB2'], split='validation')

    def test_roles_zero_index_unknown_and_gaps(self):
        row = parent(4, ['AB1', 'AB2', 'AB3', 'AB1', 'AB2'])
        row['sequences'] = [row['tokens'][:3], row['tokens'][3:]]
        docs = annotated(row, [0, 0, 0, 1, None])
        docs[0]['attestations'].insert(3, dict(kind='blank', word=None))
        windows = list(context._windows([row], {row['group']: docs}))
        self.assertEqual([w['role'] for w in windows], ['within_longer_word', 'whole_word', 'within_longer_word', 'unknown'])
        row['sequences'] = [row['tokens']]
        with self.assertRaises(ValueError):
            list(context._windows([row], {row['group']: docs}))

    def test_editorial_relabelling_cannot_change_matched_predictions(self):
        docs = {self.first['group']: annotated(self.first, [0, 0]), self.second['group']: annotated(self.second, [0, 1])}
        with tempfile.TemporaryDirectory() as temp:
            predictions = []
            for labels in ([0, 1], [0, 0]):
                docs[self.query['group']] = annotated(self.query, labels)
                scores = context._roles(self.train, [self.query], {('AB1', 'AB2')}, docs, Path(temp), 'cpu')
                self.assertEqual(len({r['eval_sha256'] for r in scores}), 1)
                audit = json.loads((Path(temp)/'p92.json').read_text())
                self.assertEqual(audit['controls'][0]['matched'], ['AB1', 'AB3'])
                predictions.append(audit['cases'][0]['predictions'])
            self.assertEqual(*predictions)
            self.assertGreater(predictions[0]['matched_motif'], predictions[0]['matched_control'])

    def test_unknown_hand_and_administrative_boundaries(self):
        docs = {self.first['group']: [{'scribe': 'HT Scribe 1'}, {'scribe': 'HT Scribe 2'}],
                self.second['group']: [{'scribe': 'ZA Scribe 4'}]}
        rows = list(context._metadata(self.train, docs))
        self.assertIsNone(rows[0]['meta']['hand'])
        self.assertEqual(rows[1]['meta']['hand'], 'ZA Scribe 4')
        self.assertNotIn('scribe', self.first['meta'])
        self.assertTrue(context._transfer(rows, [self.query], 'hand', 'cpu')[-1])

    def test_held_successor_cannot_vote_and_unknowns_stay(self):
        changed = parent(3, ['AB1', 'AB100'], split='validation')
        predict = lambda q: context._predict(self.train, [q], {('AB1',)}, context.FIELDS, 'cpu', draws=3)
        keys, scores, cases = predict(self.query)
        altered, alternative, details = predict(changed)
        self.assertEqual(keys, altered)
        self.assertEqual(cases[0]['top'], details[0]['top'])
        self.assertEqual(cases[0]['donors'], details[0]['donors'])
        self.assertEqual(scores['combined'], scores['without_hand'])
        self.assertGreater(scores['combined'][0], scores['text'][0])
        self.assertLess(alternative['combined'][0], scores['combined'][0])
        self.query['meta'] = {}
        _, missing, _ = predict(self.query)
        for method, values in missing.items():
            if method == 'inventory':
                continue
            self.assertAlmostEqual(values[0], missing['text'][0])

    def test_inactive_positions_keep_the_same_panel(self):
        args = self.train, [self.query]
        keys, scores, _ = context._predict(*args, set(), context.FIELDS, 'cpu')
        other, _, _ = context._predict(*args, {('AB1',)}, context.FIELDS, 'cpu')
        self.assertEqual(keys, other)
        self.assertEqual(scores['combined'], scores['inventory'])

    def test_whole_parent_shuffle_respects_length_bands(self):
        rows = self.train + [parent(4, ['AB2']*8)]
        order = context._shuffles(rows, 12)
        self.assertEqual(order[0].tolist(), [0, 1, 2])
        self.assertTrue(all(sorted(s) == [0, 1, 2] and s[-1] == 2 for s in order))
        self.assertIn([1, 0, 2], order.tolist())
