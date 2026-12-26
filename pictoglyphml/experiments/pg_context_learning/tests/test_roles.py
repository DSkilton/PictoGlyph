import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from pictoglyphml.experiments.pg_context_learning import roles
from pictoglyphml.experiments.pg_rosetta_research.corpus import Corpus


def training():
    texts = {lang: {i: (0, 1, 2) for i in range(6)} for lang in 'DG'}
    forms = {'D': {0: 'abc', 1: 'def', 2: 'ghi'}, 'G': {0: 'αβ', 1: 'δζ', 2: 'ηθ'}}
    gold = {(x, y, i): {0: {0}, 1: {1}, 2: {2}} for x, y in ('DG', 'GD') for i in range(6)}
    return Corpus(texts, gold, forms, {})


def probe():
    return roles.sources.Clause('k', 'private', ('abc', 'def', 'zzz'), {'kom': ('δζ', 'αβ', 'ωω')}, {})


def anchors():
    return [dict(id='k', d_index='0', g_offset='1', category='title', label='hidden'),
            dict(id='k', d_index='2', g_offset='2', category='name', label='hidden')]


def snapshot(path):
    names = [f'edition/{i}.xml' for i in range(6)]
    with ZipFile(path, 'w') as z:
        for name in names:
            z.writestr(name, '<TEI><div type="edition" subtype="primary" xml:lang="grc">'
                             '<persName><name>Ὄμηρος</name></persName> <roleName>ἄρχων</roleName>'
                             '<name>β</name> <num cert="low">δ</num> <supplied><placeName>Ρώμη</placeName></supplied>'
                             '</div><div type="translation" xml:lang="en"><p>Secret.</p></div></TEI>')
    groups = [dict(group=i, ids=[str(i)], split='train' if i < 4 else 'validation') for i in range(6)]
    return names, groups[:4], groups[4:]


class RoleTests(unittest.TestCase):
    def test_guard_shared_reserved_and_malformed(self):
        row = dict(group='a', ids=['a'], split='train')
        for other in (dict(row, split='test'), dict(row, split='validation', ids=['b']),
                      dict(row, split='validation', group='b')):
            with self.assertRaises(ValueError):
                roles._editorial([row], [other], None)
        for spec in (anchors() * 2, [dict(anchors()[0], g_offset='8')], [dict(anchors()[0], d_index='-1')]):
            with self.assertRaises(ValueError):
                roles._probes([probe()], spec, 'DG')
        with self.assertRaises(ValueError):
            roles._probes([probe(), probe()], anchors(), 'DG')

    def test_supervision_uses_only_training_sections(self):
        data = training()
        gold = dict(data.gold)
        gold['D', 'G', 0] = {1: {0, 2}}
        gold['D', 'G', 1] = {1: {100}}
        self.assertEqual(roles._links(replace(data, gold=gold), 'DG', [0]), [('def', 'αβ'), ('def', 'ηθ')])
        with self.assertRaises(ValueError):
            roles._links(replace(data, gold=gold), 'DG', [1])
        results, detail = roles._words(replace(data, gold={}), [probe()], anchors(), 'DG', 'full', 'cpu')
        self.assertFalse(detail)
        self.assertEqual(results[0]['status'], 'BLOCKED_DATA')

    def test_ties_masked_candidates_and_abstention(self):
        scores = np.array([1., 4., 1., 1., 1.])
        mask = np.array([True, False, True, True, True])
        self.assertEqual(roles._credit(scores, mask, 2), ([0, 2, 3, 4], .25, .75))
        self.assertEqual(roles._credit(scores, mask, 1), ([0, 2, 3, 4], 0., 0.))
        self.assertEqual(roles._credit(scores, ~np.ones_like(mask), 0), ([], 0., 0.))
        with self.assertRaises(ValueError):
            roles._credit(scores * np.nan, mask, 0)

    def test_changing_answers_and_topics_cannot_change_rankings(self):
        original = anchors()
        changed = [dict(original[0], label='changed', category='changed', g_offset='0'), original[1]]
        rows = []
        for ref in (original, changed):
            _, result = roles._words(training(), [replace(probe(), topic=ref[0]['label'])], ref, 'DG', 'full', 'cpu')
            rows.append([r['predictions'] for r in result])
            neural = [r for r in result if r['method'] == 'subword']
            self.assertEqual(neural[0]['predictions'], [(1, 'αβ')])
            self.assertTrue(neural[1]['abstain'])
            self.assertEqual(neural[1]['top3'], 0)
        self.assertEqual(rows[0], rows[1])

    def test_selected_and_full_are_paired_without_label_imputation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / 'test.zip'
            names, train, val = snapshot(archive)
            comparisons = []
            with patch.object(roles.isicily, '_verified', return_value=names), \
                    patch.object(roles.sources, 'read_table', return_value=anchors()):
                for arm, size in [('selected-17', 1), ('full', 4)]:
                    out = root / arm
                    out.mkdir()
                    stats = roles.run(training(), [probe()], train[:size], val, arm, 'cpu', out, archive)
                    json.dumps(stats, allow_nan=False)
                    blocked = [r['dataset'] for r in stats if r.get('status') == 'BLOCKED_DATA']
                    self.assertEqual(set(blocked), {'sicily-greek-object', 'sicily-greek-action'})
                    details = (out / 'role-predictions.jsonl').read_text(encoding='utf-8')
                    self.assertNotIn('Secret', details)
                    self.assertEqual({json.loads(s)['label'] for s in details.splitlines()}, {'personal_name', 'role'})
                    words = (out / 'word-probes.jsonl').read_text(encoding='utf-8')
                    self.assertEqual({json.loads(s)['direction'] for s in words.splitlines()}, {'GD', 'DG'})
                    coverage = json.loads((out / 'word-support.json').read_text(encoding='utf-8'))
                    split = coverage['DG']['query_seen_exact']['subword']
                    self.assertEqual([split['seen']['n'], split['unseen']['n']], [1, 1])
                    self.assertEqual(split['unseen']['abstentions'], 1)
                    support = json.loads((out / 'role-support.json').read_text(encoding='utf-8'))
                    self.assertEqual(support['by_exact_training_span']['subword']['seen']['n'], 4)
                    comparisons.append([(r['dataset'], r['method'], r['metric'], r['eval_sha256'], r['n']) for r in stats])
            self.assertEqual(*comparisons)


if __name__ == '__main__':
    unittest.main()
