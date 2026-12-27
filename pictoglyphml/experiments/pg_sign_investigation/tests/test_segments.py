import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np

from pictoglyphml.experiments.pg_sign_investigation import blind, segments


def row(key, side, *runs):
    return dict(group=key, split=side, ordered=True, sequences=[list(s) for s in runs], tokens=[s for seq in runs for s in seq])


def greek(xml):
    return list(blind._streams('object', 'edition', blind._greek(ET.fromstring('<ab>' + xml + '</ab>'))))


class SegmentTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.stage = Path(temp.name)
        self.train = [row('a', 'train', 'ABCD', 'ABCD', 'ZZZZ'), row('b', 'train', 'ABCD', 'ABCDA')]
        self.val = [row('x', 'validation', 'ABCD', 'Q'), row('y', 'validation', 'A', 'B', 'C', 'D')]

    def test_object_recurrence_breaks_and_union_of_overlapping_hits(self):
        rows = segments.p61('sample', self.train, self.val, 'cpu', self.stage)
        audit = json.loads((self.stage / 'sample-segments.json').read_text())
        candidates = {''.join(c['signs']): c for c in audit['candidates']}
        self.assertNotIn('ZZ', candidates)
        self.assertNotIn('DA', candidates)
        self.assertEqual(candidates['ABCD']['validation_groups'], 1)
        self.assertEqual(candidates['ABCD']['occurrences'], 4)
        self.assertEqual(candidates['ABCD']['validation_example'], ['x', 0, 0])
        self.assertEqual([audit['by_group'][g]['covered']['consensus'] for g in ['x', 'y']], [4, 0])
        score = next(r for r in rows if r['method'] == 'consensus' and r['metric'] == 'equal_group_coverage')
        self.assertEqual(score['value'], .4)
        self.assertEqual(len(audit['shuffled_draws']), 19)
        paired = audit['paired_equal_group_coverage']['shuffled']
        self.assertEqual((paired['resamples'], paired['parents']), (999, 2))
        self.assertAlmostEqual(paired['gain'], .4 - audit['scores']['shuffled']['equal_group_coverage'])
        self.assertEqual(rows, segments.p61('sample', self.train, self.val, 'cpu', self.stage))

    def test_training_support_ignores_validation_and_keeps_whole_sign_ids(self):
        def recode(rows):
            return [row(r['group'], r['split'], *[['opaque-' + x for x in s] for s in r['sequences']]) for r in rows]
        original = segments.p61('a', self.train, self.val, 'cpu', self.stage)
        recoded = segments.p61('b', recode(self.train), recode(self.val), 'cpu', self.stage)
        self.assertEqual([r['value'] for r in original], [r['value'] for r in recoded])
        segments.p61('c', self.train, [row('k', 'validation', 'ZZZZ')], 'cpu', self.stage)
        def selected(prefix):
            audit = json.loads((self.stage / f'{prefix}-segments.json').read_text())
            return [(x['signs'], x['scores'], x['ranks']) for x in audit['candidates']]
        self.assertEqual(selected('a'), selected('c'))

    def test_strict_development_partitions_and_empty_evidence(self):
        for change in (dict(split='test'), dict(group='b'), dict(ordered=False), dict(tokens=['a'])):
            with self.assertRaises(ValueError):
                segments.p61('x', self.train, [dict(self.val[0], **change)], 'cpu', self.stage)
        rows = segments.p61('x', self.train[:1], self.val, 'cpu', self.stage)
        self.assertTrue(rows and all(r['status'] == 'BLOCKED_DATA' for r in rows))
        self.assertTrue(all(r['value'] is None for r in blind._run('coptic', [], [], 0, 'cpu', self.stage)))

    def test_training_never_sees_boundaries_or_categories(self):
        a = greek('<w>ἀβ</w><w>εδ</w><num>α</num>')
        b = greek('<w>α</w><w>βεδ</w><placeName>α</placeName>')
        self.assertNotEqual(a[0].gaps, b[0].gaps)
        self.assertNotEqual(a[0].roles, b[0].roles)
        self.assertEqual(blind._encode(a), blind._encode(b))
        self.assertEqual(blind._run('sicily-greek', a, b, 1, 'cpu', self.stage),
                         blind._run('sicily-greek', b, b, 1, 'cpu', self.stage))
        for stop in ('<lb/>', '<gap/>', '<unclear>χ</unclear>', '<w cert="low">χ</w>', '<supplied>χ</supplied>', '.'):
            runs = greek('<w>αβ</w>' + stop + '<w>γδ</w>')
            self.assertEqual([r.signs for r in runs], [('α', 'β'), ('γ', 'δ')])
            self.assertFalse(any(label for r in runs for _, label in r.gaps))

    def test_no_fabricated_links_across_unknown_words_and_punctuation(self):
        for fn, text in [(blind._linear, 'ka-ro ki-ja  [ko]  ku-ma'), (blind._coptic, 'ⲁⲃ ⲉⲇ . ⲕⲟ')]:
            first, second = blind._streams('g', 's', fn(text))
            self.assertEqual(first.gaps, ((1, False), (2, True), (3, False)))
            self.assertEqual(second.gaps, ((1, False),))
        self.assertEqual(blind._reference('linear-b', 'ka'), blind._reference('linear-b', 'ma'))
        self.assertIsNone(blind._reference('linear-b', 'ra3'))
        loss, _ = blind._fit(np.array([0, 1, 0, 1]), np.array([0, 0, 1, 1]), 'cpu')
        self.assertEqual(loss[1, 0], 0)
        self.assertLess(loss[0, 1], 0)

    def test_raw_document_must_match_pinned_rows(self):
        path = self.stage / 'damos.json'
        path.write_text(json.dumps(dict(documents=[dict(trismegistos=7, content='ka-ro [gap] ki-ja\nka-ro ka-ma')])))
        group = row('linear-b:7', 'train', ['ka', 'ro'], ['ki', 'ja'], ['ka', 'ro'], ['ka', 'ma'])
        with patch.object(blind.sources, 'cached', return_value=path):
            runs = blind._documents(self.stage, 'linear-b', [group])[group['group']]
            self.assertEqual([len(s.signs) for s in runs], [2, 2, 4])
            with self.assertRaises(ValueError):
                blind._documents(self.stage, 'linear-b', [dict(group, tokens=['ka'])])

    def test_unseen_cases_keep_their_denominator(self):
        train = greek('<w>αβ</w><w>αβ</w>')
        val = greek('<w>εδ</w><w>εδ</w>')
        rows = blind._run('sicily-greek', train, val, 1, 'cpu', self.stage)
        boundary = next(r for r in rows if r['method'] == 'context' and r['metric'] == 'boundary_auc')
        self.assertEqual((boundary['n'], boundary['value']), (3, .5))
        audit = json.loads((self.stage / 'sicily-greek-blind.json').read_text())
        self.assertEqual(audit['boundaries']['unseen'], 3)

    def test_paired_arms_ignore_translation_and_filter_within_object_pairs(self):
        names = [f'edit/{i}.xml' for i in range(10)]
        path = self.stage / 'sample.zip'
        records = []
        with ZipFile(path, 'w') as archive:
            for i, name in enumerate(names):
                archive.writestr(name, '<TEI><div type="edition" subtype="primary" xml:lang="grc"><ab>'
                                       '<w>ἀβ</w><w>εδ</w><num>α</num><persName><name>Β</name></persName></ab></div>'
                                       '<div type="translation" xml:lang="en">Hidden translation</div></TEI>')
                records.append(dict(row(str(i), 'train' if i < 8 else 'validation', 'αβεδβ'), language='grc', ids=[str(i)]))
        with patch.object(blind.isicily, '_verified', return_value=names):
            data = {'snapshot': path, 'sicily-greek': records}
            results = [blind.p66(data, arm, 'cpu', self.stage) for arm in ('selected-17', 'full')]
            self.assertEqual(*[[(r['dataset'], r['metric'], r['n'], r['eval_sha256']) for r in rows] for rows in results])
            self.assertEqual({r['n'] for r in results[0] if r['dataset'].endswith('roles')}, {4})
            self.assertTrue(all(0 <= r['value'] <= 1 for rows in results for r in rows))
            self.assertNotIn('Hidden translation', (self.stage / 'sicily-greek-blind.json').read_text())
            records[0]['ids'] = records[-1]['ids']
            with self.assertRaises(ValueError):
                blind.p66(data, 'selected-17', 'cpu', self.stage)
