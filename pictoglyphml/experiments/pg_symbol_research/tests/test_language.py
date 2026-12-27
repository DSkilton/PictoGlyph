import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np

from pictoglyphml.experiments.pg_symbol_research import language as lab


def examples(text, words=True):
    return list(lab._examples(ET.fromstring('<ab>' + text + '</ab>'), words))


def fixture(i):
    return dict(ids=[str(i)], group=str(i), split='train' if i < 8 else 'validation',
                language='grc', tokens=['α', 'β'])


class LanguageTests(unittest.TestCase):
    def test_hidden_boundaries_and_endings(self):
        a = examples('<w>ἀβ</w> <w>γδ</w>')
        b = examples('<w>α</w><w>βγδ</w>')
        self.assertEqual([r[:-1] for r in a], [r[:-1] for r in b])
        self.assertEqual([r[-1] for r in a], ['inside', 'break', 'inside'])
        self.assertNotEqual(a, b)
        a = examples('<w>ὁ</w><w>δῆμος</w><w>δε</w>')
        b = examples('<w>ὁ</w><w>δήμου</w><w>δε</w>')
        self.assertEqual(a[0], ('endings', 'ο', 'δημ', 'δε', 'οσ'))
        self.assertEqual(a[0][:-1], b[0][:-1])

    def test_breaks_and_low_certainty_never_vote(self):
        for interrupted in ('<gap/>', '<lb/>', '<supplied>α</supplied>', '<w cert="low">ν</w>',
                            '<w>α<unclear>β</unclear></w>', '<choice><reg>α</reg></choice>', 'α'):
            self.assertFalse(examples('<w>αβ</w>' + interrupted + '<w>δε</w>'))
        cases = examples('α<gap/>β<persName><name>Ἰώ</name></persName>δ<lb/>ε<placeName cert="low">η</placeName>', False)
        self.assertEqual(cases, [('categories', 'β', 'ιω', 'δ', 'personal_name')])

    def test_split_and_identity_guards_before_io(self):
        for bad in (dict(split='test'), dict(group='0'), dict(ids=['0']), dict(language='lat')):
            rows = [fixture(i) for i in range(10)]
            rows[-1].update(bad)
            with self.assertRaises(ValueError):
                lab.p48(dict(snapshot=None, **{'sicily-greek': rows}), 'selected-17', 'cpu', None)

    def test_hidden_form_and_answer_do_not_change_context(self):
        train = [dict(form='α', left='α', right='β', label='place'), dict(form='β', left='γ', right='β', label='role')]
        def context(form, label):
            row = dict(train[0], form=form, label=label)
            return lab._features(train, [row], 'context')
        a, b = context('αρ', 'role'), context('γδδδδ', 'place')
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)
        self.assertFalse(lab._features(train, [dict(left='', right='')], 'context')[1].any())

    def test_ties_missing_categories_and_context(self):
        item = dict(group='a', left='β', form='ζ', right='γ', label='place')
        train = [item, dict(item, label='role')]
        held = [item, dict(item, label='other'), dict(item, group='b', right='', left='')]
        with TemporaryDirectory() as dest, patch.object(lab.roles, '_classify', return_value=np.zeros((3, 2))):
            result = lab._score('categories', train, held, 'cpu', Path(dest))
        reduced = next(r for r in result if r['method'] == 'context' and r.get('omitted_group'))
        self.assertEqual((reduced['omitted_group'], reduced['n'], reduced['value']), ('a', 1, 0.))
        scores = {r['metric']: r for r in result if r['method'] == 'context' and not r.get('omitted_group')}
        self.assertEqual(scores['top1']['abstentions'], 1)
        self.assertEqual(scores['top1']['value'], 0.5 / 3)
        self.assertEqual(scores['balanced_accuracy']['value'], .125)
        self.assertTrue(all(r['status'] == 'BLOCKED_DATA' for r in lab._score('categories', train[:1], held, 'cpu', None)))

    def test_paired_arms_and_predictions(self):
        with TemporaryDirectory() as dest:
            base = Path(dest)
            names = [f'ed/{k}.xml' for k in range(10)]
            path = base / 'test.zip'
            with ZipFile(path, 'w') as z:
                for key in names:
                    z.writestr(key, '<TEI><div type="edition" subtype="primary" xml:lang="grc"><ab>'
                                    '<w>ἐν</w> <w>δῆμον</w> <w>λόγου</w>'
                                    '<num>α</num> <roleName>ἀρχων</roleName></ab></div>'
                                    '<div type="translation" xml:lang="en">Hidden English</div></TEI>')
            data = {'snapshot': path, 'sicily-greek': [fixture(i) for i in range(10)]}
            with patch.object(lab.isicily, '_verified', return_value=names):
                panels = []
                for arm in ['selected-17', 'full']:
                    stage = base / arm
                    stage.mkdir()
                    rows = [r for fn in [lab.p47, lab.p48] for r in fn(data, arm, 'cpu', stage)]
                    self.assertTrue(all(r.get('status') != 'BLOCKED_DATA' for r in rows))
                    panels.append([(r['dataset'], r['metric'], r['method'], r['n'], r['eval_sha256']) for r in rows])
                    details = (stage / 'categories.jsonl').read_text()
                    self.assertNotIn('Hidden English', details)
                    self.assertEqual({json.loads(r)['label'] for r in details.splitlines()}, {'number', 'role'})
                self.assertEqual(*panels)


if __name__ == '__main__':
    unittest.main()
