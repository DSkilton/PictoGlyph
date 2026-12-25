import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np

from pictoglyphml.experiments.pg_integrated_research import semantics as s


class SemanticsTests(unittest.TestCase):
    def test_annotated_roles_only_and_translation_filters(self):
        node = ET.fromstring('<ab><name>Α</name><persName><name><w>Ὄμηρος</w></name></persName>'
                             '<supplied><num>Α</num></supplied><num cert="low">Β</num><num>Γ</num>'
                             '<roleName>ἄρ<gap/>χων</roleName><placeName>Ρώμη</placeName></ab>')
        self.assertEqual(list(s._roles(node)), [('ομηροσ', 'personal_name'), ('γ', 'number'), ('ρωμη', 'place')])
        translation = ET.fromstring('<div><p>Lucius [son] lived for 30 years.</p><p><note>Editorial</note></p></div>')
        self.assertEqual(s._words(translation), 'lived years')

    def test_translation_ties_and_candidate_deduplication(self):
        scores = np.array([[0., 0., 0.], [1., 2., 1.]])
        np.testing.assert_allclose(s._reciprocal(scores, [2, 0]), [(1. + .5 + 1/3)/3, (.5 + 1/3)/2])
        train = [('a', 'a', 'αα', 'son'), ('b', 'b', 'ββ', 'city')]
        val = [('c', 'c', 'γγ', 'grave'), ('d', 'd', 'δδ', 'tomb'), ('e', 'e', 'εε', 'grave')]
        result = s._translation_task({'en': train}, {'en': val}, 17)
        self.assertEqual(result['languages']['en']['candidates'], 2)
        self.assertEqual(result['n'], 3)
        self.assertEqual(result['value'], .75)

    def test_opaque_ids_use_training_alphabet_and_hidden_targets_only_score(self):
        fit, queries = s._opaque(['αβα'], ['βαθ'], 17)
        self.assertEqual(queries[0], fit[0][1:] + '?')
        train = [('a', 'a', 'αα', 'son'), ('b', 'b', 'ββ', 'city')]
        val = [('c', 'c', 'ααα', 'son'), ('d', 'd', 'βββ', 'city')]
        self.assertEqual(s._blind_task(train, val, 17)['value'], 1.)
        swapped = [('c', 'c', 'ααα', 'city'), ('d', 'd', 'βββ', 'son')]
        self.assertEqual(s._blind_task(train, swapped, 17)['value'], 0.)
        self.assertEqual(s._blind_task(train, swapped, 17)['length_auc'], .5)
        self.assertEqual(s._blind_task([], val, 17)['status'], 'BLOCKED_DATA')

    def test_reading_aligned_editions_and_preserving_query_ids(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'sample.zip'
            names = [f'is/ISic{i}.xml' for i in range(6)]
            rows = []
            with ZipFile(path, 'w') as archive:
                for i, name in enumerate(names):
                    text, target = ('<num>α</num> δδ', 'son') if i % 2 else ('<roleName>χε</roleName>', 'city')
                    archive.writestr(name, f'<TEI><div type="edition" subtype="primary" xml:lang="grc">{text}</div>'
                                           f'<div type="translation" xml:lang="en"><p>Sample {target}</p></div></TEI>')
                    rows.append(dict(group=str(i), ids=[Path(name).stem], split='train' if i < 4 else 'validation'))
            with patch.object(s.isicily, '_verified', return_value=names):
                small, full = [s.run(rows[:k], rows[4:], 17, path) for k in [2, 4]]
            for key in ('P15', 'P16', 'P17'):
                self.assertEqual(small[key]['validation_keys_sha256'], full[key]['validation_keys_sha256'])
                self.assertEqual(small[key]['validation_groups'], 2)
                self.assertEqual(full[key]['train_groups'], 4)
                self.assertEqual(full[key]['status'], 'COMPLETE')
            self.assertNotIn('Sample', json.dumps(full))

    def test_reserved_and_repeated_identifiers_rejected(self):
        row = dict(group='a', ids=['1'], split='train')
        for other in (dict(row, split='test'), dict(row, split='validation'), dict(row, split='validation', group='b')):
            with self.assertRaises(ValueError):
                s.run([row], [other], 42, None)
