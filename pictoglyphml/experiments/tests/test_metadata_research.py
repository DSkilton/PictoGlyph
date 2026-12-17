import tempfile
import unittest
from pathlib import Path

import torch
from pictoglyphml.experiments.metadata_research.records import ImageReference, Metadata, ObservationInput, validate_release
from pictoglyphml.experiments.metadata_research.tokenizers import METHODS, MetadataTokenizer
from pictoglyphml.models.metadata import MetadataEncoder, ContextFusion
from pictoglyphml.experiments.metadata_research.compare import compare


def record(i, material, partition='train', group=None):
    return ObservationInput(str(i), (ImageReference(f'{i}.png', f'{i:064x}'),), Metadata(material=material, region='Thebes', period='New Kingdom', date_start=-1500, reviewed_description='inscribed surface with weathered edges'), group or str(i), partition, True, 'S34')


class Tests(unittest.TestCase):
    def setUp(self):
        self.rows = [record(1, 'stone'), record(2, 'papyrus'), record(3, 'UNSEENMATERIAL', 'validation')]

    def test_roundtrip_record(self):
        self.assertEqual(ObservationInput.from_json(self.rows[0].to_json()), self.rows[0])

    def test_leakage(self):
        with self.assertRaises(ValueError):
            validate_release([self.rows[0], record(4, 'stone', 'test', '1')])

    def test_all_tokenizers_and_fusion(self):
        with tempfile.TemporaryDirectory() as d:
            for method in METHODS:
                with self.subTest(method=method):
                    tok = MetadataTokenizer(method, 128, 32, include_description=True).fit(self.rows)
                    self.assertNotIn('UNSEENMATERIAL', tok.state['categories']['material'])
                    self.assertNotIn('S34', tok.state['vocabulary'])
                    enc = tok.encode(self.rows[-1].metadata)
                    if method in ('categorical', 'hybrid'):
                        self.assertEqual(enc['categories'][0], 1)
                    path = Path(d)/f'{method}.json'
                    tok.save(path)
                    self.assertEqual(MetadataTokenizer.load(path).encode(self.rows[-1].metadata), enc)
                    model = MetadataEncoder(tok.category_sizes, tok.text_vocab_size)
                    result = model(*[torch.tensor([enc[k]]) for k in ('categories','tokens','mask','dates','date_present')])
                    fused = ContextFusion()(torch.randn(1, 128), result)
                    self.assertEqual(tuple(fused.shape), (1, 128))
                    self.assertTrue(torch.isfinite(fused).all())
                    fused.sum().backward()

    def test_comparison(self):
        with tempfile.TemporaryDirectory() as d:
            report = compare(self.rows, Path(d)/"comparison", 128, 32, True)
            self.assertEqual(set(report), set(METHODS))
            self.assertEqual(report["categorical"]["unknown_nonmissing_category_fraction"], 1/3)
            self.assertEqual(report["hybrid"]["validation_records"], 1)

    def test_missing_distinct_from_unknown(self):
        tok = MetadataTokenizer('categorical').fit(self.rows)
        self.assertEqual(tok.encode(Metadata())['categories'][0], 0)
        self.assertEqual(tok.encode(Metadata(material='new'))['categories'][0], 1)
        self.assertEqual(tok.encode(Metadata(date_start=0))['date_present'][0], 1)

if __name__ == '__main__':
    unittest.main()
