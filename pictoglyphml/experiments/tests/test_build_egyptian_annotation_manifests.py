import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from pictoglyphml.experiments.build_egyptian_annotation_manifests import meh_rows, mummy_rows, build


class AnnotationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.meh = self.root / 'scripts/egyptian-meh/extracted/MEH'
        self.mummy = self.root / 'scripts/egyptian-mummy/extracted/MuMMy'
        (self.meh / 'images').mkdir(parents=True)
        Image.new('RGB', (100, 80)).save(self.meh / 'images/55.png')
        self.page = {'image_name': '55.png', 'original_width': 100, 'original_height': 80, 'lines': [{'bbox': {'x1': 0, 'y1': 0, 'x2': 100, 'y2': 80}, 'label': 'Row', 'direction': 'Left', 'hieroglyphs': [{'label': 'Hieroglyph', 'text': 'S29', 'x1': 2, 'y1': 3, 'x2': 15, 'y2': 25}]}]}
        self.write_page()
        for level in ('clauses', 'paragraphs'):
            folder = self.mummy / level
            (folder / 'images').mkdir(parents=True)
            (folder / 'labels').mkdir()
            for i, split in enumerate(('train', 'test')):
                name = f'{split}.png'
                Image.new('RGB', (10 + i, 10), (i, 1 if level == 'clauses' else 2, 0)).save(folder / 'images' / name)
                (folder / 'labels' / f'{split}_labels.json').write_text(json.dumps([{'file_name': name, 'gardiner': 'Q1-S29', 'transliteration': 'jm.j-rʾ', 'translation': 'example'}]))

    def write_page(self):
        (self.meh / 'annotations.json').write_text(json.dumps([self.page]))

    def test_valid_meh(self):
        rows = meh_rows(self.meh)
        self.assertEqual([r['level'] for r in rows], ['page', 'line', 'sign'])
        self.assertEqual(rows[2]['gardiner'], 'S29')
        self.assertTrue(all(r['status'] == 'SOURCE_PROVIDED_UNVERIFIED' for r in rows))

    def test_dimension_mismatch_inherited(self):
        self.page['original_height'] = 81
        self.write_page()
        self.assertTrue(all(r['status'] == 'REVIEW_REQUIRED' for r in meh_rows(self.meh)))

    def test_out_of_bounds(self):
        self.page['lines'][0]['hieroglyphs'][0]['y2'] = 81
        self.write_page()
        self.assertEqual(meh_rows(self.meh)[2]['error'], 'OUT_OF_BOUNDS')

    def test_duplicate_page(self):
        (self.meh / 'annotations.json').write_text(json.dumps([self.page, self.page]))
        self.assertTrue(all(r['status'] == 'REVIEW_REQUIRED' for r in meh_rows(self.meh)))

    def test_mummy_split_and_duplicate(self):
        rows = mummy_rows(self.mummy)
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(r['status'] == 'SOURCE_PROVIDED_UNVERIFIED' for r in rows))
        self.assertTrue(all(r['transliteration'] == 'jm.j-rʾ' for r in rows))
        self.assertEqual({r['source_split'] for r in rows}, {'train', 'test'})
        folder = self.mummy / 'clauses/images'
        (folder / 'test.png').write_bytes((folder / 'train.png').read_bytes())
        self.assertEqual(sum(r['error'] == 'EXACT_IMAGE_CROSS_SPLIT' for r in mummy_rows(self.mummy)), 2)

    def test_mummy_missing_transliteration(self):
        path = self.mummy / 'clauses/labels/train_labels.json'
        records = json.loads(path.read_text())
        records[0]['transcription'] = records[0].pop('transliteration')
        path.write_text(json.dumps(records))
        row = next(r for r in mummy_rows(self.mummy) if r['level'] == 'clauses' and r['source_split'] == 'train')
        self.assertEqual(row['error'], 'MISSING_SEQUENCE_FIELD')
        self.assertEqual(row['transliteration'], '')
        self.assertEqual(json.loads(row['raw_annotation'])['transcription'], 'jm.j-rʾ')

    def test_mummy_duplicate_key_retained(self):
        path = self.mummy / 'clauses/labels/train_labels.json'
        records = json.loads(path.read_text())
        path.write_text(json.dumps(records + records))
        rows = mummy_rows(self.mummy)
        self.assertEqual(len(rows), 5)
        self.assertEqual(sum(r['error'] == 'DUPLICATE_SEQUENCE_KEY' for r in rows), 2)

    def test_build_and_no_overwrite(self):
        output = self.root / 'manifests/run'
        summary = build(self.root, output)
        self.assertEqual(summary['meh']['level_counts']['sign'], 1)
        self.assertTrue((output / 'mummy_manifest.csv').is_file())
        with self.assertRaises(FileExistsError):
            build(self.root, output)


if __name__ == '__main__':
    unittest.main()
