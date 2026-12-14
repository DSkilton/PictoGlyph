import csv
import json
import tempfile
import unittest
from pathlib import Path
from PIL import Image
from pictoglyphml.training.label_review import MAPPING, codepoints, digest, run


class LabelReviewTests(unittest.TestCase):
    def test_mapping(self):
        self.assertEqual(len(MAPPING), 46)
        self.assertEqual(len(set(MAPPING.values())), 46)
        self.assertEqual(codepoints(MAPPING['devanagari-uci:character_34_chhya']), 'U+0915 U+094D U+0937')
        self.assertEqual(MAPPING['devanagari-uci:digit_0'], '०')

    def test_review_and_changed_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            release = root / 'draft'
            release.mkdir()
            image = release / 'sample.png'
            Image.new('L', (32, 32)).save(image)
            sha = digest(image)
            manifest = release / 'candidate-release.csv'
            labels = release / 'label-review.csv'
            with manifest.open('w', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(['label', 'partition', 'source_partition', 'training_approved', 'sha256', 'image_path'])
                for label in MAPPING:
                    writer.writerow([label, 'train', 'train', 'false', sha, image.name])
            with labels.open('w', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(['source_label', 'canonical_identity', 'train', 'validation', 'test', 'review_status', 'evidence'])
                for label in MAPPING:
                    writer.writerow([label, '', 1, 0, 0, 'PENDING', ''])
            (release / 'summary.json').write_text(json.dumps({'status': 'RELEASE_DRAFT_REVIEW_REQUIRED', 'training_approved': False, 'manifest_sha256': digest(manifest), 'label_review_sha256': digest(labels)}))
            out = root / 'review'
            run(release, out)
            with (out / 'label-candidates.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 46)
            self.assertTrue(all(not r['canonical_identity'] and r['review_status'] == 'PENDING' for r in rows))
            self.assertEqual((out / 'label-review.html').read_text().count('data:image/png;base64,'), 46)
            manifest.write_text('changed')
            with self.assertRaises(ValueError):
                run(release, root / 'review2')


if __name__ == '__main__':
    unittest.main()
