import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from pictoglyphml.datasets.visual_overlap import digest, distances, run


class VisualOverlapTests(unittest.TestCase):
    def test_hamming(self):
        self.assertEqual(distances(np.array([0, 1, 3, 255], dtype=np.uint64), 0).tolist(), [0, 1, 2, 8])

    def test_decoded_duplicate_and_test_not_read(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'images'; root.mkdir()
            image = Image.new('RGB', (32, 32), 'black'); image.putpixel((10, 10), (255, 255, 255))
            image.save(root / 'a.png', compress_level=0); image.save(root / 'b.png', compress_level=9)
            self.assertNotEqual(digest(root/'a.png'), digest(root/'b.png'))
            rows = []
            for i, (name, part) in enumerate([('a.png','train'),('b.png','validation'),('missing.png','test')]):
                sha = digest(root/name) if part != 'test' else 'a'*64
                rows.append(dict(id=str(i), sha256=sha, partition=part, group=str(i), image_path=name,label='x',training_approved='true'))
            manifest = Path(temp)/'manifest.csv'
            with manifest.open('w',newline='') as f:
                writer = csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
            result = run(manifest,root,digest(manifest),Path(temp)/'result')
            self.assertEqual(result['exact_pixel_pairs'],1)
            self.assertEqual(result['validation_near_hash_candidates'],1)
            self.assertEqual(result['test_images_read'],0)


if __name__ == '__main__':
    unittest.main()
