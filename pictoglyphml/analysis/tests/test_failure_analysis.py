import csv
import tempfile
import unittest
from pathlib import Path

from PIL import Image
from pictoglyphml.analysis.failure_analysis import REQUIRED, analyse, grouped_rates, select_comparison


class FailureAnalysisTests(unittest.TestCase):
    def test_report_and_visuals(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'source.png'
            Image.new('RGB', (100, 100), 'white').save(source)
            original = source.read_bytes()
            base = dict.fromkeys(REQUIRED, '') | {'source_id': 'cretan', 'script': 'cretan', 'inscription_id': '1', 'source_image_path': str(source), 'source_region_index': '1', 'x': '10', 'y': '10', 'width': '20', 'height': '20', 'original_width': '100', 'original_height': '100', 'image_modality': 'PHOTOGRAPH'}
            success = base | {'crop_id': 'ok', 'status': 'CREATED'}
            outside = base | {'crop_id': 'bad', 'status': 'ERROR', 'x': '90', 'error': 'ValueError: Box extends outside source image'}
            missing = outside | {'crop_id': 'missing', 'source_image_path': str(root / 'missing.png'), 'error': 'FileNotFoundError: missing'}
            invalid = outside | {'crop_id': 'invalid', 'width': '-1', 'error': 'ValueError: Invalid coordinates'}
            manifest = root / 'manifest.csv'
            with manifest.open('w', newline='') as file:
                writer = csv.DictWriter(file, sorted(REQUIRED))
                writer.writeheader()
                writer.writerows([success, outside, missing, invalid])
            manifest_bytes = manifest.read_bytes()
            output, summary = analyse(manifest)
            self.assertEqual({'CREATED': 1, 'ERROR': 3}, summary['status_counts'])
            self.assertEqual({'OUT_OF_BOUNDS': 1, 'MISSING_FILE': 1, 'INVALID_COORDINATES': 1}, summary['error_categories'])
            self.assertEqual(2, summary['unique_failed_source_images'])
            self.assertEqual(3, len(list((output / 'annotated').glob('*.png'))))
            with Image.open(output / summary['contact_sheets'][0]) as sheet:
                self.assertEqual((1240, 1500), sheet.size)
            self.assertEqual(original, source.read_bytes())
            self.assertEqual(manifest_bytes, manifest.read_bytes())
            with self.assertRaises(FileExistsError):
                analyse(manifest, output)
            self.assertEqual('same image', select_comparison(outside, [success])[1])
            group = next(row for row in grouped_rates([success, outside]) if row['field'] == 'source')
            self.assertEqual(0.5, group['failure_rate'])

    def test_empty_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / 'empty.csv'
            manifest.write_text(','.join(sorted(REQUIRED)) + '\n')
            _, summary = analyse(manifest)
            self.assertEqual([], summary['contact_sheets'])

    def test_invalid_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / 'invalid.csv'
            manifest.write_text('wrong_column\n')
            with self.assertRaises(ValueError):
                analyse(manifest)


if __name__ == '__main__':
    unittest.main()
