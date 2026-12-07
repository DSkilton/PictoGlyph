import hashlib
import tempfile
import unittest
from pathlib import Path
from pictoglyphml.datasets.acquisition.download_additional_sources import dataverse_files, load_catalogue, safe_name, verify_checksum


class AdditionalSourcesTests(unittest.TestCase):
    def test_catalogue(self):
        entries = load_catalogue()
        self.assertEqual(entries['fabricius-workbench']['method'], 'github')
        self.assertEqual(entries['old-babylonian-signs']['files'][1]['name'], 'sign_map.csv')
        self.assertEqual(entries['hust-obc']['method'], 'manual')

    def test_unsafe_names(self):
        for name in ['../x', 'a/b', 'a\\b', 'C:x', '..', '']:
            with self.assertRaises(ValueError):
                safe_name(name)

    def test_checksum(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'asset'
            path.write_bytes(b'example')
            verify_checksum(path, 'SHA-256', hashlib.sha256(b'example').hexdigest())
            with self.assertRaises(ValueError):
                verify_checksum(path, 'MD5', '0' * 32)

    def test_dataverse_public_only(self):
        data = dict(id=42, filename='Dataset.zip', checksum=dict(type='MD5', value='0' * 32))
        files = dataverse_files(dict(files=[dict(restricted=False, dataFile=data), dict(restricted=True, dataFile=data)]))
        self.assertEqual(len(files), 1)
        self.assertEqual(files[0]['name'], '42-Dataset.zip')
        with self.assertRaises(ValueError):
            dataverse_files(dict(files=[dict(restricted=True, dataFile=data)]))


if __name__ == '__main__':
    unittest.main()
