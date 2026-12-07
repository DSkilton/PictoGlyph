"""Exercise acquisition checks without accessing live publisher services."""
import gzip
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from pictoglyphml.datasets.acquisition import acquire_sigla as sigla
from pictoglyphml.datasets.acquisition import acquire_research_sources as sources

LICENCE = '<footer>Dataset and drawings are available under the <a href="https://creativecommons.org/licenses/by-nc-sa/4.0/">CC BY-NC-SA <span>4.0</span></a> license.</footer>'


class Response(io.BytesIO):
    """Return a small mocked HTTP response."""
    def __init__(self, body):
        super().__init__(body)
        self.headers = {'Content-Length': str(len(body))}


class AcquisitionTests(unittest.TestCase):
    def test_sigla_licence(self):
        self.assertIsNotNone(sigla.licence_evidence(LICENCE))
        self.assertIsNone(sigla.licence_evidence(LICENCE.replace('by-nc-sa', 'by')))
        self.assertIsNone(sigla.licence_evidence('<script>' + LICENCE + '</script>'))

    def test_sigla_snapshot_and_retained_failure(self):
        def mock_download(name, directory, opener):
            (directory / name).write_text(LICENCE if name == 'about.html' else 'source data', encoding='utf-8')
            return {'file': name, 'bytes': (directory / name).stat().st_size, 'sha256': sources.file_hash(directory / name)}
        with tempfile.TemporaryDirectory() as temp, patch.object(sigla, 'download', mock_download):
            root = Path(temp)
            result = sigla.acquire(root, object())
            self.assertFalse(json.loads((result / 'manifest.json').read_text())['trainingDataApproved'])
            with patch.object(sigla, 'licence_evidence', return_value=None):
                with self.assertRaises(ValueError):
                    sigla.acquire(root, object())
            failed = list(root.glob('.incomplete-*'))[0]
            self.assertTrue((failed / 'database.js').is_file())
            self.assertFalse((failed / 'manifest.json').exists())
            self.assertTrue((failed / 'failure.json').is_file())

    def test_paths(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ['../bad', '/etc/passwd', 'a\\b', 'a/../b', 'a//b', 'C:/test']:
                with self.subTest(name=name), self.assertRaises(ValueError):
                    sources.safe_path(root, name)
            self.assertEqual(sources.safe_path(root, 'train/metadata.jsonl'), root / 'train/metadata.jsonl')

    def test_hf_plan_and_snapshot(self):
        body = b'{"image":"test.png"}\n'
        sha = hashlib.sha256(body).hexdigest()
        api = SimpleNamespace(dataset_info=lambda *a, **k: SimpleNamespace(sha='a'*40, siblings=[SimpleNamespace(rfilename='train/metadata.jsonl', size=len(body), lfs=SimpleNamespace(sha256=sha))], card_data=SimpleNamespace(license='cc-by-nc-4.0'), gated=False))
        plan = sources.plan_hf('example/data', api=api)
        self.assertEqual(plan['bytes'], len(body))
        def download(**kwargs):
            target = Path(kwargs['local_dir']) / kwargs['filename']
            self.assertEqual(kwargs['revision'], 'a'*40)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(body)
            return str(target)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'snapshot'
            result = sources.acquire_hf(plan, root, 1000, download)
            self.assertTrue(result['files'][0]['publisher_checksum_verified'])
            self.assertFalse(result['trainingDataApproved'])
            self.assertEqual(sources.acquire_hf(plan, root, 1000, download), result)
            (root / 'train/metadata.jsonl').write_bytes(b'X' * len(body))
            with self.assertRaises(ValueError):
                sources.acquire_hf(plan, root, 1000, download)

    def test_hf_download_limit(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ValueError):
                sources.acquire_hf({'bytes': 100}, Path(temp)/'snapshot', 99, object())

    def test_deepscribe_permission(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with self.assertRaises(ValueError):
                sources.acquire_deepscribe(root/'archive', root/'missing', 100, object())

    def test_deepscribe_archive(self):
        body = gzip.compress(b'example data')
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            permission = root / 'test-permission.txt'
            permission.write_text('Synthetic test fixture, not real permission')
            opener = SimpleNamespace(open=lambda *a, **k: Response(body))
            result = sources.acquire_deepscribe(root/'archive', permission, 1000, opener)
            self.assertEqual(result['sha256'], hashlib.sha256(body).hexdigest())
            self.assertFalse(result['publisher_checksum_verified'])
            self.assertFalse(result['trainingDataApproved'])
            self.assertEqual(sources.acquire_deepscribe(root/'archive', permission, 1000, opener), result)

    def test_deepscribe_reject_html(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            permission = root/'permission.txt'
            permission.write_text('Synthetic fixture')
            opener = SimpleNamespace(open=lambda *a, **k: Response(b'<html>Denied</html>'))
            with self.assertRaises(ValueError):
                sources.acquire_deepscribe(root/'archive', permission, 1000, opener)
            self.assertFalse((root/'archive/acquisition-manifest.json').exists())


if __name__ == '__main__':
    unittest.main()
