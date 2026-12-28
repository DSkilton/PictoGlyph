import base64
import csv
import io
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image, PngImagePlugin

import validation_pack as pack


class ValidationPackTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.model = self.root / 'model'
        self.run = self.root / 'test-run'
        self.source = self.root / 'private-images'
        self.manifest = self.root / 'releases/hiragana-v1-approved/manifest.csv'
        self.output = self.root / 'samples.json'
        for path in (self.model, self.run, self.source, self.manifest.parent):
            path.mkdir(parents=True)
        (self.model / 'model.onnx').write_bytes(b'fixture model')
        (self.run / 'best.pt').write_bytes(b'fixture checkpoint')
        self.rows = []
        for i in range(35):
            path = self.source / f'private-{i}.png'
            info = PngImagePlugin.PngInfo()
            info.add_text('Notes', 'private-source-name')
            image = Image.new('RGBA', (700, 110), (i, 80, 15, 255))
            image.putpixel((0, 0), (0, 0, 0, 0))
            image.save(path, pnginfo=info)
            self.rows.append(['validation', 'true', pack.digest(path), 'あ', path.name])
        self.rows.sort(key=lambda row: row[2], reverse=True)
        self.rows[-1][3] = ''
        self.rows.extend([['train', 'true', '0'*64, 'a', 'missing-training.png'],
                          ['test', 'false', '1'*64, 'b', 'missing-held-out.png']])
        self.args = SimpleNamespace(model=self.model, model_sha256=pack.digest(self.model / 'model.onnx'),
                                    research_root=self.root, run=self.run, image_root=None)
        self.prepare()

    def prepare(self):
        with self.manifest.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['partition', 'training_approved', 'sha256', 'label', 'image_path'])
            writer.writerows(self.rows)
        release = pack.digest(self.manifest)
        self.args.release_sha256 = release
        metadata = {'format':'pictoglyph-glyphcnn-rgb64-v1', 'script':'Hiragana', 'modelSha256':self.args.model_sha256,
                    'releaseSha256':release, 'checkpointSha256':pack.digest(self.run / 'best.pt')}
        config = {'image_root':str(self.source), 'release_sha256':release, 'reserved_test_evaluated':False}
        (self.model / 'model.json').write_text(json.dumps(metadata))
        (self.run / 'configuration.json').write_text(json.dumps(config))
        (self.run / 'cohort.json').write_text(json.dumps({'validation':35}))

    def test_cli_writes_only_lowest_validation_checksums(self):
        command = [sys.executable, '-B', pack.__file__, '--release-sha256', self.args.release_sha256,
                   '--model-sha256', self.args.model_sha256, '--model', self.model, '--run', self.run,
                   '--research-root', self.root, '--image-root', self.source, '--output', self.output]
        subprocess.run(command, capture_output=True, check=True)
        self.assertEqual(stat.S_IMODE(self.output.stat().st_mode), 0o600)
        self.assertLessEqual(self.output.stat().st_size, 12 * 1024 * 1024)
        raw = self.output.read_bytes()
        self.assertNotIn(b'private-', raw)
        data = json.loads(raw)
        self.assertEqual(set(data), {'format', 'version', 'samples'})
        self.assertEqual(data['version'], self.args.model_sha256[:16])
        self.assertEqual(data['format'], 'pictoglyph-validation-v1')
        expected = sorted(r[2][:16] for r in self.rows if r[0] == 'validation')[:32]
        self.assertEqual([s['key'] for s in data['samples']], expected)
        self.assertEqual(data['samples'][0]['label'], '')
        self.assertEqual(data['samples'][1]['label'], 'あ')
        for row in data['samples']:
            self.assertEqual(set(row), {'key', 'label', 'image'})
            with Image.open(io.BytesIO(base64.b64decode(row['image'], validate=True))) as image:
                self.assertEqual(image.format, 'PNG')
                self.assertEqual(image.mode, 'RGB')
                self.assertLessEqual(max(image.size), 640)
                self.assertFalse(image.info)

    def test_refuses_overwrite_and_symlinks(self):
        self.output.write_bytes(b'existing')
        link = self.root / 'link'
        link.symlink_to(self.output)
        for path in (self.output, link):
            with self.assertRaises(FileExistsError):
                pack.save_new(path, b'replacement')
        self.assertEqual(self.output.read_bytes(), b'existing')

    def test_no_read_outside_selected_validation_set(self):
        for row in self.rows[:3]:
            (self.source / row[4]).unlink()
        self.assertEqual(len(json.loads(pack.build(self.args))['samples']), 32)

    def test_manifest_digest_and_approval(self):
        self.manifest.write_bytes(self.manifest.read_bytes() + b'\n')
        with self.assertRaisesRegex(ValueError, 'manifest'):
            pack.build(self.args)
        self.rows[0][1] = 'false'
        self.prepare()
        with self.assertRaisesRegex(ValueError, 'Unapproved'):
            pack.build(self.args)

    def test_model_and_checkpoint_mismatch(self):
        (self.run / 'best.pt').write_bytes(b'wrong')
        with self.assertRaisesRegex(ValueError, 'checkpoint'):
            pack.build(self.args)
        (self.model / 'model.onnx').write_bytes(b'wrong')
        with self.assertRaisesRegex(ValueError, 'Model'):
            pack.build(self.args)

    def test_invalid_source_and_image_tampering(self):
        original = self.source / self.rows[34][4]
        external = original.rename(self.root / 'outside.png')
        original.symlink_to(external)
        with self.assertRaisesRegex(ValueError, 'path'):
            pack.build(self.args)
        original.unlink()
        original.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            pack.build(self.args)

    def test_reserved_test_and_count_mismatch(self):
        (self.run / 'cohort.json').write_text('{"validation":36}')
        with self.assertRaisesRegex(ValueError, 'count'):
            pack.build(self.args)
        config = self.run / 'configuration.json'
        config.write_text(json.dumps({**json.loads(config.read_text()), 'reserved_test_evaluated':True}))
        with self.assertRaisesRegex(ValueError, 'development'):
            pack.build(self.args)

    def test_total_size_limit(self):
        with patch.object(pack, 'clean_image', return_value='A' * (pack.MAX_BYTES // 32)):
            with self.assertRaisesRegex(ValueError, '12 MiB'):
                pack.build(self.args)


if __name__ == '__main__':
    unittest.main()
