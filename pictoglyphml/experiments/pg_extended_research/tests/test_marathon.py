import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from pictoglyphml.experiments.pg_extended_research.common import sha, json_write
from pictoglyphml.experiments.pg_extended_research import marathon


def fixture(root):
    import numpy as np
    from PIL import Image
    images = root / 'images'
    images.mkdir()
    release = root / 'release'
    release.mkdir()
    rows = []
    for i in range(12):
        image = images / f'{i}.png'
        Image.fromarray(np.random.default_rng(i).integers(0, 255, (32, 32, 3), dtype=np.uint8)).save(image)
        rows.append(dict(id=str(i), image_path=image.name, sha256=sha(image), label=str(i % 2), group=f'g{i}',
                         partition='train' if i < 8 else ('validation' if i < 11 else 'test'), training_approved='true'))
    (images / '11.png').unlink()
    manifest = release / 'manifest.csv'
    with manifest.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lock = root / 'gpu.lock'
    lock.touch()
    return manifest, images, lock


class MarathonTests(unittest.TestCase):
    def test_plan_pause_resume_and_blocked_library(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest, images, lock = fixture(root)
            out = root / 'queue'
            marathon.plan(SimpleNamespace(output=out, manifest=manifest, release_sha256=sha(manifest), image_root=images,
                                         gpu_lock=lock, cpu_threads=1, workers=0, batch_size=4, epochs=2))
            plan = json.loads((out / 'plan.json').read_text())
            self.assertEqual(len(plan['jobs']), 23)
            self.assertEqual(plan['partitions']['test'], 1)
            self.assertEqual(plan['library_stage']['status'], 'BLOCKED_DATA')
            self.assertEqual(len({r['name'] for r in plan['jobs']}), 23)
            self.assertEqual(marathon.status(out)['counts'], {'PENDING': 23})
            args = SimpleNamespace(output=out, device='cuda', limit=1)
            first = out / plan['jobs'][0]['name']

            def fake_run(cmd, **kwargs):
                if '--resume' in cmd:
                    json_write(first / 'summary.json', {'status': 'COMPLETED_DEVELOPMENT', 'reserved_test_evaluated': False})
                    json_write(first / 'status.json', {'status': 'COMPLETED'})
                else:
                    first.mkdir()
                    json_write(first / 'status.json', {'status': 'PAUSED'})
                return SimpleNamespace(returncode=0)

            with patch.object(marathon.subprocess, 'run', side_effect=fake_run) as child:
                (out / 'PAUSE').touch()
                marathon.run(args)
                child.assert_not_called()
                (out / 'PAUSE').unlink()
                marathon.run(args)
                self.assertEqual(marathon.status(out)['counts'], {'PAUSED': 1, 'PENDING': 22})
                marathon.run(args)
                self.assertEqual(marathon.status(out)['counts'], {'COMPLETED': 1, 'PENDING': 22})


@unittest.skipUnless(importlib.util.find_spec('torch'), 'PyTorch unavailable')
class PauseResumeTests(unittest.TestCase):
    def test_supervised_and_auxiliary_resume(self):
        import torch
        from pictoglyphml.experiments.pg_extended_research.__main__ import main
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest, images, _ = fixture(root)
            common = ['vision', '--manifest', str(manifest), '--release-sha256', sha(manifest), '--image-root', str(images),
                      '--device', 'cpu', '--epochs', '2', '--pretrain-epochs', '1', '--gan-epochs', '1',
                      '--workers', '0', '--cpu-threads', '1', '--size', '32', '--embedding-dim', '16', '--batch-size', '4']
            pause = root / 'pause'
            for name, options, phase in [('base', [], 'supervised'), ('ssl', ['--pretrain', 'masked'], 'pretrain'),
                                         ('gan', ['--allow-synthetic', '--synthetic-fraction', '.25'], 'gan')]:
                out = root / name
                uninterrupted = root / (name + '-control')
                main([*common, '--output', str(uninterrupted), *options])
                pause.touch()
                args = [*common, '--output', str(out), '--pause-file', str(pause), *options]
                main(args)
                self.assertEqual(json.loads((out / 'status.json').read_text())['status'], 'PAUSED')
                self.assertTrue((out / (phase + '-latest.pt')).exists())
                pause.unlink()
                main([*args, '--resume'])
                summary = json.loads((out / 'summary.json').read_text())
                self.assertFalse(summary['reserved_test_evaluated'])
                self.assertEqual(summary['epochs_completed'], 2)
                self.assertEqual(summary['metrics'], json.loads((uninterrupted / 'summary.json').read_text())['metrics'])
                final = torch.load(out / 'best.pt', weights_only=True)
                control = torch.load(uninterrupted / 'best.pt', weights_only=True)
                self.assertTrue(all(torch.equal(final[k], control[k]) for k in final))
