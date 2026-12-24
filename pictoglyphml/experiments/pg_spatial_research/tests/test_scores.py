import json
import tempfile
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import unittest
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from pictoglyphml.experiments.pg_spatial_research.reports.__main__ import main
from pictoglyphml.experiments.pg_extended_research.common import csv_write, json_write
from pictoglyphml.experiments.pg_spatial_research import nca
from pictoglyphml.experiments.pg_spatial_research.reports.scores import collect


class ScoresTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.root = root / 'queue'
        images = root / 'images'
        images.mkdir()
        lock = root / 'gpu.lock'
        lock.touch()
        manifest = root / 'release/manifest.csv'
        manifest.parent.mkdir()
        rows = [dict(id=part, image_path=f'{part}.png', group=part, label='x', sha256=str(i) * 64,
                     partition=part, training_approved='true') for i, part in enumerate(('train', 'validation', 'test'))]
        csv_write(manifest, rows, list(rows[0]))
        nca.plan(SimpleNamespace(output=self.root, image_root=images, gpu_lock=lock, manifest=manifest,
                                 release_sha256=nca.sha(manifest), max_train=1, max_validation=1, size=64))
        self.plan = json.loads((self.root / 'plan.json').read_text())
        for job in self.plan['jobs']:
            folder = self.root / job['name']
            folder.mkdir()
            json_write(folder / 'status.json', dict(status='COMPLETED', reserved_test_evaluated=False))
            metrics = {}
            for ratio, side in ((0.25, 32), (0.4, 40), (0.6, 50)):
                steps = [1] if job['model'] == 'cnn' else [4, 16] if job['steps'] == 16 else [4, 8, 16]
                counts = dict(masked_pixels=side**2, target_ink_pixels=side**2 // 4)
                for step in steps:
                    mae = (job['seed'] + job['steps'] + step) / 200
                    model = dict(counts, masked_mae=mae, masked_ink_iou=0.5, masked_ink_recall=1., masked_ink_precision=0.5)
                    metrics[f'{ratio}/steps{step}'] = dict(model=model, blank_fill=dict(counts, masked_mae=.33))
            json_write(folder / 'summary.json', dict(status='COMPLETED_DEVELOPMENT', reserved_test_evaluated=False,
                       job=job, cohort_sha256=self.plan['cohort_sha256'], train=1, validation=1, metrics=metrics))
        self.path = self.root / 'cnn-steps1-s17/summary.json'

    def test_all_mask_and_step_pairs(self):
        plan, rows = collect(self.root)
        self.assertEqual(plan, self.plan)
        self.assertEqual(len(rows), 27)
        self.assertEqual({row['ratio'] for row in rows}, {.25, .4, .6})
        for row in rows:
            self.assertEqual(row['seeds'], 3)
            self.assertAlmostEqual(row['mae'], (44 + row['train_steps'] + row['steps']) / 200)
            self.assertAlmostEqual(row['blank_mae'], .33)
            self.assertEqual(row['all_ink_iou'], .25)
            self.assertEqual((row['iou'], row['precision'], row['recall']), (.5, .5, 1.))
        self.assertEqual({r['train_steps'] for r in rows if r['model'] == 'nca' and r['steps'] == 16}, {8, 16})

    def test_undefined_precision_is_not_dropped(self):
        summary = json.loads(self.path.read_text())
        summary['metrics']['0.4/steps1']['model'].update(masked_ink_precision=None, masked_ink_iou=0., masked_ink_recall=0.)
        json_write(self.path, summary)
        _, rows = collect(self.root)
        self.assertEqual([(r['model'], r['ratio']) for r in rows if r['precision'] is None], [('cnn', .4)])

    def test_mismatched_or_partial_summary(self):
        summary = json.loads(self.path.read_text())
        for change in (dict(job=self.plan['jobs'][1]), dict(reserved_test_evaluated=True), dict(cohort_sha256='c' * 64),
                       dict(train=10), dict(status='RUNNING'), dict(metrics={})):
            with self.subTest(change=change), self.assertRaises(ValueError):
                json_write(self.path, dict(summary, **change))
                collect(self.root)
        summary['metrics']['0.4/steps1']['model']['target_ink_pixels'] += 1
        json_write(self.path, summary)
        with self.assertRaisesRegex(ValueError, 'mask'):
            collect(self.root)

    def test_incomplete_or_unsafe_plan(self):
        jobs = self.plan['jobs']
        for invalid in (jobs[:-1], jobs + [jobs[0]], [dict(jobs[0], name='../outside')]):
            json_write(self.root / 'plan.json', dict(self.plan, jobs=invalid))
            with self.assertRaises(ValueError):
                collect(self.root)
        json_write(self.root / 'plan.json', self.plan)
        moved = self.path.rename(self.root.parent / 'outside.json')
        self.path.symlink_to(moved)
        with self.assertRaisesRegex(ValueError, 'local queue file'):
            collect(self.root)

    def test_stale_status_or_cohort(self):
        path = self.path.with_name('status.json')
        json_write(path, dict(status='PAUSED', reserved_test_evaluated=False))
        with self.assertRaisesRegex(ValueError, 'completed'):
            collect(self.root)
        (self.root / 'cohort.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            collect(self.root)

    def test_compare_saved_inputs_and_preserve_outputs(self):
        folder = self.root.parent / 'review'
        args = ['--nca', str(self.root), '--output', str(folder)]
        for i, job in enumerate(self.plan['jobs']):
            sheet = Image.new('L', (256, 64), 255)
            sheet.putpixel((210, 10), i)
            path = self.root / job['name'] / 'examples.png'
            sheet.save(path)
        with redirect_stdout(StringIO()):
            self.assertEqual(main(args), 0)
        html = (folder / 'index.html').read_text()
        self.assertEqual(html.count('background-image:url(data:image/png;base64,'), 12)
        self.assertEqual(html.count('role="img"'), 21)
        self.assertIn('id="ratio-40" checked', html)
        self.assertIn('id="seed-17" checked', html)
        self.assertNotIn('<script', html)
        self.assertEqual(len(json.loads((folder / 'nca.json').read_text())['scores']), 27)
        with self.assertRaises(FileExistsError):
            main(args)
        sheet.putpixel((128, 10), 0)
        sheet.save(path)
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            self.assertEqual(main(args[:-1] + [str(folder) + '-again']), 1)
        error = (self.root.parent / 'review-again/index.html').read_text()
        self.assertIn('masks differ', error)
        self.assertNotIn('data:image/png', error)
        self.assertEqual((folder / 'index.html').read_text(), html)
