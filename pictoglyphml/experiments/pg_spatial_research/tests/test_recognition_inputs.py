import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from pictoglyphml.experiments.pg_extended_research import common
from pictoglyphml.experiments.pg_spatial_research import nca
from pictoglyphml.experiments.pg_spatial_research.recognition.inputs import load_inputs


def read(path):
    return json.loads(path.read_text())


class RecognitionInputTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.queue, self.classifier, self.images = root / 'queue', root / 'classifier', root / 'images'
        self.classifier.mkdir()
        self.images.mkdir()
        manifest, lock = root / 'release/manifest.csv', root / 'gpu.lock'
        manifest.parent.mkdir()
        lock.touch()
        rows = [dict(id=str(i), group=part, sha256=str(i) * 64, image_path=f'{i}.png', partition=part,
                     training_approved='false' if part == 'test' else 'true', label='BAABB'[i])
                for i, part in enumerate(('train', 'train', 'validation', 'validation', 'test'))]
        for row in rows[2:4]:
            path = self.images / row['image_path']
            path.write_bytes(row['id'].encode())
            row['sha256'] = common.sha(path)
        common.csv_write(manifest, rows, list(rows[0]))
        digest = common.sha(manifest)
        nca.plan(SimpleNamespace(manifest=manifest, release_sha256=digest, max_train=2, max_validation=2,
                                 size=64, output=self.queue, image_root=self.images, gpu_lock=lock))
        self.plan = read(self.queue / 'plan.json')
        self.set_queue_rows(read(self.queue / 'cohort.json'))

        dev = self.classifier / 'development_cohort.csv'
        common.csv_write(dev, rows[:4], ('id', 'sha256', 'label', 'group', 'partition'))
        self.config = self.classifier / 'configuration.json'
        self.summary = self.classifier / 'summary.json'
        common.json_write(self.config, dict(command='vision', size=64, embedding_dim=128, release_sha256=digest,
                                           reserved_test_evaluated=False))
        common.json_write(self.classifier / 'status.json', dict(status='COMPLETED', reserved_test_evaluated=False))
        common.json_write(self.summary, dict(status='COMPLETED_DEVELOPMENT', reserved_test_evaluated=False,
                                            release_sha256=digest, cohort_sha256=common.sha(dev)))
        common.json_write(self.classifier / 'cohort.json', dict(supervised_train=2, validation=2, classes={'A': 0, 'B': 1},
                          baseline_code_sha256=common.sha(Path(common.__file__).with_name('baseline.py'))))

    def set_queue_rows(self, rows):
        path = self.queue / 'cohort.json'
        common.json_write(path, rows)
        self.plan['cohort_sha256'] = common.sha(path)
        common.json_write(self.queue / 'plan.json', self.plan)
        m = dict(masked_pixels=100, target_ink_pixels=30, masked_mae=.2, masked_ink_iou=.4,
                 masked_ink_precision=.5, masked_ink_recall=.6)
        for job in self.plan['jobs']:
            folder = self.queue / job['name']
            folder.mkdir(exist_ok=True)
            steps = {1} if job['model'] == 'cnn' else {4, 16, job['steps']}
            metrics = {f'{r}/steps{s}': dict(model=m, blank_fill=m) for r in (.25, .4, .6) for s in steps}
            common.json_write(folder / 'status.json', dict(status='COMPLETED', reserved_test_evaluated=False))
            common.json_write(folder / 'summary.json', dict(job=job, status='COMPLETED_DEVELOPMENT', train=2, validation=2,
                              reserved_test_evaluated=False, cohort_sha256=self.plan['cohort_sha256'], metrics=metrics))

    def test_validation_only_with_missing_training_and_test_files(self):
        cohort = read(self.queue / 'cohort.json')
        cohort['validation'].reverse()
        self.set_queue_rows(cohort)
        plan, rows, classes, dim = load_inputs(self.queue, self.classifier)
        self.assertEqual(plan, self.plan)
        self.assertEqual([r['id'] for r in rows], ['3', '2'])
        self.assertEqual([classes[r['label']] for r in rows], [1, 0])
        self.assertEqual(dim, 128)
        (self.images / '2.png').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            load_inputs(self.queue, self.classifier)

    def test_classifier_rejects_different_or_incomplete_inputs(self):
        for path, change in [(self.config, dict(size=96)), (self.config, dict(release_sha256='b' * 64)),
                             (self.summary, dict(reserved_test_evaluated=True)), (self.summary, dict(cohort_sha256='c' * 64)),
                             (self.classifier / 'cohort.json', dict(classes={'B': 0, 'A': 1})),
                             (self.classifier / 'cohort.json', dict(baseline_code_sha256='f' * 64))]:
            before = read(path)
            common.json_write(path, dict(before, **change))
            with self.subTest(change=change), self.assertRaises(ValueError):
                load_inputs(self.queue, self.classifier)
            common.json_write(path, before)
        dev = self.classifier / 'development_cohort.csv'
        dev.write_text(dev.read_text().replace(',B,train,', ',A,train,'))
        common.json_write(self.summary, dict(read(self.summary), cohort_sha256=common.sha(dev)))
        with self.assertRaisesRegex(ValueError, 'development rows'):
            load_inputs(self.queue, self.classifier)

    def test_renaming_or_repinning_cannot_introduce_a_reserved_or_duplicate_row(self):
        original = read(self.queue / 'cohort.json')
        for split, change in [('train', dict(id='4')), ('validation', dict(image_path='4.png')),
                              ('validation', original['validation'][1])]:
            cohort = {key: list(values) for key, values in original.items()}
            cohort[split][0] = dict(cohort[split][0], **change)
            self.set_queue_rows(cohort)
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'identity'):
                load_inputs(self.queue, self.classifier)
