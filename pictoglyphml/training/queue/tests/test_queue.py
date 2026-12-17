import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from pictoglyphml.training.queue import QueueConfiguration, SQLiteJobRepository, TrainingScheduler, TrainerRegistry, ReleaseValidator, GPUResourceManager, TrainingWorker
from pictoglyphml.training.queue.integrity import digest
from pictoglyphml.training.queue.models import JobStatus
from pictoglyphml.training.queue.resource_manager import ResourceBusy
from pictoglyphml.training.queue.validator import REVIEW_CHECKS, REQUIRED_FIELDS, validate_manifest

class QueueTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.research = self.root / 'research'
        self.research.mkdir()
        self.repository_path = self.root / 'repo'
        self.repository_path.mkdir()
        self.home = self.root / 'home'
        self.home.mkdir()
        home = patch('pathlib.Path.home', return_value=self.home)
        home.start()
        self.addCleanup(home.stop)
        self.config = QueueConfiguration(self.research, self.repository_path)
        self.repository = SQLiteJobRepository(self.config)
        self.registry = TrainerRegistry(self.config)
        self.validator = ReleaseValidator(self.config, self.registry)
        self.resources = GPUResourceManager(self.config)
        self.worker = TrainingWorker(self.config)
        self.scheduler = TrainingScheduler(self.repository, self.registry, self.validator, self.resources, self.worker)
        self.repository.seed()
        self.images = self.root / 'images'
        self.images.mkdir()
        self.manifest = self.root / 'release.csv'
        self.audit = self.root / 'audit.json'
        self.rows = []
        for index, (partition, label) in enumerate([('train', 'a'), ('train', 'b'), ('validation', 'a'), ('test', 'b')]):
            image = self.images / f'{index}.png'
            image.write_bytes(f'fixture-{index}'.encode())
            self.rows.append(dict(id=str(index), image_path=image.name, sha256=digest(image), label=label, group=f'group-{index}', partition=partition, material='paper', representation='crop', training_approved='true'))
        self.write_manifest()
        experiments = self.repository_path / 'pictoglyphml/experiments'
        for name in ('visual_research', 'specialist_learning'):
            directory = self.repository_path / 'pictoglyphml/training' / name
            directory.mkdir(parents=True)
            (directory / 'train.py').write_text('pass\n')
        experiments.mkdir(parents=True, exist_ok=True)
        configuration = self.repository_path / 'pictoglyphml/configuration'
        configuration.mkdir()
        (configuration / 'learning.py').write_text('pass\n')
        models = self.repository_path / 'pictoglyphml/models'
        models.mkdir(parents=True)
        for name in ('__init__.py', 'visual.py', 'specialist.py'):
            (models / name).write_text('pass\n')

    def write_manifest(self):
        with self.manifest.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=sorted(REQUIRED_FIELDS))
            writer.writeheader()
            writer.writerows(self.rows)

    def approval(self, job_id='modern-cnn', checks=None):
        self.audit.write_text(json.dumps({'job_id': job_id, 'manifest_sha256': digest(self.manifest), 'reviewer': 'test-reviewer', 'training_approved': True, 'checks': checks if checks is not None else dict.fromkeys(REVIEW_CHECKS, True), 'evidence': 'Synthetic test fixture, not real approval'}))
        job = self.repository.get(job_id)
        return job, self.validator.approval(job, self.manifest, self.images, digest(self.manifest), self.audit, 'test-reviewer')

    def approve(self, job_id='modern-cnn'):
        job, approval = self.approval(job_id)
        self.repository.approve(job, approval)

    def test_seed_and_persistence(self):
        self.assertEqual(self.repository.seed(), 0)
        self.assertEqual(len(SQLiteJobRepository(self.config).list()), 12)
        self.repository.add('test-plan', 'Test', 'Record an instruction', 100)
        self.assertEqual(self.repository.show('test-plan')['events'][0]['status'], 'PLANNED')
        self.assertEqual(self.scheduler.run_next()['status'], 'NO_READY_JOB')

    def test_unsupported_trainer(self):
        with self.assertRaises(ValueError):
            self.approval('modern-to-ancient')

    def test_missing_review(self):
        with self.assertRaises(ValueError):
            self.approval(checks={})

    def test_unapproved_row(self):
        self.rows[0]['training_approved'] = 'false'
        self.write_manifest()
        with self.assertRaises(ValueError):
            self.approval()

    def test_changed_crop(self):
        (self.images / '0.png').write_bytes(b'changed')
        with self.assertRaises(ValueError):
            self.approval()

    def test_group_leakage(self):
        self.rows[-1]['group'] = self.rows[0]['group']
        self.write_manifest()
        with self.assertRaises(ValueError):
            self.approval()

    def test_duplicate_hash(self):
        self.rows[-1]['sha256'] = self.rows[0]['sha256']
        self.rows[-1]['image_path'] = self.rows[0]['image_path']
        self.write_manifest()
        with self.assertRaises(ValueError):
            self.approval()

    def test_gpu_lock_contention(self):
        self.approve()
        with self.resources.acquire():
            self.assertEqual(self.scheduler.run_next()['status'], 'GPU_LOCK_BUSY')
        self.assertEqual(self.repository.get('modern-cnn').status, JobStatus.READY)

    def test_changed_manifest(self):
        self.approve()
        self.manifest.write_text('changed')
        with self.assertRaises(ValueError):
            self.scheduler.run_next()
        self.assertEqual(self.repository.get('modern-cnn').status, JobStatus.READY)

    def test_changed_code(self):
        self.approve()
        (self.repository_path / 'pictoglyphml/training/visual_research/train.py').write_text('changed')
        with self.assertRaises(ValueError):
            self.scheduler.run_next()

    def test_dependency_and_stale_running(self):
        self.approve('historical-contrastive')
        self.assertEqual(self.scheduler.run_next()['status'], 'NO_READY_JOB')
        self.approve('modern-cnn')
        self.assertTrue(self.repository.claim(self.repository.get('modern-cnn'), {}))
        self.assertEqual(self.scheduler.run_next()['status'], 'REVIEW_REQUIRED')

    def test_reset_and_cancel(self):
        self.approve()
        self.repository.reset_approval('modern-cnn', 'New audit needed')
        self.assertIsNone(self.repository.get('modern-cnn').approval)
        self.repository.cancel('modern-cnn', 'No longer needed')
        self.assertEqual(self.repository.get('modern-cnn').status, JobStatus.CANCELLED)

    def test_actual_worker_success(self):
        self.approve()
        output = self.config.checkpoints / 'modern-cnn'
        script = "from pathlib import Path; import json,sys; p=Path(sys.argv[1]); p.mkdir(); (p/'best.pt').write_bytes(b'fixture'); (p/'status.json').write_text(json.dumps({'status':'COMPLETED','test_evaluated':False}))"
        command = [sys.executable, '-c', script, str(output)]
        with patch.object(self.registry, 'command', return_value=(command, output)):
            result = self.scheduler.run_next()
        self.assertEqual(result['status'], JobStatus.COMPLETED)
        self.assertEqual(result['best_checkpoint_sha256'], digest(output / 'best.pt'))
        self.assertEqual(self.repository.get('modern-cnn').status, JobStatus.COMPLETED)

    def test_actual_worker_failure(self):
        self.approve()
        output = self.config.checkpoints / 'modern-cnn'
        with patch.object(self.registry, 'command', return_value=([sys.executable, '-c', 'raise SystemExit(7)'], output)):
            result = self.scheduler.run_next()
        self.assertEqual(result['status'], JobStatus.FAILED)
        self.assertEqual(result['exit_code'], 7)

    def test_custom_instruction_with_dependencies(self):
        self.registry.validate_parameters('visual', {'epochs': 2, 'batch_size': 8})
        self.repository.add('modern-smoke', 'Smoke', 'Small development run', 5, 'visual', ['modern-cnn'], {'epochs': 2, 'batch_size': 8})
        job = self.repository.get('modern-smoke')
        self.assertEqual(job.dependencies, ('modern-cnn',))
        self.assertEqual(job.parameters['epochs'], 2)
        with self.assertRaises(ValueError):
            self.repository.add('bad-dependency', 'Bad', 'Unknown dependency', 5, 'visual', ['unknown'])
        with self.assertRaises(ValueError):
            self.registry.validate_parameters('visual', {'device': 'cpu'})

    def test_default_repository(self):
        self.assertEqual(QueueConfiguration.defaults().repository, Path(__file__).resolve().parents[4])

if __name__ == '__main__':
    unittest.main()
