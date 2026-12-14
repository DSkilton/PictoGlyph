import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pictoglyphml.training.queue import QueueConfiguration, SQLiteJobRepository, TrainingScheduler, TrainerRegistry, ReleaseValidator, GPUResourceManager, TrainingWorker
from pictoglyphml.training.queue.embedding_workload import EmbeddingWorkload, require_inherited_lock, reserved_hashes
from pictoglyphml.training.queue.integrity import digest


class PriorityTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.research = self.root / 'research'
        self.research.mkdir()
        self.repo = self.root / 'repo'
        self.repo.mkdir()
        home = patch('pathlib.Path.home', return_value=self.root / 'home')
        home.start()
        self.addCleanup(home.stop)
        self.config = QueueConfiguration(self.research, self.repo)
        self.repository = SQLiteJobRepository(self.config)
        self.registry = TrainerRegistry(self.config)
        self.validator = ReleaseValidator(self.config, self.registry)
        self.resources = GPUResourceManager(self.config)
        self.worker = TrainingWorker(self.config)
        self.scheduler = TrainingScheduler(self.repository, self.registry, self.validator, self.resources, self.worker)
        self.repository.add('background', 'Embeddings', 'Fixture', 0, 'embedding', parameters={'minutes': 5, 'batch_size': 16})
        self.repository.approve(self.repository.get('background'), {'fixture': True})

    def training(self):
        self.repository.add('train', 'Training', 'Fixture', 5000, 'visual')
        self.repository.approve(self.repository.get('train'), {'fixture': True})

    def test_tier_overrides_numeric_priority(self):
        self.training()
        self.assertEqual([job.id for job in self.repository.ready_jobs()], ['train', 'background'])
        self.assertFalse(self.repository.claim(self.repository.get('background'), {}))

    def test_p1_is_opt_in(self):
        self.assertEqual(self.scheduler.run_next()['status'], 'NO_READY_JOB')

    def test_training_dispatches_first(self):
        self.training()
        with patch.object(self.validator, 'verify'), patch.object(self.registry, 'command', return_value=(['unused'], self.research / 'checkpoint')), patch.object(self.worker, 'execute', return_value=('COMPLETED', {})):
            self.assertEqual(self.scheduler.run_next(include_p1=True)['job'], 'train')

    def test_p1_lock_contention(self):
        with self.resources.acquire():
            self.assertEqual(self.scheduler.run_next(include_p1=True)['status'], 'GPU_LOCK_BUSY')

    def test_real_child_completion_and_inherited_lock(self):
        output = self.research / 'experiments/background-background'
        lock = self.research / 'experiments/eligible-embeddings.lock'
        code = "import os,fcntl,json,sys,pathlib; fd=int(os.environ['PICTOGLYPH_EMBEDDING_LOCK_FD']); assert os.path.samestat(os.fstat(fd),pathlib.Path(sys.argv[2]).stat()); fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB); p=pathlib.Path(sys.argv[1]); p.mkdir(); (p/'summary.json').write_text(json.dumps({'status':'NO_ELIGIBLE_IMAGES','records':0,'training_approved':False}))"
        with patch.object(EmbeddingWorkload, 'verify'), patch.object(EmbeddingWorkload, 'command', return_value=([sys.executable, '-c', code, str(output), str(lock)], output)):
            result = self.scheduler.run_next(include_p1=True)
        self.assertEqual(result['status'], 'COMPLETED')
        self.assertEqual(result['embedding_report']['records'], 0)

    def test_missing_inherited_lock_rejected(self):
        with patch.dict('os.environ', {'PICTOGLYPH_EMBEDDING_LOCK_FD': '-1'}):
            with self.assertRaises(ValueError):
                require_inherited_lock(self.research / 'experiments/eligible-embeddings.lock')

    def test_reserved_evidence_validation(self):
        import gzip
        import csv
        directory = self.research / 'reserved'
        directory.mkdir()
        path = directory / 'reserved-hashes.csv.gz'
        with gzip.open(path, 'wt', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=['status', 'sha256'])
            writer.writeheader()
            writer.writerow({'status': 'HASHED', 'sha256': 'a' * 64})
        (directory / 'summary.json').write_text(json.dumps({'status': 'RESERVED_HASH_AUDIT_COMPLETE', 'counts': {'unresolved': 0, 'reserved_occurrences': 1}, 'reserved_hashes_sha256': digest(path), 'distinct_reserved_hashes': 1}))
        self.assertEqual(reserved_hashes(directory), {'a' * 64})
        path.write_bytes(b'changed')
        with self.assertRaises(ValueError):
            reserved_hashes(directory)


if __name__ == '__main__':
    unittest.main()
