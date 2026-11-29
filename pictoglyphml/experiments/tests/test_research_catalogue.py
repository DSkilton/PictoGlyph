import csv
import json
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from PIL import Image

from pictoglyphml.monitoring.callbacks import TensorBoard
from pictoglyphml.monitoring.experiment import Experiment, file_sha256
from pictoglyphml.research.catalogue import build_snapshot, open_snapshot, summary, collect_tensorboard
from pictoglyphml.research.dashboard import snapshots


class Writer:
    def __init__(self, log_dir):
        self.path = Path(log_dir)

    def add_scalar(self, *args):
        pass

    def close(self):
        pass


class CatalogueTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = self.root / 'research-datasets'
        self.research = self.root / 'research'
        self.source = self.data / 'scripts' / 'fixture' / 'extracted'
        self.source.mkdir(parents=True)
        Image.new('RGB', (12, 8), 'white').save(self.source / 'a.png')
        (self.source / 'b.png').write_bytes((self.source / 'a.png').read_bytes())
        (self.source / 'shape.svg').write_text('<svg xmlns="http://www.w3.org/2000/svg"/>')

    def test_read_only_snapshots_and_duplicates(self):
        original = file_sha256(self.source / 'a.png')
        first = build_snapshot(self.data, self.research, quality=True)
        with closing(open_snapshot(self.research)) as db:
            self.assertEqual(summary(db)['exact_duplicate_groups'], 1)
            self.assertEqual(summary(db)['duplicate_extra_copies'], 1)
            self.assertEqual(db.execute("SELECT width,height,contrast FROM assets WHERE path LIKE '%a.png'").fetchone()[:], (12, 8, 0.0))
            with self.assertRaises(Exception):
                db.execute('DELETE FROM assets')
        (self.source / 'new.txt').write_text('additional')
        second = build_snapshot(self.data, self.research)
        self.assertNotEqual(first, second)
        self.assertEqual(file_sha256(self.source / 'a.png'), original)
        self.assertEqual(len(snapshots(self.research)), 2)
        with closing(open_snapshot(self.research, first.name)) as db:
            self.assertEqual(db.execute('SELECT count(*) FROM assets').fetchone()[0], 3)
        with closing(open_snapshot(self.research)) as db:
            self.assertEqual(db.execute('SELECT count(*) FROM assets').fetchone()[0], 4)

    def test_separate_inferred_metadata_and_annotations(self):
        path = self.data / 'enrichment' / 'enriched_images.csv'
        path.parent.mkdir()
        with path.open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['source_id', 'image_path', 'image_kind', 'link_status', 'material', 'visual_material_candidate', 'visual_status'])
            writer.writerow(['fixture', 'a.png', 'photo', 'LINKED', 'clay', 'stone', 'SCORED'])
        build_snapshot(self.data, self.research)
        with closing(open_snapshot(self.research)) as db:
            self.assertEqual(db.execute('SELECT material,inferred_material FROM observations').fetchone()[:], ('clay', 'stone'))

    def test_annotation_levels_and_review_not_double_counted(self):
        folder = self.data / 'manifests' / 'annotations'
        folder.mkdir(parents=True)
        text = 'dataset,annotation_file,level,gardiner,status,image_sha256,image_path\nMEH,annotations.json,sign,A1,SOURCE_PROVIDED_UNVERIFIED,abc,a.png\nMEH,annotations.json,line,A1-A2,REVIEW_REQUIRED,abc,a.png\n'
        (folder / 'meh_manifest.csv').write_text(text)
        (folder / 'meh_review.csv').write_text(text)
        build_snapshot(self.data, self.research)
        with closing(open_snapshot(self.research)) as db:
            self.assertEqual(db.execute('SELECT count(*) FROM observations').fetchone()[0], 2)
            self.assertEqual(db.execute('SELECT count(label) FROM observations').fetchone()[0], 1)

    def test_experiment_discovery_and_historical_logs(self):
        with Experiment(self.data / 'manifests' / 'mmm' / 'runs', 'example', {}) as run:
            run.record_result('validation', 'rgb', {'mrr': .5}, 'fixed')
        local = run.directory / 'tensorboard'
        local.mkdir()
        (local / 'events.out.tfevents.fixture').write_bytes(b'test fixture')
        build_snapshot(self.data, self.research)
        with closing(open_snapshot(self.research)) as db:
            self.assertEqual(db.execute('SELECT value FROM experiment_metrics').fetchone()[0], .5)
            self.assertEqual(collect_tensorboard(db, self.research)['copied'], [run.run_id])
            self.assertEqual(collect_tensorboard(db, self.research)['copied'], [])
        self.assertTrue((local / 'events.out.tfevents.fixture').exists())

    def test_central_tensorboard_location(self):
        callback = TensorBoard(Writer, log_root=self.research / 'tensorboard')
        with Experiment(self.research / 'experiments', 'test', {}, [callback]) as run:
            pass
        expected = self.research / 'tensorboard' / run.run_id
        self.assertEqual(callback.writer.path, expected)
        self.assertEqual(json.loads((run.directory / 'tensorboard_location.json').read_text())['path'], str(expected))

    def test_nested_output_rejected(self):
        with self.assertRaises(ValueError):
            build_snapshot(self.data, self.data / 'research')
        self.assertFalse((self.data / 'research').exists())

    def test_corrupt_image_reported(self):
        (self.source / 'bad.png').write_text('not an image')
        build_snapshot(self.data, self.research)
        with closing(open_snapshot(self.research)) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM issues WHERE stage='inspection'").fetchone()[0], 1)
            self.assertIsNone(db.execute("SELECT width FROM assets WHERE path LIKE '%bad.png'").fetchone()[0])


if __name__ == '__main__':
    unittest.main()
