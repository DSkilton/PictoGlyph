import csv
import json
import sqlite3
from pathlib import Path
import tempfile
import unittest

from pictoglyphml.knowledge_graph.versioning import create_version, digest


class GraphVersionTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.parent = self.root / 'v1' / 'knowledge-graph.sqlite3'
        self.parent.parent.mkdir()
        with sqlite3.connect(self.parent) as db:
            db.executescript('CREATE TABLE node(id TEXT PRIMARY KEY, kind TEXT NOT NULL, properties TEXT NOT NULL); CREATE TABLE edge(id TEXT PRIMARY KEY, source TEXT NOT NULL REFERENCES node(id), relation TEXT NOT NULL, target TEXT NOT NULL REFERENCES node(id), properties TEXT NOT NULL); INSERT INTO node VALUES ("old", "Manuscript", "{}");')
        self.damage = self.root / 'damage'
        self.damage.mkdir()
        (self.damage / 'report.json').write_text(json.dumps({'test_evaluated': False}))
        (self.damage / 'ranks.csv').write_text('record_id,rank\n1,1\n')
        self.rows = [{'job_id': 'cnn', 'fraction': '.2', 'mode': 'document-max', 'queries': '10', 'top_1': '.8', 'top_5': '.9', 'mrr': '.85'}]
        self.write_rows()

    def tearDown(self):
        self.temp.cleanup()

    def write_rows(self):
        with (self.damage / 'comparison.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)

    def test_copy_and_import(self):
        before = digest(self.parent)
        result = create_version(self.parent, self.damage, self.root / 'v2')
        self.assertEqual(before, digest(self.parent))
        self.assertEqual(result['after'], {'node': 3, 'edge': 1})
        self.assertEqual(result['graph_sha256'], digest(self.root / 'v2' / 'knowledge-graph.sqlite3'))
        with sqlite3.connect(self.root / 'v2' / 'knowledge-graph.sqlite3') as db:
            self.assertEqual(db.execute('SELECT kind FROM node WHERE id="old"').fetchone()[0], 'Manuscript')
            props = json.loads(db.execute('SELECT properties FROM node WHERE kind="DamageRetrievalMeasurement"').fetchone()[0])
            self.assertFalse(props['training_eligible'])

    def test_duplicate_rejected(self):
        self.rows *= 2
        self.write_rows()
        with self.assertRaises(ValueError):
            create_version(self.parent, self.damage, self.root / 'v2')
        self.assertFalse((self.root / 'v2').exists())

    def test_reimport_rejected(self):
        create_version(self.parent, self.damage, self.root / 'v2')
        with self.assertRaises(ValueError):
            create_version(self.root / 'v2' / 'knowledge-graph.sqlite3', self.damage, self.root / 'v3')
        self.assertFalse((self.root / 'v3').exists())

    def test_invalid_metric_rejected(self):
        self.rows[0]['top_1'] = '2'
        self.write_rows()
        with self.assertRaises(ValueError):
            create_version(self.parent, self.damage, self.root / 'v2')
        self.assertFalse((self.root / 'v2').exists())

    def test_existing_destination_rejected(self):
        with self.assertRaises(ValueError):
            create_version(self.parent, self.damage, self.parent.parent)


if __name__ == '__main__':
    unittest.main()
