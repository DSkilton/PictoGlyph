import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from pictoglyphml.experiments.pg_spatial_research.reports.library import inspect_library


class LibraryReportTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix='qa #')
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.database = self.root / 'library.sqlite3'
        with closing(sqlite3.connect(self.database)) as db:
            db.executescript("""
                CREATE TABLE occurrences(n INTEGER PRIMARY KEY, sha TEXT, collection TEXT);
                CREATE TABLE candidates(sha TEXT PRIMARY KEY, n INTEGER) WITHOUT ROWID;
                CREATE TABLE qa(sha TEXT PRIMARY KEY, n INTEGER, status TEXT) WITHOUT ROWID;
                INSERT INTO occurrences VALUES (1,'a','one'),(2,'b','one'),(3,'b','alias'),
                                               (4,'c','two'),(5,'d','two');
                INSERT INTO candidates VALUES ('a',1),('b',2),('c',4),('d',5);
                INSERT INTO qa VALUES ('a',1,'PASS'),('b',2,'LOW_CONTRAST'),('c',4,'DECODE_ERROR');
            """)

    def test_partial_then_complete(self):
        partial = inspect_library(self.root)
        self.assertEqual(partial['qa_checked'], 3)
        self.assertEqual(partial['qa_pending'], 1)
        self.assertFalse(partial['qa_complete'])
        self.assertIsNone(partial['source_review_progress'])
        self.assertEqual(partial['source_review_rows'], 0)
        with closing(sqlite3.connect(self.database)) as db:
            db.execute("INSERT INTO qa VALUES ('d',5,'LOW_CONTRAST')")
            db.commit()
        progress = self.root / 'source-review-progress.csv'
        progress.write_text('path,review_required\narchive,"one\ntwo"\n')
        original = self.database.read_bytes()
        result = json.loads(json.dumps(inspect_library(self.root)))
        self.assertEqual(self.database.read_bytes(), original)
        self.assertEqual(result['candidates'], 4)
        self.assertTrue(result['qa_complete'])
        self.assertEqual(result['qa'], {'PASS': 1, 'LOW_CONTRAST': 2, 'DECODE_ERROR': 1})
        self.assertEqual(result['failures_by_collection'], {
            'one': {'LOW_CONTRAST': 1}, 'two': {'DECODE_ERROR': 1, 'LOW_CONTRAST': 1}})
        self.assertEqual(result['source_review_progress'], str(progress.resolve()))
        self.assertEqual(result['source_review_rows'], 1)
        self.assertIsNone(result['sources'][0]['training_approved'])
        self.assertEqual(result['sources'][0]['review_required'], 'one\ntwo')
        self.assertEqual(result['training_approved'], 0)

    def test_source_flags_and_selected_paths(self):
        collection = 'overnight-images-batch2/bullingerdb'
        ledger = collection + '/bullingerdb-lines.tar.gz'
        extra = collection + '/other.zip'
        (self.root / 'source-review-progress.csv').write_text(
            'path,audited_unique_candidates,qa_pass,training_approved,inference_approved,'
            'library_training_approved,review_required\n'
            f'{ledger},2,1,False,False,false,"letters, pages"\n'
            'other,1,1,true,TRUE,pending,forms\n')
        self.assertEqual(inspect_library(self.root)['bullinger_paths'], [])
        (self.root / 'collection-review.csv').write_text(f'collection,qa_pass\n{collection},1\n')
        with closing(sqlite3.connect(self.database)) as db:
            db.executescript("""
                ALTER TABLE occurrences ADD COLUMN path TEXT;
                CREATE INDEX occurrence_path ON occurrences(path);
                CREATE INDEX candidate_n ON candidates(n);
            """)
            db.executemany('UPDATE occurrences SET collection=?, path=? WHERE n=?',
                           [(collection, ledger, 1), (collection, extra, 2),
                            (collection, ledger, 3), (collection, extra, 4)])
            db.commit()
        result = inspect_library(self.root)
        self.assertEqual(result['sources'][0], {
            'path': ledger, 'audited_unique_candidates': 2, 'qa_pass': 1, 'training_approved': False,
            'inference_approved': False, 'library_training_approved': False, 'review_required': 'letters, pages'})
        self.assertIsNone(result['sources'][1]['library_training_approved'])
        self.assertEqual(result['source_approval_counts'], {
            'training_approved': 1, 'inference_approved': 1, 'library_training_approved': 0})
        self.assertEqual(result['training_approved'], 0)
        self.assertEqual(result['bullinger_paths'], [
            {'path': extra, 'candidates': 2, 'qa_pass': 0, 'listed_in_source_review': False},
            {'path': ledger, 'candidates': 1, 'qa_pass': 1, 'listed_in_source_review': True}])

    def test_mismatched_locator(self):
        with closing(sqlite3.connect(self.database)) as db:
            db.execute("UPDATE qa SET n=3 WHERE sha='b'")
            db.commit()
        with self.assertRaisesRegex(ValueError, 'locators'):
            inspect_library(self.root)
