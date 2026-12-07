"""Test that duplicate copies and cross-source overlap are distinct counts."""
import sqlite3
import unittest
from pictoglyphml.experiments.cross_dataset_duplicates import overlaps

class DuplicateTests(unittest.TestCase):
    def test_overlap(self):
        with sqlite3.connect(':memory:') as db:
            db.execute('CREATE TABLE inventory_images(source,status,sha256)')
            db.executemany('INSERT INTO inventory_images VALUES (?,?,?)',[('a','VALID','a'*64),('a','VALID','a'*64),('b','VALID','a'*64),('b','VALID','b'*64),('c','REVIEW_REQUIRED','a'*64)])
            total,sizes,pairs,within=overlaps(db)
            self.assertEqual(total['additional_copies'],2);self.assertEqual(total['cross_source_groups'],1);self.assertEqual(total['distinct_hashes'],2)
            self.assertEqual(pairs[('a','b')],1);self.assertEqual(within['a'],1);self.assertEqual(sizes[3],1)
