"""Test bounded-memory inventory statistics and missing values."""
import sqlite3
import unittest
from pictoglyphml.experiments.full_inventory_analysis import dimension_groups
from pictoglyphml.experiments.inventory_common import source_counts

class InventoryTests(unittest.TestCase):
    def test_groups(self):
        with sqlite3.connect(':memory:') as db:
            db.execute('CREATE TABLE inventory_images(source,status,width,height,contrast,edge_energy)')
            db.executemany('INSERT INTO inventory_images VALUES (?,?,?,?,?,?)',[('a','VALID',8,16,2,1),('a','VALID',None,20,None,1),('a','REVIEW_REQUIRED',2,2,0,0)])
            self.assertEqual(source_counts(db),[('a',3,2,1,1)])
            hist={(f,b):n for f,b,n in dimension_groups(db)}
            self.assertEqual(hist['width','Missing'],1);self.assertEqual(hist['width','< 16'],1)
