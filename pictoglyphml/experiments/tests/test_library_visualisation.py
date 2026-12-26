import csv
import hashlib
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from pictoglyphml.reporting import library_visualisation as viz


class LibraryVisualisationTest(unittest.TestCase):
    def tearDown(self): plt.close('all')

    def test_audit_counts(self):
        report={'status':'LIBRARY_COVERAGE_AUDIT','counts':{'hashed_image':5},'unique_hashed_images':3,'unique_hashed_images_with_indexed_vector':1,'collections':{'a':{'hashed_image':3,'matched_image_occurrences':1},'b':{'hashed_image':2}}}
        figs,totals,composition=viz.audit_details(report)
        self.assertEqual(totals['count'].tolist(),[5,3,2,1,2]); self.assertAlmostEqual(composition.hashed_share.sum(),1);self.assertIn('duplicates',figs)

    def test_queue_reads_committed_sample(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'queue.sqlite3'
            with sqlite3.connect(p) as db:
                db.execute('CREATE TABLE records (sha TEXT PRIMARY KEY, metadata TEXT NOT NULL, vector BLOB NOT NULL)')
                for i in range(12):
                    sha=hashlib.sha256(str(i).encode()).hexdigest(); row={'image_sha256':sha,'record_id':sha,'collection':'a' if i%2 else 'b','width':10+i,'height':20+i*i};v=np.ones(768,dtype='<f4')/np.sqrt(768);db.execute('INSERT INTO records VALUES (?,?,?)',(sha,json.dumps(row),v.astype('<f4').tobytes()))
            count,records,vectors=viz.queue_sample(p,limit=8)
            self.assertEqual(count,12); self.assertEqual(vectors.shape,(8,768));self.assertEqual(records.image_sha256.tolist(),sorted(records.image_sha256));figs,tables=viz.queue_figures(records,vectors);self.assertIn('dimensions',figs);self.assertEqual(len(tables['width_height_vif']),2)

    def test_duplicate_overlap_without_image_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'inventory.csv'; a='a'*64;b='b'*64;c='c'*64
            with p.open('w',newline='') as f:
                w=csv.writer(f);w.writerow(['collection','status','sha256']);w.writerows([('one','hashed_image',a),('one','hashed_image',a),('one','hashed_image',b),('two','hashed_image',a),('two','hashed_image',c),('two','reserved_image','')])
            within,shared=viz.duplicate_overlap(p,scratch=tmp,batch_size=2)
            self.assertEqual(within.occurrences.sum(),5);self.assertEqual(within.extra_occurrences.sum(),1);self.assertEqual(shared.shared_hashes.tolist(),[1]);self.assertIn('cross_collection_jaccard',viz.overlap_figures(within,shared))

if __name__=='__main__':unittest.main()
