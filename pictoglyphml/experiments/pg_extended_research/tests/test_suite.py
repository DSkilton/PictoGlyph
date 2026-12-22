from __future__ import annotations

import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from pictoglyphml.experiments.pg_extended_research.__main__ import main, parser
from pictoglyphml.experiments.pg_extended_research.common import sha, load_release, normalise, safe_image
from pictoglyphml.experiments.pg_extended_research.geometry import representatives, retrieval
from pictoglyphml.experiments.pg_extended_research.annotation import evaluate_candidates, review_labels

class Suite(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)
        self.release=self.root/'release'
        self.release.mkdir()
        self.manifest=self.release/'manifest.csv'
        self.rows=[]
        rng=np.random.default_rng(17)
        self.x=[]
        for i in range(43):
            partition='train' if i<30 else ('validation' if i<42 else 'test')
            label=str(i%3)
            self.rows.append(dict(id=str(i),image_path=f'{i}.png',sha256=hashlib.sha256(str(i).encode()).hexdigest(),label=label,group=f'g{i}',partition=partition,training_approved='true',script='example',collection='synthetic'))
            v=rng.normal(0,.08,8);v[int(label)]+=1;self.x.append(v)
        self.write_manifest()
        self.vec=self.root/'cache.npz'
        np.savez(self.vec,ids=np.array([r['id'] for r in self.rows[:-1]]),vectors=np.array(self.x[:-1]))
    def tearDown(self):
        self.tmp.cleanup()
    def write_manifest(self):
        with self.manifest.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(self.rows[0]));w.writeheader();w.writerows(self.rows)
    def base(self,name):
        return ['--manifest',str(self.manifest),'--release-sha256',sha(self.manifest),'--output',str(self.root/name),'--cpu-threads','1']
    def cached(self,name):
        return self.base(name)+['--vectors',str(self.vec),'--vectors-sha256',sha(self.vec),'--profile','synthetic-fixture','--max-train','30','--max-validation','12']
    def read(self,p):
        return json.loads((self.root/p).read_text())
    def test_release_guards(self):
        self.assertEqual(len(load_release(self.manifest,sha(self.manifest))),43)
        with self.assertRaises(ValueError): load_release(self.manifest,'0'*64)
        self.rows[-1]['group']=self.rows[0]['group'];self.write_manifest()
        with self.assertRaisesRegex(ValueError,'Group leakage'): load_release(self.manifest,sha(self.manifest))
        self.rows[-1]['group']='new';self.rows[0]['training_approved']='false';self.write_manifest()
        with self.assertRaisesRegex(ValueError,'Unapproved'): load_release(self.manifest,sha(self.manifest))
    def test_duplicate_guard(self):
        self.rows[1]['sha256']=self.rows[0]['sha256'];self.write_manifest()
        with self.assertRaisesRegex(ValueError,'Duplicate'): load_release(self.manifest,sha(self.manifest))
    def test_path_and_checksum(self):
        p=self.root/'0.png';p.write_bytes(b'0')
        self.assertEqual(safe_image(self.root,self.rows[0]),p)
        p.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'mismatch'): safe_image(self.root,self.rows[0])
    def test_reserved_cache(self):
        np.savez(self.vec,ids=np.array([r['id'] for r in self.rows]),vectors=np.array(self.x))
        with self.assertRaisesRegex(ValueError,'Reserved test'): main(['compress',*self.cached('bad')])
    def test_geometry(self):
        main(['geometry',*self.cached('geometry'),'--dimensions','4,2','--clusters','3','--eps','.3','--dbscan-max','35','--silhouette-max','35','--cluster-methods','kmeans','full-kmeans','dbscan'])
        self.assertEqual(len(self.read('geometry/projection_metrics.json')['results']),7)
        self.assertEqual(len(self.read('geometry/cluster_metrics.json')),3)
        self.assertTrue((self.root/'geometry/kmeans-3/silhouette.png').exists())
        self.assertEqual(self.read('geometry/projection_metrics.json')['results'][0]['top1'],1.)
    def test_compression(self):
        main(['compress',*self.cached('compression')])
        rows=self.read('compression/compression_metrics.json')
        self.assertLess(rows[2]['raw_vector_bytes'],rows[0]['raw_vector_bytes'])
    def test_npy(self):
        np.save(self.root/'cache.npy',np.array(self.x[:-1]))
        index=self.root/'index.csv'
        with index.open('w') as f:
            f.write('id\n'+'\n'.join(r['id'] for r in self.rows[:-1])+'\n')
        main(['compress',*self.base('npy'),'--vectors',str(self.root/'cache.npy'),'--vectors-sha256',sha(self.root/'cache.npy'),'--profile','fixture','--vector-index',str(index),'--vector-index-sha256',sha(index),'--cache-key','id'])
        self.assertEqual(self.read('npy/cohort.json')['eligible_matched'],42)
    def test_probe(self):
        main(['probe',*self.cached('probe'),'--regularisation','1'])
        self.assertEqual(self.read('probe/probe_metrics.json')['linear_probe'][0]['supported'],12)
    def test_visualise(self):
        main(['visualise',*self.cached('viz'),'--visual-max','30'])
        self.assertTrue((self.root/'viz/pca.png').exists())
        self.assertTrue((self.root/'viz/tsne.png').exists())
    def test_representatives_and_abstain(self):
        z=normalise(np.array([[1,0],[1,1],[0,1],[-1,1]]))
        r=representatives(z,np.array([0,0,1,1]),1)
        self.assertEqual(len(r),2);self.assertEqual(len({i for i,_,_ in r}),2)
        _,_,accepted,_=evaluate_candidates([{'label':'A'},{'label':'B'}],['A','B'],np.array([[0.,0.],[.1,.9]]),.0)
        self.assertEqual(accepted.tolist(),[False,True])
    def test_propagate(self):
        main(['propagate',*self.cached('prop'),'--simulated-review','--review-budget','9','--neighbours','5'])
        self.assertTrue(len(self.read('prop/label_propagation_metrics.json'))>=2)
    def test_review_checksum_and_candidate_flags(self):
        p=self.root/'reviews.csv'
        with p.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['id','sha256','decision','reviewed_label','reviewer','evidence']);w.writeheader()
            for r in self.rows[:6]: w.writerow(dict(id=r['id'],sha256=r['sha256'],decision='confirmed',reviewed_label=r['label'],reviewer='fixture',evidence='simulated test evidence'))
        with self.assertRaises(ValueError): review_labels(self.rows[:30],p,'0'*64)
        main(['propagate',*self.cached('review'),'--reviews',str(p),'--reviews-sha256',sha(p),'--neighbours','5'])
        with (self.root/'review/reviewed-spreading/candidate_assertions.csv').open() as f:
            self.assertTrue(all(x['training_approved']=='False' for x in csv.DictReader(f)))
    def test_plan_only(self):
        main(['matrix',*self.base('plan'),'--image-root',str(self.root),'--seeds','17','--include-pretraining','--include-gan','--include-pruning'])
        entries=self.read('plan/plan.json')['runs']
        self.assertEqual(len(entries),17)
        self.assertEqual(len([r for r in entries if '--allow-synthetic' in r['argv']]),1)
        self.assertEqual(self.read('plan/status.json')['status'],'PLANNED')
        self.assertFalse((self.root/'plan'/entries[0]['name']).exists())
    def test_no_overwrite(self):
        with self.assertRaisesRegex(ValueError,'outside the release'):
            main(['matrix',*self.base('release/new'),'--image-root',str(self.root)])
    def test_missing_positive_counted(self):
        v=normalise(np.array([[1,0],[0,1]]))
        d=retrieval(v,v,[{'label':'A'},{'label':'B'}],[{'label':'A'},{'label':'Z'}])
        self.assertEqual(d['supported'],1);self.assertEqual(d['top1'],.5)

if __name__=='__main__':
    unittest.main()
