import csv
import hashlib
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from pictoglyphml.experiments import pg_research_common as c
from pictoglyphml.experiments import pg_symbol_sets as sets
from pictoglyphml.experiments import pg_curriculum as curr
from pictoglyphml.experiments import pg_continual as cont
from pictoglyphml.experiments import pg_experts as ex


def synthetic(root):
    rows, vectors = [], []
    rng = np.random.default_rng(5)
    for part, docs in [('reference',6),('validation',3),('test',2)]:
        for d in range(docs):
            for cls in range(4):
                h = hashlib.sha256(f'{part}-{d}-{cls}'.encode()).hexdigest()
                doc = f'{part}-{d}'
                rows.append(dict(sha256=h,source_document=doc,document_component=doc,partition=part,benchmark_status='ELIGIBLE',gardiner_label=f'D{cls}',style=['ABD','BIO','DEN'][d%3]))
                v = np.eye(8,dtype=np.float32)[cls]+rng.normal(0,.1,8).astype(np.float32)
                vectors.append((h,'rgb',8,v.tobytes()))
    with (root/'split.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    profile={'split_sha256':c.sha(root/'split.csv'),'model':'synthetic','revision':'test'}
    key=hashlib.sha256(json.dumps(profile,sort_keys=True).encode()).hexdigest()
    (root/'embedding_profile.json').write_text(json.dumps(dict(profile,profile_sha256=key)))
    with sqlite3.connect(root/'embeddings.sqlite3') as conn:
        conn.execute('CREATE TABLE vectors(profile TEXT,checksum TEXT,variant TEXT,dimension INTEGER,vector BLOB)')
        conn.executemany('INSERT INTO vectors VALUES (?,?,?,?,?)',[(key,*x) for x in vectors])
    return rows,vectors


class ResearchTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.root=Path(self.tmp.name)
        self.rows,self.vectors=synthetic(self.root)
        self.data=c.load(SimpleNamespace(cache=self.root,dataset=None,device='cpu'))

    def tearDown(self): self.tmp.cleanup()

    def test_partitions_and_reference_vocab(self):
        self.assertEqual(self.data.n,24); self.assertEqual(len(self.data.rows),36)
        self.assertFalse(any(r['partition']=='test' for r in self.data.rows))
        self.assertEqual(self.data.info['metadata_vocabulary']['style'],['ABD','BIO','DEN'])

    def test_leakage_rejected(self):
        rows=[dict(r) for r in self.rows]; rows[-1]['document_component']=rows[0]['document_component']
        with self.assertRaisesRegex(ValueError,'Cross-partition'): c.audit_rows(rows)

    def test_cache_tampering_rejected(self):
        with (self.root/'split.csv').open('a') as f: f.write('\n')
        with self.assertRaisesRegex(ValueError,'hash mismatch'): c.mmm_source(self.root)

    def test_episode_disjoint(self):
        groups=sets.make_groups(self.data);rng=np.random.default_rng(2)
        for _ in range(10):
            s,q,sy,qy,k=sets.episode(groups,rng,4,2,2)
            self.assertFalse({self.data.rows[i]['document_component'] for i in s}&{self.data.rows[i]['document_component'] for i in q})
            self.assertEqual(set(sy),set(qy))

    def test_attention_permutation_invariance(self):
        model=sets.SetEncoder(11,True);z=torch.nn.functional.normalize(torch.randn(8,128),dim=1);y=torch.tensor([0,1,1,2,0,2,1,0]);idx=torch.randperm(8)
        torch.testing.assert_close(model.pool(z,y,3),model.pool(z[idx],y[idx],3))

    def test_curriculum_matched_pool_sizes(self):
        d=curr.difficulty(self.data)
        a=curr.schedule(self.data,d,17,'easy_to_hard',3);b=curr.schedule(self.data,d,17,'random_progressive',3)
        self.assertEqual(list(map(len,a)),list(map(len,b)))
        self.assertEqual(len(a[-1]),self.data.n)
        self.assertTrue(set(a[0])<=set(a[1])<=set(a[2]))

    def test_replay_bounded_and_reference_only(self):
        ids=np.arange(self.data.n);buf=cont.memory(self.data,ids,7,np.random.default_rng(1))
        self.assertEqual(len(buf),7);self.assertEqual(len(set(buf)),7);self.assertTrue(set(buf)<=set(ids))
        self.assertEqual(len(np.unique(self.data.y[buf].numpy())),4)

    def test_expert_gates(self):
        model=ex.ExpertEncoder(11,4,3);z,logits,gates=model(torch.randn(5,11));torch.testing.assert_close(gates.sum(1),torch.ones(5));self.assertEqual(z.shape,(5,128))

    def test_unsupported_metrics(self):
        m=c.metrics(torch.tensor([[1.,0.],[0.,1.]]),torch.tensor([4,-1]),[4,5],['a','missing']);self.assertEqual(m['unsupported'],1);self.assertEqual(m['mrr'],0.5)

    def test_external_contract(self):
        rows=[dict(r,script='Latin' if int(r['gardiner_label'][1:])<2 else 'Coptic',symbol_code=r['gardiner_label'],metadata_status='VERIFIED') for r in self.rows]
        rows[0]['metadata_status']='UNVERIFIED'; rows[0]['material']='stone'
        path=self.root/'manifest.csv'; fields=sorted({k for r in rows for k in r})
        with path.open('w') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
        vec=self.root/'vectors.npz'; chosen=[(r,v) for r,v in zip(rows,self.vectors) if r['partition']!='test']
        np.savez(vec,sha256=np.array([r['sha256'] for r,v in chosen]),vectors=np.stack([np.frombuffer(v[-1],dtype='<f4') for r,v in chosen]))
        spec=self.root/'dataset.json';spec.write_text(json.dumps({'manifest':'manifest.csv','vectors':'vectors.npz','manifest_sha256':c.sha(path),'vectors_sha256':c.sha(vec),'model':'synthetic','revision':'test','preprocessing':'synthetic'}))
        data=c.load(SimpleNamespace(cache=None,dataset=spec,device='cpu')); names,_=cont.domains(data,SimpleNamespace(domain='script',order=['Latin','Coptic']))
        self.assertEqual(names,['Latin','Coptic']); self.assertNotIn('material',data.info['metadata_vocabulary'])


if __name__=='__main__': unittest.main()
