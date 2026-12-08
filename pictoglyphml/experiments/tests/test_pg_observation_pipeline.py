import argparse
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from pictoglyphml.experiments import pg_observations as o
from pictoglyphml.experiments import pg_observation_embeddings as e
from pictoglyphml.experiments import pg_observation_features as f
from pictoglyphml.experiments import pg_observation_learning as l
from pictoglyphml.experiments import pg_observation_views as v
from pictoglyphml.experiments import pg_research_common as c


def fixture(root):
    rows=[];groups=[];relevance=[]
    for i in range(8):
        image=root/f'page{i}.png';im=Image.new('RGB',(20,20),(i*25,10,50));im.save(image)
        part='reference' if i<4 else 'validation' if i<6 else 'test'
        base=dict(dataset='MEH',annotation_sha256='a'*64,record_index=str(i),line_index='0',image_path=str(image),image_sha256=c.sha(image),width='20',height='20',orientation='1',split_group=f'page{i}',status='SOURCE_PROVIDED_UNVERIFIED')
        rows.append(dict(base,level='line'))
        for j in range(2):
            rows.append(dict(base,level='sign',sign_index=str(j),x1=str(j*10),y1='0',x2=str(j*10+8),y2='10',gardiner=f'G{j}'))
        groups.append(dict(base,observation_id=f'obs{i}',artefact_id=f'artefact{i}',inscription_id=f'inscription{i}',partition=part,reviewer='synthetic reviewer',review_evidence='synthetic review',boxes_reviewed='YES',metadata_json=json.dumps({'material':{'value':['stone','wood'][i%2],'source':'synthetic catalogue','status':'VERIFIED'},'date_from':{'value':-1000+i*10,'source':'synthetic catalogue','status':'VERIFIED'}})))
        if part!='test':relevance.append(dict(observation_id=f'obs{i}',parallel_group=f'group{i%2}',reviewer='synthetic reviewer',evidence='synthetic parallel'))
    return rows,groups,relevance


def csv_file(path,rows):
    fields=sorted({k for r in rows for k in r})
    with path.open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=fields);w.writeheader();w.writerows(rows)


def fake_encoder(images):
    return np.asarray([[1.,np.asarray(im).mean()/100.,np.asarray(im)[0,0,0]/100.,.5] for im in images],np.float32)


class ObservationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);self.rows,self.groups,self.rel=fixture(self.root)
        self.obs=o.build(self.rows,self.groups)

    def tearDown(self):self.tmp.cleanup()

    def test_provisional_not_approved(self):
        obs=o.build(self.rows);self.assertEqual(len(obs),8);self.assertEqual(len(obs[0]['occurrences']),2);self.assertIsNone(obs[0]['artefact_id']);self.assertEqual(obs[0]['partition'],'unassigned');self.assertEqual(obs[0]['occurrences'][0]['catalogue_code'],'Gardiner:G0')
        with self.assertRaises(ValueError):l.validate_relevance(obs,self.rel)

    def test_leakage(self):
        self.groups[4]['artefact_id']=self.groups[0]['artefact_id']
        with self.assertRaisesRegex(ValueError,'cross-partition artefact'):o.build(self.rows,self.groups)

    def test_invalid_box_and_unknown(self):
        self.rows[1]['x2']='999';obs=o.build(self.rows);self.assertEqual(sum(x['geometry_eligible'] for x in obs),7)
        with self.assertRaisesRegex(ValueError,'invalid box'):o.build(self.rows,self.groups)

    def test_metadata_scope_and_noise(self):
        m={'material':{'value':'stone','source':'catalogue','status':'VERIFIED'},'database_id':{'value':'noise','status':'VERIFIED','source':'db'},'region':{'value':'Thebes','source':'AI','status':'MODEL_SUGGESTED'}}
        encoder=f.MetadataEncoder([m]);self.assertEqual(encoder.vocab['material'],['stone']);self.assertEqual(encoder.vocab['region'],[]);self.assertNotIn('database_id',encoder.vocab)
        self.assertEqual(encoder.transform({'material':{'value':'other','status':'VERIFIED'}}).tolist(),[0.,0.])

    def test_relevance_and_unsupported(self):
        self.assertEqual(len(l.validate_relevance(e.eligible(self.obs),self.rel)),6)
        with self.assertRaises(ValueError):l.validate_relevance(e.eligible(self.obs),self.rel[:-1])
        metrics=l.ranking(np.array([[1.,0.],[0.,1.]]),['a','b'],['a','c']);self.assertEqual(metrics['unsupported'],1);self.assertEqual(metrics['top_1'],.5)

    def test_padding_and_permutation(self):
        model=l.ObservationEncoder(4,5,2,2,'joint',True).eval();x=torch.randn(1,3,4);m=torch.randn(1,3,5);s=torch.randn(1,2);mask=torch.tensor([[True,True,False]])
        z=model(x,m,s,mask)[0];order=[1,2,0];self.assertTrue(torch.allclose(z,model(x[:,order],m[:,order],s,mask[:,order])[0],atol=1e-6))
        x[:,2]=999;self.assertTrue(torch.allclose(z,model(x,m,s,mask)[0],atol=1e-6))

    def test_metadata_coverage(self):
        report=o.audit(self.rows,self.obs);self.assertEqual(report['observation_metadata_coverage']['material']['VERIFIED'],8);self.assertEqual(report['observation_metadata_coverage']['trade_routes']['NOT_RECORDED'],8)

    def test_end_to_end_cpu(self):
        manifest=self.root/'source.csv';groups=self.root/'groups.csv';rel=self.root/'rel.csv';export=self.root/'export';emb=self.root/'emb';views=self.root/'views';runs=self.root/'runs'
        csv_file(manifest,self.rows);csv_file(groups,self.groups);csv_file(rel,self.rel)
        with patch.object(sys,'argv',['pg_observations','--manifest',str(manifest),'--groups',str(groups),'--output',str(export)]):o.main()
        obs,m=o.load_export(export);emb.mkdir();count=e.encode(obs,fake_encoder,emb,3,self.root);self.assertEqual(count,12)
        c.write_json(emb/'embedding_profile.json',{'observations_sha256':m['observations_sha256'],'vectors_sha256':c.sha(emb/'sign_vectors.npz'),'evidence_sha256':c.sha(emb/'crop_evidence.jsonl'),'model':'synthetic','revision':'test'})
        self.assertEqual(len(e.load(emb,export)[0]),6)
        with patch.object(sys,'argv',['pg_observation_views','--observations',str(export),'--embeddings',str(emb),'--output',str(views),'--limit','6']):v.main()
        self.assertTrue((views/'observation_combined.html').is_file());self.assertTrue((views/'observation_sign_visual.html').is_file())
        with patch.object(sys,'argv',['pg_observation_learning','--observations',str(export),'--embeddings',str(emb),'--relevance',str(rel),'--output',str(runs),'--device','cpu','--epochs','2','--patience','1','--seeds','17','--batch-size','2','--no-tensorboard','--attention','--ablation']):l.main()
        self.assertTrue((runs/'seed-17'/'joint_mean'/'best.pt').is_file());self.assertTrue((runs/'seed-17'/'joint_mean'/'latest.pt').is_file());self.assertEqual(len(json.loads((runs/'summary.json').read_text())['aggregate']),7)
        with (emb/'crop_evidence.jsonl').open('a') as stream:stream.write('\n')
        with self.assertRaisesRegex(ValueError,'profile'):e.load(emb,export)

if __name__=='__main__':unittest.main()
