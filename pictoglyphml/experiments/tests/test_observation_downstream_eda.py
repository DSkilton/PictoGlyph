import csv
import tempfile
import unittest
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import torch
from pictoglyphml.experiments import observation_downstream as d
from pictoglyphml.analysis import observation_eda as e


def fixture():
    rows=[]; cohort=[]
    for i in range(12):
        cls=i%2; part='reference' if i<8 else 'validation'; vec=np.eye(4)[cls]+.04*np.eye(4)[2+i%2]
        rows.append({'id':i,'revision':1,'source_sha256':f'{i+1:064x}','crop_sha256':f'{i+101:064x}','vector':vec.tolist(),'source_id':'synthetic','metadata_assertions':[{'field':'style','value':f'style-{cls}','scope':'OBSERVATION','status':'VERIFIED'},{'field':'gardiner_label','value':str(cls),'scope':'OBSERVATION','status':'VERIFIED'}]})
        cohort.append({'observation_id':str(i),'revision':'1','partition':part,'group':f'doc-{i//2}','label':str(cls),'reviewer':'synthetic','evidence':'synthetic fixture'})
    return {'profile_key':'synthetic','records':rows},cohort


class Tests(unittest.TestCase):
    def setUp(self): torch.set_num_threads(1)
    def tearDown(self): plt.close('all')
    def test_existing_model_all_arms(self):
        s,c=fixture(); aug={'vectors':[s['records'][0]['vector']],'parent_crop_sha256':[s['records'][0]['crop_sha256']]}
        with tempfile.TemporaryDirectory() as tmp:
            r=d.run(s,c,Path(tmp)/'run',seeds=(17,),epochs=2,batch=4,dimension=8,counts=(1,3),augmented=aug)
            self.assertEqual(len(r['runs']),3); self.assertEqual(r['reference'],8); self.assertEqual(len(list((Path(tmp)/'run').glob('*.pt'))),3)
            self.assertEqual(r['runs'][0]['history'][0]['augmented_parents'],1); self.assertTrue(all(0<=a['metrics']['3']['mrr']<=1 for a in r['runs']))
            self.assertEqual(len(e.learning_figures(r)),2)
    def test_group_leakage(self):
        s,c=fixture(); c[-1]['group']=c[0]['group']; self.assertRaises(ValueError,d.prepare,s,c)
    def test_hash_leakage(self):
        s,c=fixture(); s['records'][-1]['source_sha256']=s['records'][0]['source_sha256']; self.assertRaises(ValueError,d.prepare,s,c)
    def test_reference_vocabulary_and_identity(self):
        s,c=fixture(); s['records'][-1]['metadata_assertions'][0]['value']='unseen'; *_,v=d.prepare(s,c); self.assertNotIn(('style','unseen'),v); self.assertTrue(all(k=='style' for k,_ in v))
    def test_validation_augmentation_rejected(self):
        s,c=fixture(); aug={'vectors':[s['records'][-1]['vector']],'parent_crop_sha256':[s['records'][-1]['crop_sha256']]}
        with tempfile.TemporaryDirectory() as tmp: self.assertRaises(ValueError,d.run,s,c,Path(tmp)/'run',augmented=aug)
    def test_split_figures(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'split.csv'; p.write_text('benchmark_status,partition,gardiner_label,document_component\nELIGIBLE,reference,A,doc1\nELIGIBLE,reference,A,doc2\nELIGIBLE,validation,A,doc3\nELIGIBLE,reference,B,doc1\n')
            self.assertEqual(len(e.split_figures(p)),7)
    def test_audit_and_metadata_figures(self):
        s,_=fixture(); self.assertEqual(len(e.observation_figures(s)),2); self.assertEqual(len(e.audit_figures({'status':'LIBRARY_COVERAGE_AUDIT','collections':{'x':{'hashed_image':4}},'counts':{'hashed_image':4},'unique_hashed_images':4,'unique_hashed_images_with_indexed_vector':2})),3)
    def test_geometry(self):
        x=np.random.default_rng(1).normal(size=(8,4)); self.assertEqual(set(e.geometry_figures(x,['A']*4+['B']*4)),{'pca','pca_variance'})

if __name__=='__main__': unittest.main()
