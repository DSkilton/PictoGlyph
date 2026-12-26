import unittest
import numpy as np
import torch
from pictoglyphml.experiments.optimizer_comparison import run
from pictoglyphml.experiments.paired_context_evaluation import evaluate, value

class TestFramework(unittest.TestCase):
    def test_all_optimizer_arms(self):
        torch.set_num_threads(1)
        x=np.array([[1.,0.],[0.,1.],[1.,.1],[.1,1.]])
        result=run(x,['a','b','a','b'],['g1','g1','g2','g2'],['reference']*2+['validation']*2,seeds=(17,),epochs=2,hidden=4,grids={k:[.01] for k in ('adam','adamw','sgd','momentum','rmsprop')})
        self.assertEqual(len(result['runs']),5)
        self.assertEqual(result['status'],'DEVELOPMENT_ONLY')
    def test_group_leakage(self):
        with self.assertRaisesRegex(ValueError,'Group leakage'): run(np.eye(4),['a','b','a','b'],['same']*4,['reference']*2+['validation']*2,epochs=1)
    def test_conflicting_metadata(self):
        a={'field':'style','status':'VERIFIED','scope':'OBSERVATION'}
        self.assertIsNone(value({'metadata_assertions':[dict(a,value='a'),dict(a,value='b')]},'style'))
    def test_paired_four_arms(self):
        rows=[]
        for i in range(4):
            attrs={'gardiner_label':str(i%2),'document_component':str(i//2),'style':str(i%2)}
            rows.append({'id':i,'crop_sha256':str(i),'source_sha256':str(i),'source_id':'exploratory-mmm-egyptian-reference','metadata_assertions':[{'field':k,'value':v,'status':'VERIFIED','scope':'OBSERVATION'} for k,v in attrs.items()]})
        x=np.zeros((4,768)); x[np.arange(4),np.arange(4)%2]=1
        report=evaluate(rows,x,x)
        self.assertEqual(report['paired_queries'],4); self.assertEqual(report['paired']['fused']['top1'],1)
        self.assertEqual(set(report['paired']),{'original','crop','metadata','fused'})
    def test_missing_context(self):
        rows=[{'id':i,'source_sha256':str(i),'crop_sha256':str(i),'source_id':'other','metadata_assertions':[]} for i in range(4)]
        x=np.eye(4,768); self.assertEqual(evaluate(rows,x,x)['status'],'BLOCKED_NO_GROUPED_COHORT')

if __name__=='__main__': unittest.main()
