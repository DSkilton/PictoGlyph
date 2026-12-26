import csv,json,tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from pictoglyphml.experiments import research_story as s, story_job as job, story_holdout as holdout, observation_downstream as d, story_acquisition as acq, register_story_queue as registry
from pictoglyphml.analysis import observation_eda as eda

class StoryTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1)
    def fixture(self):
        rows=[];cohort=[]
        for i in range(60):
            label=i%2;rows.append({'id':i+1,'revision':2,'source_sha256':f'{1+i//2:064x}','crop_sha256':f'{i+101:064x}','vector':(np.eye(4)[label]+.03*np.eye(4)[2+i%2]).tolist(),'metadata_assertions':[{'field':'style','value':str(label),'scope':'OBSERVATION','status':'VERIFIED'}]});cohort.append({'observation_id':str(i+1),'revision':'2','group':f'global-doc-{i//2}','label':f'script:{label}','reviewer':'synthetic','evidence':'fixture'})
        return {'profile_key':'synthetic','records':rows},cohort
    def freeze(self,root):
        data,cohort=self.fixture();s.dump(root/'snapshot.json',data);s.write_csv(root/'reviewed.csv',cohort);s.dump(root/'approval.json',{'training_approved':True,'groups_reviewed':True,'reserved_mmm_excluded':True,'reviewer':'fixture','evidence':'synthetic','snapshot_sha256':s.sha(root/'snapshot.json'),'reviewed_sha256':s.sha(root/'reviewed.csv')});return s.freeze(root/'snapshot.json',root/'reviewed.csv',root/'approval.json',root/'split')
    def test_grouped_split(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);report=self.freeze(root);self.assertEqual(sum(report['counts'].values()),60);self.assertTrue(all(abs(report['actual'][p]-q)<=.08 for p,q in zip(('reference','validation','test'),(.8,.1,.1))));
            with (root/'split/split.csv').open() as f: rows=list(csv.DictReader(f))
            self.assertEqual(len({(r['group'],r['partition']) for r in rows}),len({r['group'] for r in rows}));self.assertEqual(s.verify_bundle(root/'split'),report)
            with (root/'split/development.csv').open('a') as f:f.write('tampered')
            self.assertRaises(ValueError,s.verify_bundle,root/'split')
    def test_job_excludes_test_and_holdout(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);self.freeze(root);job.build(root/'split',root/'job','direct_fusion','cpu',2);self.assertFalse((root/'job/test.json').exists());self.assertFalse((root/'job/test.csv').exists());
            with (root/'job/development.csv').open() as f:cohort=list(csv.DictReader(f))
            data=s.read(root/'job/development.json');r=d.run(data,cohort,root/'run',seeds=(17,),epochs=2,batch=8,dimension=8,counts=(1,3),arms=('direct_fusion','learned_fused'))
            r.update(snapshot_sha256=s.sha(root/'job/development.json'),cohort_sha256=s.sha(root/'job/development.csv'));s.dump(root/'run/summary.json',r);winner=holdout.select(root/'split',[root/'run'],root/'selection.json');self.assertIn(winner['arm'],('direct_fusion','learned_fused'))
            s.dump(root/'test-approval.json',{'test_approved':True,'selection_sha256':s.sha(root/'selection.json'),'test_sha256':s.sha(root/'split/test.json'),'reviewer':'fixture','evidence':'synthetic'});result=holdout.evaluate_test(root/'split',root/'selection.json',root/'test-approval.json',root/'test-run','cpu');self.assertEqual(result['status'],'INDEPENDENT_TEST_EVALUATION');self.assertGreater(result['results'][0]['learned']['queries'],0)
    def test_acquisition_read_only(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t); (root/'exists').write_text('bytes'); plan=[{'id':'a','expected':'exists','downloader':'primary'},{'id':'b','expected':'absent','downloader':'additional'}];result=acq.acquire(plan,root,root);self.assertEqual([r['status'] for r in result],['PRESENT_UNVERIFIED','MISSING']);self.assertRaises(ValueError,acq.acquire,plan,root,root,True)
    def test_metadata_tables(self):
        data,_=self.fixture(); figs,tables=eda.metadata_relationships(data);self.assertEqual(tables['pairwise_support'].loc['style','style'],60);self.assertIn('metadata_joint_coverage',figs)
    def test_registry_idempotent(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'registry.py';p.write_text('REGISTRY = {\n}\n');self.assertTrue(registry.register(p));self.assertFalse(registry.register(p))
if __name__=='__main__':unittest.main()
