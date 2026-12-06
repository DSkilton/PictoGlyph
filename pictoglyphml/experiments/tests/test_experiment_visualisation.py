"""Check export, provenance and fitted-model attribution."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pictoglyphml.experiments import experiment_visualisation as visual
from pictoglyphml.experiments import training_visualisation as training
from pictoglyphml.experiments import model_explanation as explanation
from pictoglyphml.experiments import experiment_queue as queue
from pictoglyphml.experiments import experiment_worker as worker


class VisualisationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root/'source'
        self.source.mkdir()
        self.output = self.root/'figures'
        path = self.source/'partition_summary.csv'
        path.write_text('partition,image_hashes,lines,signs,stage_1,stage_2,stage_3,stage_4\ntrain,2,4,8,1,1,1,1\nvalidation,1,1,2,1,0,0,0\ntest,1,1,2,0,1,0,0\n')
        self.summary = {'version':'1.0.0','experiment':'E06a','trainingDataApproved':False,'databaseImportApproved':False,'output_hashes':{path.name:visual.digest(path.read_bytes())}}
        self.write_summary()

    def write_summary(self):
        (self.source/'summary.json').write_text(json.dumps(self.summary))

    def test_export_preserves_source(self):
        before = {p.name:p.read_bytes() for p in self.source.iterdir()}
        manifest = visual.run(self.source,self.output)
        self.assertEqual(len(manifest['figures']),2)
        self.assertEqual(before,{p.name:p.read_bytes() for p in self.source.iterdir()})
        for name, digest in manifest['output_hashes'].items():
            self.assertEqual(visual.digest((self.output/name).read_bytes()),digest)
        self.assertTrue((self.output/'partition_stages.png').read_bytes().startswith(b'\x89PNG'))
        self.assertIn('Plotly.newPlot',(self.output/'index.html').read_text())
        self.assertIn('<svg',(self.output/'partition_stages.svg').read_text())
        self.assertFalse(manifest['trainingDataApproved'])

    def test_reject_changed_source(self):
        (self.source/'partition_summary.csv').write_text('changed')
        with self.assertRaisesRegex(ValueError,'checksum'):
            visual.run(self.source,self.output)
        self.assertFalse(self.output.exists())

    def test_reject_unsafe_output(self):
        for output in (self.source,self.source/'child',self.root):
            with self.assertRaises(ValueError):
                visual.run(self.source,output)
        self.output.mkdir()
        with self.assertRaises(ValueError):
            visual.run(self.source,self.output)

    def test_reject_approval_and_path_escape(self):
        self.summary['trainingDataApproved']=True
        self.write_summary()
        with self.assertRaises(ValueError):
            visual.run(self.source,self.output)
        self.summary['trainingDataApproved']=False
        self.summary['output_hashes']['../other']='x'
        self.write_summary()
        with self.assertRaises(ValueError):
            visual.run(self.source,self.output)

    def test_queue_export(self):
        store = queue.ExperimentQueue(self.root/'state')
        job = store.submit('visualise-results',{'source':self.source})
        worker.run(store,once=True)
        record = store.get(job['id'])
        self.assertEqual(record['status'],'SUCCEEDED',record['error'])
        self.assertTrue((Path(job['directory'])/'results/index.html').is_file())

    def test_missing_source_rejected(self):
        store=queue.ExperimentQueue(self.root/'state')
        with self.assertRaises(ValueError):
            store.submit('visualise-results')

    def test_training_history(self):
        (self.source/'history.csv').write_text('timestamp,event,step,metric,value\nnow,epoch_end,1,train_loss,1\nnow,epoch_end,1,val_loss,2\nnow,epoch_end,2,train_loss,0.5\nnow,epoch_end,2,val_loss,1.5\n')
        summary=training.run(self.source,self.output)
        self.assertEqual(len(summary['figures']),1)
        self.assertTrue((self.output/'index.html').is_file())

    def test_shap_validation(self):
        with self.assertRaises(ValueError):
            explanation.explain_tabular(lambda x:x[:,0],[[0]],[[1]],['x'],self.output,model_sha256='bad',prediction_name='score')

    def test_shap_known_linear_model(self):
        background=np.array([[0.,0.],[1.,1.]])
        evaluation=np.array([[2.,3.],[3.,2.]])
        result=explanation.explain_tabular(lambda x:2*x[:,0]+3*x[:,1],background,evaluation,['x','y'],self.output,model_sha256=hashlib.sha256(b'synthetic linear test').hexdigest(),prediction_name='synthetic score',permutations=2)
        with np.load(self.output/'attributions.npz') as data:
            np.testing.assert_allclose(data['values'],[[3.,7.5],[5.,4.5]],atol=1e-6)
        self.assertLess(result['max_additivity_residual'],1e-6)
        self.assertEqual(len(result['figures']),3)


if __name__=='__main__':
    unittest.main()
