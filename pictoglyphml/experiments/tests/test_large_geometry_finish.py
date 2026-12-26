import json,sqlite3,tempfile,unittest,csv
from pathlib import Path
import numpy as np
import torch
from pictoglyphml.analysis import large_geometry as geometry
from pictoglyphml.reporting import geometry_viewer as viewer
from pictoglyphml.experiments import story_finish as finish, observation_downstream as downstream, validation_explain as explain, research_story as story
from pictoglyphml.experiments.tests.test_research_story import StoryTests

class CompletionTests(unittest.TestCase):
    def test_geometry_view(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p=root/'queue.sqlite3';rng=np.random.default_rng(12);vectors=rng.normal(size=(60,768)).astype('<f4')
            with sqlite3.connect(p) as db:
                db.execute('CREATE TABLE config (id INTEGER PRIMARY KEY,value TEXT)');db.execute('INSERT INTO config VALUES (1,?)',(json.dumps({'profile':'fixture'}),));db.execute('CREATE TABLE records (sha TEXT PRIMARY KEY,metadata TEXT,vector BLOB)');db.executemany('INSERT INTO records VALUES (?,?,?)',[(f'{i:064x}',json.dumps({'image_sha256':f'{i:064x}','collection':'A' if i<30 else 'B','source_row_metadata':{'label':str(i%2)}}),v.tobytes()) for i,v in enumerate(vectors)])
            report=geometry.run(p,root/'geometry','cpu',batch=13);self.assertEqual(report['rows'],60);g=viewer.Geometry(root/'geometry','pca');c,n,ids=g.view(g.bounds,'A','0',limit=10);self.assertEqual(n,15);self.assertEqual(c.sum(),15);self.assertEqual(len(ids),10);self.assertTrue(all(x['label']=='0' and x['collection']=='A' for x in g.details(ids)))
            from bokeh.document import Document
            doc=Document();viewer.document(doc,g);self.assertEqual(len(doc.roots),1)
            with np.load(root/'geometry/pca_model.npz') as model:
                ref=np.linalg.svd(vectors-vectors.mean(0),compute_uv=False)**2;self.assertTrue(np.allclose(model['explained_variance_ratio'][:3],(ref/ref.sum())[:3],atol=1e-6))
    def test_colour_and_prototypes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);rng=np.random.default_rng(17);x=rng.normal(size=(30,8)).astype('float32');np.savez(root/'learned.npz',embedding=x,observation_ids=np.arange(30).astype(str),labels=np.array(['a','b']*15),partition=np.array(['reference']*24+['validation']*6),context_json=np.array([json.dumps({'script':'test-script','material':'stone' if i%2 else 'clay'}) for i in range(30)]),prototype_embedding=x[:2],prototype_labels=np.array(['a','b']),prototype_support=np.array([2,3]));geometry.run(root/'learned.npz',root/'geometry','cpu',batch=10);g=viewer.Geometry(root/'geometry','pca');names,codes=g.field('material');self.assertEqual(set(names),{'stone','clay'});self.assertEqual(g.view(g.bounds,field='material',category='clay')[1],15);self.assertEqual(g.prototypes['coordinates'].shape,(2,3));self.assertEqual(viewer.field_value({'metadata':{}},'style'),viewer.UNKNOWN)
            from bokeh.document import Document
            doc=Document();viewer.document(doc,g);viewer.export_3d(g,root/'view.html',limit=30,color='material');self.assertGreater((root/'view.html').stat().st_size,1000);self.assertIn('Reference prototypes',(root/'view.html').read_text())
    def test_optimizer_plan(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);StoryTests().freeze(root);review=finish.template(root/'snapshot.json',root/'review');self.assertEqual(review['observations'],60);self.assertFalse(story.read(root/'review/training-approval-TEMPLATE.json')['training_approved']);p=finish.prepare(root/'split',root/'plan','cpu',2,optimizer_sweep=True);self.assertEqual(len(p['jobs']),18);self.assertTrue(all(not (Path(j['path'])/'test.json').exists() for j in p['jobs']))
            with (root/'split/development.csv').open() as f:cohort=list(csv.DictReader(f))
            s=story.read(root/'split/development.json')
            for opt in ('adamw','adam','sgd','momentum','rmsprop'):
                out=root/opt;report=downstream.run(s,cohort,out,seeds=(17,),epochs=1,batch=12,dimension=8,counts=(1,3),arms=('learned_fused',),optimizer=opt);self.assertEqual(report['optimizer'],opt)
                if opt=='adamw':
                    report.update(snapshot_sha256=story.sha(root/'split/development.json'),cohort_sha256=story.sha(root/'split/development.csv'));story.dump(out/'summary.json',report);r=explain.run(root/'split',out,root/'explain','cpu');self.assertEqual(r['status'],'VALIDATION_EXPLAINABILITY');self.assertTrue(r['results'][0]['field_ablation'])
if __name__=='__main__':unittest.main()
