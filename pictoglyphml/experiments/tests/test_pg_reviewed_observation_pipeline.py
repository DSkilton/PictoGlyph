import csv
import hashlib
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from pictoglyphml.experiments import pg_egyptian_reference_export as ref
from pictoglyphml.experiments import pg_multiscript_explorer as ex
from pictoglyphml.experiments import pg_observation_review_import as rev
from pictoglyphml.experiments import pg_observation_comparison as cmp


class PipelineTests(unittest.TestCase):
    def fixture(self, root):
        data=root/'data'; data.mkdir(); run=root/'run'; run.mkdir(); rows=[]
        for i in range(5):
            path=data/f'{i}.png'; Image.new('RGB',(8,9),(i*20,0,0)).save(path)
            rows.append(dict(record_id=f'record-{i}',collection='signs',path=path.name,kind='image',image_sha256=ex.digest(path),width=8,height=9,partition='unassigned',source_partition='train',training_approved=False,canonical_observation=False,content_granularity='UNVERIFIED_IMAGE'))
        profile={k:'fixture' for k in ex.PROFILE_FIELDS}; profile.update(model=ex.MODEL,revision=ex.REVISION,encoder_sha256='a'*64)
        (run/'observations.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        np.savez(run/'embeddings.npz',record_ids=np.array([r['record_id'] for r in rows]),vectors=np.eye(768,dtype=np.float32)[:5])
        rev.write_json(run/'summary.json',dict(status='EXPLORATORY_ARCHIVE_IMAGE_EMBEDDINGS',training_approved=False,records=5,protocol={'profile':profile,'root':str(data)}))
        return data,run

    def review(self,pack,manifest):
        row=manifest['records'][0]
        return {'manifestSha256':ex.digest(pack/'manifest.json'),'reviews':[dict(recordId=row['record_id'],decision='SINGLE_SIGN',reviewer='Tester',evidence='One fixture sign',rightsEvidence='Synthetic fixture',localResearchAllowed=True,geometry=dict(x=0,y=0,width=8,height=9))]}

    def test_prepare_and_dry_run_and_submit(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t); data,run=self.fixture(root); pack=root/'review'; m=rev.prepare([run],pack,2)
            self.assertEqual(len(m['records']),2); self.assertTrue((pack/'index.html').is_file()); review=self.review(pack,m); file=root/'reviews.json'; rev.write_json(file,review)
            self.assertEqual(len(rev.validated(pack,review)),1)
            with patch.object(rev,'api') as api:
                self.assertEqual(rev.submit(pack,file,data),[]); api.assert_not_called()
                api.side_effect=[{'observation':{'id':1,'revision':2},'created':True},{'created':True}]
                self.assertEqual(len(rev.submit(pack,file,data,True,True)),1)
                self.assertEqual(api.call_count,2); payload=api.call_args_list[0].args[1]
                self.assertEqual(payload['sourceSha256'],m['records'][0]['image_sha256']); self.assertTrue(payload['localResearchAllowed']); self.assertIsNone(payload['scriptKey'])

    def test_invalid_rights_and_bounds(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t); data,run=self.fixture(root); pack=root/'review'; m=rev.prepare([run],pack,1); review=self.review(pack,m)
            review['reviews'][0]['localResearchAllowed']=False
            with self.assertRaisesRegex(ValueError,'permission'): rev.validated(pack,review)
            review['reviews'][0]['localResearchAllowed']=True; review['reviews'][0]['geometry']['width']=9
            with self.assertRaisesRegex(ValueError,'crop'): rev.validated(pack,review)

    def test_wrong_queue_and_tampered_preview(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t); data,run=self.fixture(root); pack=root/'review'; m=rev.prepare([run],pack,1); review=self.review(pack,m)
            with self.assertRaisesRegex(ValueError,'queue'): rev.validated(pack,{**review,'manifestSha256':'0'*64})
            (pack/m['records'][0]['review_image']).write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'preview'): rev.validated(pack,review)

    def test_selection_excludes_known_non_sign_sources(self):
        rows=[dict(record_id='a',collection='x',path='millers_better_pipeline.png'),dict(record_id='b',collection='y',path='line.png',content_granularity='SOURCE_TEXT_LINE_UNVERIFIED'),dict(record_id='c',collection='x',path='sign.png')]
        self.assertEqual([r['record_id'] for r in rev.select(rows,20,2026)],['c'])

    def test_stage_archive_bytes_idempotent(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t); data=root/'data'; data.mkdir(); p=root/'image.png'; Image.new('RGB',(4,5)).save(p)
            row={'kind':'zip','image_sha256':ex.digest(p)}; dest=rev.stage(row,p,data); self.assertEqual(rev.stage(row,p,data),dest)
            dest.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'differ'): rev.stage(row,p,data)

    def test_metadata_excludes_identity_and_conflicts(self):
        a=lambda k,v:dict(field=k,value=v,status='SOURCE_RECORDED',scope='SOURCE_RECORD')
        self.assertEqual(cmp.metadata({'metadata_assertions':[a('style','Hieratic'),a('material','clay'),a('material','stone'),a('gardiner_label','G17'),a('region','-')]}),{'style':'hieratic'})

    def test_comparison_normalized_and_same_cohort(self):
        rows=[dict(id=i,revision=2,crop_sha256=hashlib.sha256(str(i).encode()).hexdigest(),source_id='source',vector=np.eye(768)[i].tolist(),metadata_assertions=[dict(field='material',value='clay',status='SOURCE_RECORDED',scope='SOURCE_RECORD')] if i else []) for i in range(4)]
        result,x,y,vocab,dups=cmp.representations(rows)
        self.assertEqual(y.shape,(4,769)); self.assertEqual(len(result),4); self.assertEqual(dups,[])
        np.testing.assert_allclose(np.linalg.norm(y,axis=1),1,atol=1e-6); np.testing.assert_allclose(y[0,:768],x[0]); self.assertEqual(y[0,-1],0)
        with tempfile.TemporaryDirectory() as t:
            with patch.object(ex,'projections',return_value={'PCA 2D':np.zeros((4,2))}):
                summary=cmp.run(rows,Path(t)/'out','fixture',skip_umap=True)
            self.assertEqual(summary['records_with_metadata'],3); self.assertTrue((Path(t)/'out/context/index.html').is_file())

    def test_reference_only_and_replay(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t); data=root/'data'; data.mkdir(); cache=root/'cache'; cache.mkdir(); rows=[]
            for i,part in enumerate(['reference','reference','validation','test']):
                path=data/f'{i}.png'; Image.new('RGB',(8,9),(i*20,0,0)).save(path)
                rows.append(dict(relative_path=path.name,sha256=ex.digest(path),source_document=f'd{i}',document_component=f'c{i}',partition=part,benchmark_status='ELIGIBLE',gardiner_label='G17'))
            with (cache/'split.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
            profile=dict(model=ex.MODEL,revision=ex.REVISION,variants=['RGB'],split_sha256=ex.digest(cache/'split.csv')); key=hashlib.sha256(json.dumps(profile,sort_keys=True).encode()).hexdigest(); rev.write_json(cache/'embedding_profile.json',{**profile,'profile_sha256':key})
            with sqlite3.connect(cache/'embeddings.sqlite3') as db:
                db.execute('CREATE TABLE vectors(profile TEXT,checksum TEXT,variant TEXT,dimension INTEGER,vector BLOB)')
                for row in rows[:2]: db.execute('INSERT INTO vectors VALUES (?,?,?,?,?)',(key,row['sha256'],'rgb',768,np.eye(768,dtype='<f4')[0].tobytes()))
            selected,_,_,_=ref.reference_rows(cache,200,2026); self.assertEqual({r['partition'] for r in selected},{'reference'})
            output=root/'export'; fake=lambda images:np.tile(np.eye(768,dtype=np.float32)[0],(len(images),1))
            result=ref.export(cache,data,output,fake,{},200,8,2026); self.assertEqual(result['records'],2); self.assertGreaterEqual(result['minimum_cache_replay_cosine'],.99)
            bad=lambda images:np.tile(np.eye(768,dtype=np.float32)[1],(len(images),1))
            with self.assertRaisesRegex(ValueError,'disagreement'): ref.export(cache,data,root/'bad',bad,{},200,8,2026)
            self.assertFalse((root/'bad').exists())

if __name__=='__main__': unittest.main()
