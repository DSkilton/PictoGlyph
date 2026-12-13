import json
import tempfile
import unittest
import sys
from pathlib import Path
from unittest.mock import patch
from PIL import Image
from pictoglyphml.experiments import pg_release as r, pg_final_evaluation as final, pg_observations as o, pg_observation_embeddings as e, pg_observation_learning as l, pg_research_common as c
from test_pg_observation_pipeline import fixture, csv_file, fake_encoder

class ReleaseTests(unittest.TestCase):
    def test_mummy_and_museum(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)/'data';root.mkdir();out=Path(directory)/'stage';out.mkdir()
            base=root/'scripts/egyptian-mummy/extracted/MuMMy/clauses';(base/'labels').mkdir(parents=True);(base/'train').mkdir()
            image=base/'train/1.png';Image.new('RGB',(10,10),'red').save(image)
            (base/'labels/train_labels.json').write_text(json.dumps([{'file_name':'1.png','gardiner':'A1-X1','transliteration':'a','translation':'test'},{'file_name':'missing.png'}]))
            report=r.stage_mummy(root,out);self.assertEqual(report['association_statuses']['EXACT_FILENAME_CANDIDATE'],1)
            met=root/'manifests/met-catalogue-v2';met.mkdir(parents=True);(met/'met-candidates.jsonl').write_text(json.dumps({'objectId':1,'publicDomainReportedByCsv':True,'metadata':{'Department':'Egyptian Art','Medium':'stone','Object Date':'1000 BCE','Object Begin Date':'-1000','Object End Date':'-1000'}})+'\n')
            self.assertEqual(r.museum_candidates(root,out)['candidates'],1)
            review=out/'review.csv';csv_file(review,[dict(object_id='1',local_image_path=str(image),image_sha256=c.sha(image),inscription_id='i',reviewer='reviewer',association_evidence='source',rights_evidence='rights',regions_json=json.dumps([{'bbox':[0,0,5,5],'gardiner':'A1'}]))])
            record=r.museum_records(root,review)[0];self.assertEqual(record['metadata']['material']['value'],'stone');self.assertEqual(record['partition'],'unassigned');self.assertEqual(record['grouping_status'],'PROVISIONAL_MUSEUM_REVIEW')

    def test_release_and_frozen_evaluation(self):
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory);root=base/'images';root.mkdir();rows,groups,_=fixture(root);records=o.build(rows)
            review=base/'review.csv';rel=base/'rel.csv';data=[];labels=[]
            for obs in records:
                i=int(obs['source_lines'][0]['record_index']);g=groups[i];data.append(dict(observation_id=obs['observation_id'],revision_sha256=obs['revision_sha256'],artefact_id=g['artefact_id'],inscription_id=g['inscription_id'],partition=g['partition'],reviewer='r',review_evidence='synthetic',boxes_reviewed='YES',rights_reviewed='YES',rights_evidence='synthetic',metadata_json=g['metadata_json']));labels.append(dict(observation_id=obs['observation_id'],parallel_group=f'group{i%2}',reviewer='r',evidence='independent synthetic label'))
            csv_file(review,data);csv_file(rel,labels)
            selected,mapping,report=r.reviewed_release(records,review,rel,root);self.assertEqual(report['partitions'],{'reference':4,'validation':2,'test':2})
            bad=[dict(x) for x in data];bad[0]['rights_reviewed']='NO';csv_file(review,bad)
            with self.assertRaisesRegex(ValueError,'rights review'):r.reviewed_release(records,review,rel,root)
            release=base/'release';release.mkdir();r.write_export(release,selected,{'review_gate_passed':True})
            for name,test in [('development_relevance.csv',False),('test_relevance.csv',True)]:csv_file(release/name,[mapping[x['observation_id']] for x in selected if (x['partition']=='test')==test])
            emb=base/'emb';emb.mkdir();e.encode(selected,fake_encoder,emb,4,root);c.write_json(emb/'embedding_profile.json',{'observations_sha256':c.sha(release/'observations.jsonl'),'vectors_sha256':c.sha(emb/'sign_vectors.npz'),'evidence_sha256':c.sha(emb/'crop_evidence.jsonl'),'model':'synthetic','revision':'test'})
            run=base/'run'
            with patch.object(sys,'argv',['pg_observation_learning','--observations',str(release),'--embeddings',str(emb),'--relevance',str(release/'development_relevance.csv'),'--output',str(run),'--epochs','1','--seeds','17','--device','cpu','--no-tensorboard']):l.main()
            frozen=base/'freeze.json';final.freeze(run,release,emb,frozen);output=base/'test-results';results=final.evaluate(run,release,emb,frozen,output,root,'cpu',4,fake_encoder)
            self.assertEqual(results[0]['joint_mean']['queries'],2);self.assertTrue((output/'evaluation_manifest.json').exists())
            with (run/'summary.json').open('a') as f:f.write(' ')
            with self.assertRaisesRegex(ValueError,'fingerprint'):final.evaluate(run,release,emb,frozen,base/'new-test',root,'cpu',4,fake_encoder)

if __name__=='__main__':unittest.main()
