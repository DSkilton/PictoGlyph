import json
import tempfile
import sys
from unittest.mock import patch
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from pictoglyphml.experiments import pg_combined_pilot as p, pg_release as r, pg_research_common as c, pg_observations as o, pg_observation_embeddings as e
from test_pg_observation_pipeline import fixture, fake_encoder


class CombinedTests(unittest.TestCase):
    def test_sequence_candidates_preserve_source_and_exclude_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'root';stage=Path(tmp)/'stage';stage.mkdir()
            base=root/'scripts/egyptian-mummy/extracted/MuMMy/clauses';(base/'labels').mkdir(parents=True)
            for split in ('train','test'):
                folder=base/split;folder.mkdir()
                Image.new('RGB',(10,10), 'red' if split=='train' else 'blue').save(folder/f'{split}.png')
                (base/'labels'/f'{split}_labels.json').write_text(json.dumps([{'file_name':f'{split}.png','gardiner':'A1-[...]-X1','transliteration':'a','translation':'text'}]))
            r.stage_mummy(root,stage)
            obs,issues=p.mummy_candidates(root,stage)
            self.assertEqual(len(obs),1);self.assertEqual(issues['reserved_source_test_excluded'],1)
            self.assertEqual(obs[0]['sequence_evidence']['source_tokens'],['A1','[...]','X1']);self.assertFalse(obs[0]['geometry_eligible']);self.assertEqual(obs[0]['occurrences'],[])
            out=Path(tmp)/'export';out.mkdir();r.write_export(out,obs,{})
            (base/'labels/train_labels.json').write_text('[]')
            with self.assertRaisesRegex(ValueError,'changed'):p.mummy_candidates(root,stage)

    def test_context_and_grouped_experiment(self):
        observations=[];vectors={};evidence={}
        for i in range(8):
            signs=[]
            for j in range(4):
                sid=f'{i}-{j}';signs.append({'occurrence_id':sid,'bbox':[j*10,0,j*10+8,8] if j!=3 else [0,0,8,8],'catalogue_code':f'Gardiner:A{j+1}'})
                vectors[sid]=np.asarray([1.,float(j),float(i)/10],np.float32);vectors[sid]/=np.linalg.norm(vectors[sid])
                evidence[sid]={'crop_png_sha256':'shared' if j==2 else sid}
            observations.append({'observation_id':str(i),'source_image':{'image_sha256':f'p{i}','split_group':f'g{i//2}','dataset':'MEH'},'occurrences':signs,'metadata':{}})
        rows,skips,hashes=p.samples(observations,vectors,evidence,4)
        self.assertEqual(hashes,1);self.assertEqual(skips['cross_group_exact_crop_occurrences'],8)
        target=next(r for r in rows if r['occurrence_id']=='0-0');self.assertEqual(target['context_ids'],['0-1'])
        ref,val=p.split_samples(rows,17,.25);self.assertFalse({r['group'] for r in ref}&{r['group'] for r in val})
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp);result=p.experiment(rows,out,[17],1,torch.device('cpu'),.25,17)
            self.assertEqual(set(result['aggregate']),{'image_only','real_combined','shuffled_context'});self.assertTrue((out/'predictions.jsonl').exists())
            self.assertEqual(result['unsupported_queries'],0)

    def test_main_with_frozen_vectors(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);root=base/'root';root.mkdir();rows,_,_=fixture(root)
            for i in range(8):
                image=root/f'page{i}.png'
                im=Image.open(image).convert('RGB');ImageDraw.Draw(im).rectangle((10,0,17,9),fill=(i*25,70,150));im.save(image)
                for row in rows:
                    if row['image_path']==str(image):row['image_sha256']=c.sha(image)
            obs=o.build(rows);source=base/'source';source.mkdir();r.write_export(source,obs,{})
            emb=base/'emb';emb.mkdir();e.encode(obs,fake_encoder,emb,4,root)
            c.write_json(emb/'embedding_profile.json',{'observations_sha256':c.sha(source/'observations.jsonl'),'vectors_sha256':c.sha(emb/'sign_vectors.npz'),'evidence_sha256':c.sha(emb/'crop_evidence.jsonl')})
            mummy=root/'scripts/egyptian-mummy/extracted/MuMMy/clauses';(mummy/'labels').mkdir(parents=True);(mummy/'train').mkdir()
            Image.new('RGB',(10,10),'blue').save(mummy/'train/1.png')
            (mummy/'labels/train_labels.json').write_text(json.dumps([{'file_name':'1.png','gardiner':'A1-X1'}]))
            stage=base/'stage';stage.mkdir();r.stage_mummy(root,stage)
            output=base/'pilot'
            with patch.object(sys,'argv',['pg_combined_pilot','--root',str(root),'--stage',str(stage),'--observations',str(source),'--embeddings',str(emb),'--output',str(output),'--epochs','1','--seeds','17']):p.main()
            combined,manifest=o.load_export(output/'combined_observations');self.assertEqual(len(combined),9)
            self.assertEqual(manifest['cached_meh_embeddings']['vectors_sha256'],c.sha(emb/'sign_vectors.npz'))
            self.assertFalse(manifest['training_approved']);self.assertTrue((output/'summary.json').exists())

    def test_unsupported_classes_count_as_misses(self):
        metrics=p.rank_scores(np.asarray([[1.,0.],[1.,0.]]),['A1','A2'],['A1','A3'])
        self.assertEqual(metrics['unsupported'],1);self.assertEqual(metrics['top_1'],.5)


if __name__=='__main__':
    unittest.main()
