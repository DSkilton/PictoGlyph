import json
import sys
from unittest.mock import patch
from PIL import Image, ImageDraw
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from pictoglyphml.experiments import pg_observation_learning as l, pg_combined_pilot as pilot, pg_release as r, pg_observations as o, pg_observation_embeddings as e, pg_research_common as c
from test_pg_observation_pipeline import fixture, fake_encoder, csv_file


class ModalityFusionTests(unittest.TestCase):
    def test_missing_context_fallback_and_independent_vectors(self):
        for mode in ('fusion','gated'):
            model=l.ModalityFusionEncoder(3,2,3,2,mode,8).eval()
            image=torch.randn(3,3);metadata=torch.randn(3,2);neighbours=torch.randn(3,3)
            mp=torch.tensor([False,True,False]);npresent=torch.tensor([False,False,True])
            out=model(image,metadata,neighbours,mp,npresent)
            self.assertTrue(torch.equal(out['visual'][0],out['combined'][0]))
            self.assertTrue(torch.equal(out['visual_logits'][0],out['logits'][0]))
            self.assertTrue(torch.equal(out['metadata'][~mp],torch.zeros(2,8)))
            self.assertTrue(torch.equal(out['neighbours'][~npresent],torch.zeros(2,8)))
            self.assertTrue(torch.allclose(out['combined'].norm(dim=1),torch.ones(3)))
            if mode=='gated':
                self.assertEqual(out['gate'][0].item(),0)
                self.assertTrue(torch.all((out['gate']>=0)&(out['gate']<=1)))

    def test_alignment_multiple_positives_and_exclusions(self):
        v=torch.eye(4,requires_grad=True);m=torch.eye(4)
        sig=torch.tensor([1,1,2,3]);groups=torch.tensor([0,1,2,0]);labels=torch.tensor([0,1,0,1]);present=torch.tensor([True,True,True,False])
        loss,count=l.alignment_loss(v,m,sig,groups,labels,present)
        self.assertEqual(count,2);self.assertTrue(torch.isfinite(loss));loss.backward()
        self.assertTrue(torch.isfinite(v.grad).all())
        loss,count=l.alignment_loss(v,m,torch.ones(4,dtype=torch.long),groups,labels,present)
        self.assertEqual(count,0);self.assertEqual(loss.item(),0)

    def fixture(self,constant=False):
        rng=np.random.default_rng(42);n=12;total=18
        labels=['A','B']*9;groups=[f'g{i//2}' for i in range(total)]
        x=rng.normal(size=(total,5)).astype(np.float32)
        metadata=np.array([[1,1] if constant or y=='A' else [0,1] for y in labels],np.float32)
        metadata[0]=0;metadata[-1]=0
        index=[{'id':str(i),'label':label,'partition':'reference' if i<n else 'validation'} for i,label in enumerate(labels)]
        return x,metadata,np.zeros((total,0),np.float32),labels,groups,index,n

    def test_fixed_budget_and_saved_vectors(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'run';args=self.fixture()
            summary=l.run_modality_fusion(out,*args,[17],2,torch.device('cpu'),dimension=8,batch_size=12)
            self.assertEqual(set(summary['aggregate']),{'image_only','context_only','direct_concat','learned_fusion','gated_fusion','aligned_fusion','shuffled_context','late_fusion'})
            self.assertEqual(summary['per_seed'][0]['image_only']['queries'],6)
            with np.load(out/'seed-17/gated_fusion/embeddings.npz',allow_pickle=False) as z:
                self.assertEqual(z['combined'].shape,(18,8));self.assertTrue(np.array_equal(z['combined'][0],z['visual'][0]));self.assertEqual(z['gate'][0,0],0)
            with np.load(out/'seed-17/shuffled_context/embeddings.npz',allow_pickle=False) as z:
                order=z['context_source_row'];self.assertTrue(np.all(order[:12]<12));self.assertTrue(np.all(order[12:]>=12))
            train=json.loads((out/'seed-17/aligned_fusion/training.json').read_text());self.assertGreater(train['alignment_anchor_updates'],0)
            checkpoint=torch.load(out/'seed-17/gated_fusion/model.pt',weights_only=True)
            model=l.ModalityFusionEncoder(checkpoint['image_dim'],checkpoint['metadata_dim'],checkpoint['neighbour_dim'],len(checkpoint['classes']),checkpoint['mode'],checkpoint['dimension']);model.load_state_dict(checkpoint['model'])

    def test_constant_metadata_skips_alignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary=l.run_modality_fusion(Path(tmp)/'run',*self.fixture(True),[17],1,torch.device('cpu'),dimension=8)
            self.assertIn('aligned_fusion',summary['skipped']);self.assertNotIn('aligned_fusion',summary['aggregate'])

    def test_pilot_cli_both_profiles(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);root=base/'root';root.mkdir();rows,_,_=fixture(root)
            for i in range(8):
                image=root/f'page{i}.png';im=Image.open(image).convert('RGB');ImageDraw.Draw(im).rectangle((10,0,17,9),fill=(i*25,70,150));im.save(image)
                for row in rows:
                    if row['image_path']==str(image):row['image_sha256']=c.sha(image)
            obs=o.build(rows);source=base/'source';source.mkdir();r.write_export(source,obs,{})
            emb=base/'emb';emb.mkdir();e.encode(obs,fake_encoder,emb,4,root)
            c.write_json(emb/'embedding_profile.json',{'observations_sha256':c.sha(source/'observations.jsonl'),'vectors_sha256':c.sha(emb/'sign_vectors.npz'),'evidence_sha256':c.sha(emb/'crop_evidence.jsonl')})
            stage=base/'stage';stage.mkdir();(stage/'mummy_pairs.jsonl').write_text('')
            output=base/'pilot'
            with patch.object(sys,'argv',['pg_combined_pilot','--root',str(root),'--stage',str(stage),'--observations',str(source),'--embeddings',str(emb),'--output',str(output),'--epochs','1','--seeds','17','--modality-fusion','--fusion-dimension','8']):pilot.main()
            summary=json.loads((output/'summary.json').read_text());self.assertEqual(set(summary['modality_fusion']),{'metadata','surrounding'})
            self.assertFalse(summary['training_approved']);self.assertTrue((output/'fusion_surrounding/seed-17/gated_fusion/embeddings.npz').exists())
            self.assertEqual(json.loads((output/'fusion_metadata/vector_index.json').read_text()),json.loads((output/'fusion_surrounding/vector_index.json').read_text()))

    def test_reviewed_whole_observation_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);root=base/'root';root.mkdir();rows,groups,_=fixture(root);obs=o.build(rows)
            review=base/'review.csv';rel=base/'rel.csv';review_rows=[];labels=[]
            for record in obs:
                i=int(record['source_lines'][0]['record_index']);g=groups[i]
                review_rows.append(dict(observation_id=record['observation_id'],revision_sha256=record['revision_sha256'],artefact_id=g['artefact_id'],inscription_id=g['inscription_id'],partition=g['partition'],reviewer='reviewer',review_evidence='synthetic',boxes_reviewed='YES',rights_reviewed='YES',rights_evidence='synthetic',metadata_json=g['metadata_json']))
                labels.append(dict(observation_id=record['observation_id'],parallel_group=f'group{i%2}',reviewer='r',evidence='synthetic independent relevance'))
            csv_file(review,review_rows);csv_file(rel,labels)
            selected,mapping,_=r.reviewed_release(obs,review,rel,root)
            release=base/'release';release.mkdir();r.write_export(release,selected,{'review_gate_passed':True})
            relevance=release/'development_relevance.csv';csv_file(relevance,[mapping[x['observation_id']] for x in selected if x['partition']!='test'])
            emb=base/'emb';emb.mkdir();e.encode(selected,fake_encoder,emb,4,root)
            c.write_json(emb/'embedding_profile.json',{'observations_sha256':c.sha(release/'observations.jsonl'),'vectors_sha256':c.sha(emb/'sign_vectors.npz'),'evidence_sha256':c.sha(emb/'crop_evidence.jsonl')})
            out=base/'out'
            with patch.object(sys,'argv',['pg_observation_learning','--observations',str(release),'--embeddings',str(emb),'--relevance',str(relevance),'--output',str(out),'--epochs','1','--seeds','17','--device','cpu','--modality-fusion','--fusion-dimension','8']):l.main()
            index=json.loads((out/'modality_fusion/vector_index.json').read_text());self.assertEqual(len(index),6);self.assertNotIn('test',{x['partition'] for x in index})
            self.assertTrue((out/'modality_fusion/seed-17/learned_fusion/embeddings.npz').exists())

    def test_alignment_diagnostic_conservative_ties(self):
        z=np.ones((4,2),np.float32)/np.sqrt(2)
        result=l.alignment_diagnostic(z,z,np.arange(4),np.arange(4),['a','b','a','b'],np.ones(4,bool))
        self.assertEqual(result['eligible_queries'],4);self.assertEqual(result['top_1_conservative'],0)

    def test_cross_partition_group_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            args=list(self.fixture());args[4][-1]=args[4][0]
            with self.assertRaisesRegex(ValueError,'groups cross'):
                l.run_modality_fusion(Path(tmp)/'run',*args,[17],1,torch.device('cpu'),dimension=8)


if __name__=='__main__':unittest.main()
