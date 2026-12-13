import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import sys
import zipfile

from pictoglyphml.experiments import pg_metadata_enrichment as m
from pictoglyphml.experiments import pg_observations as o
from pictoglyphml.experiments import pg_observation_embeddings as e
from pictoglyphml.experiments import pg_observation_features as f
from pictoglyphml.experiments import pg_research_common as c
from test_pg_observation_pipeline import fixture, csv_file, fake_encoder


class MetadataTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.base=Path(self.tmp.name); self.root=self.base/'data';self.root.mkdir()
        self.rows,self.groups,self.rel=fixture(self.root)
        for r in self.rows:
            if r['level']=='sign':r.update(gardiner='G17' if r['sign_index']=='0' else 'G17*?*',source_label='Hieroglyph')
            else:r.update(source_label='Handwriting Row',direction='Left')
        folder=self.root/'context/unicode-ucd-17';folder.mkdir(parents=True)
        with zipfile.ZipFile(folder/'UCD.zip','w') as z:
            z.writestr('UnicodeData.txt','13153;EGYPTIAN HIEROGLYPH G017;Lo;0;L;;;;;N;;;;;\n')
            z.writestr('Unikemet.txt','U+13153\tkEH_Desc\tSynthetic owl description\n')
        self.cat=m.UnicodeCatalogue(self.root); self.obs=o.build(self.rows)

    def tearDown(self): self.tmp.cleanup()

    def test_unique_match_and_qualifiers(self):
        self.assertEqual(self.cat.match('g017')['kEH_Desc'],'Synthetic owl description')
        self.assertIsNone(self.cat.match('G17*?*'))
        new,report=m.enrich(self.obs,self.cat)
        self.assertEqual(report['changes']['occurrence:symbol_name'],8)
        self.assertEqual(report['unresolved_catalogue_labels']['G17*?*'],8)
        self.assertEqual(new[0]['metadata']['script']['value'],'Egyptian hieroglyphic')
        self.assertNotIn('language',new[0]['metadata'])
        self.assertEqual(new[0]['grouping_status'],self.obs[0]['grouping_status'])
        self.assertEqual(m.comparable(new[0]),m.comparable(self.obs[0]))
        self.assertNotEqual(new[0]['revision_sha256'],self.obs[0]['revision_sha256'])
        self.assertEqual(f.MetadataEncoder([s['metadata'] for s in new[0]['occurrences']]).dimension,1)

    def test_no_overwrite(self):
        record=self.obs[0];record['metadata']['script']=dict(value='existing',status='VERIFIED',source='test')
        new,report=m.enrich(self.obs,self.cat)
        self.assertEqual(new[0]['metadata']['script']['value'],'existing')
        self.assertEqual(len(report['conflicts']),1)

    def test_met_review_required(self):
        obs=self.obs[0]; links=self.base/'links.csv';met=self.base/'met.csv'
        row=dict(observation_id=obs['observation_id'],image_sha256=obs['source_image']['image_sha256'],met_object_id='123',match_status='PENDING',reviewer='reviewer',evidence='synthetic link')
        csv_file(links,[row]);csv_file(met,[{'Object ID':'123','Medium':'stone','Culture':'Egyptian','Object Date':'test date','Object Begin Date':'-500','Object End Date':'-400'}])
        with self.assertRaises(ValueError):m.met_links(links,self.obs,met)
        row['match_status']='REVIEWED';csv_file(links,[row]);l,r=m.met_links(links,self.obs,met);new,_=m.enrich(self.obs,self.cat,links=l,met=r)
        self.assertEqual(new[0]['metadata']['material']['value'],'stone')
        self.assertEqual(new[0]['metadata']['date_from']['value'],-500)
        self.assertIsNone(new[0]['artefact_id']);self.assertNotIn('place',new[0]['metadata'])

    def test_manual_assertion_validation(self):
        p=self.base/'assertions.csv';row=dict(scope='observation',record_id=self.obs[0]['observation_id'],field='latitude',value_json='100',source='test',status='VERIFIED',reviewer='reviewer')
        csv_file(p,[row]);
        with self.assertRaises(ValueError):m.read_assertions(p,self.obs)
        row.update(value_json='25');csv_file(p,[row]);new,_=m.enrich(self.obs,self.cat,m.read_assertions(p,self.obs));self.assertEqual(new[0]['metadata']['latitude']['value'],25)

    def test_end_to_end_reuse(self):
        source=self.base/'source.csv';export=self.base/'export';output=self.base/'enriched';emb=self.base/'emb';rebound=self.base/'rebound'
        csv_file(source,self.rows)
        with patch.object(sys,'argv',['pg_observations','--manifest',str(source),'--output',str(export)]):o.main()
        original,manifest=o.load_export(export);emb.mkdir();count=e.encode(original,fake_encoder,emb,4,self.root)
        c.write_json(emb/'embedding_profile.json',dict(observations_sha256=manifest['observations_sha256'],vectors_sha256=c.sha(emb/'sign_vectors.npz'),evidence_sha256=c.sha(emb/'crop_evidence.jsonl'),model='synthetic',revision='test',count=count))
        report=m.run(self.root,export,output);self.assertEqual(report['after']['symbol_names_present'],8)
        self.assertEqual(o.load_export(export)[1],manifest)
        m.rebind(export,output,emb,rebound);self.assertEqual(c.sha(rebound/'sign_vectors.npz'),c.sha(emb/'sign_vectors.npz'))
        self.assertEqual(len(e.load(rebound,output)[1]),16)
        with self.assertRaises(FileExistsError):m.run(self.root,export,output)
        changed,new_manifest=o.load_export(output);changed[0]['occurrences'][0]['bbox']=[0,0,1,1];changed[0]['revision_sha256']=o.digest({k:v for k,v in changed[0].items() if k!='revision_sha256'})
        path=output/'observations.jsonl';path.write_text(''.join(json.dumps(r)+'\n' for r in changed));new_manifest['observations_sha256']=c.sha(path);c.write_json(output/'manifest.json',new_manifest)
        with self.assertRaisesRegex(ValueError,'Non-metadata'):m.rebind(export,output,emb,self.base/'bad')

    def test_test_partition_unchanged(self):
        obs=o.build(self.rows,self.groups);new,_=m.enrich(obs,self.cat)
        self.assertEqual([r for r in new if r['partition']=='test'],[r for r in obs if r['partition']=='test'])

if __name__=='__main__':unittest.main()
