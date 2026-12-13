import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import sys

from pictoglyphml.experiments import pg_context_sources as s
from pictoglyphml.experiments import pg_observations as o
from pictoglyphml.experiments import pg_metadata_enrichment as m
from pictoglyphml.experiments import pg_observation_embeddings as e
from pictoglyphml.experiments import pg_research_common as c
from test_pg_observation_pipeline import fixture, csv_file, fake_encoder


class ContextTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.root = self.base/'data'; self.root.mkdir()
        self.rows,self.groups,self.rel = fixture(self.root)
        for r in self.rows:
            if r['level']=='sign':
                r.update(gardiner='G17' if r['sign_index']=='0' else 'G17*?*',source_label='Hieroglyph')
        self.path = self.root/'pharalex/public/data/glyphs.json'; self.path.parent.mkdir(parents=True)
        self.path.write_text(json.dumps([{'code':'G17','unicode':'𓅓','signName':'owl','meanings':[{'text':'synthetic','period':'Old Egyptian'}]}]))
        self.catalogue = s.PharaLexCatalogue(self.path)

    def tearDown(self):
        self.tmp.cleanup()

    def test_conditional_reference(self):
        records = o.build(self.rows)
        new,report = s.extend(records,self.catalogue)
        self.assertEqual(report['changes']['occurrence:symbol_name'],8)
        self.assertEqual(report['unresolved_pharalex_labels']['G17*?*'],8)
        self.assertEqual(s.coverage(new)['any_catalogue_reference_present'],8)
        self.assertEqual(m.comparable(records[0]),m.comparable(new[0]))
        self.assertNotIn('period',new[0]['metadata'])
        self.assertTrue(all('period' not in x['metadata'] for r in new for x in r['occurrences']))

    def test_duplicate_and_conflict(self):
        records = o.build(self.rows)
        sign = next(x for x in records[0]['occurrences'] if x['catalogue_code']=='Gardiner:G17')
        sign['metadata']['catalogue_reference'] = m.assertion({'unicode_character':'other'},'synthetic')
        new,report = s.extend(records,self.catalogue)
        self.assertEqual(len(report['conflicts']),1)
        self.assertNotIn('pharalex_reference',next(x for x in new[0]['occurrences'] if x['catalogue_code']=='Gardiner:G17')['metadata'])
        self.path.write_text(json.dumps([{'code':'G17'},{'code':'g017'}]))
        self.assertIsNone(s.PharaLexCatalogue(self.path).match('G17'))

    def test_test_partition_unchanged(self):
        records=o.build(self.rows,self.groups)
        new,_=s.extend(records,self.catalogue)
        self.assertEqual([r for r in records if r['partition']=='test'],[r for r in new if r['partition']=='test'])

    def test_met_screen(self):
        path=self.root/'manifests/met-catalogue-v2/met-candidates.jsonl';path.parent.mkdir(parents=True)
        path.write_text('\n'.join(json.dumps({'objectId':i,'publicDomainReportedByCsv':True,'metadata':{'Department':d}}) for i,d in enumerate(['The American Wing','Egyptian Art'],1)))
        out=self.base/'out';out.mkdir()
        report=s.museum_audit(self.root,out)
        self.assertEqual(report['counts']['egyptian_public_domain_reported'],1)
        rows=c.read_csv(out/'met_egyptian_review.csv')
        self.assertEqual(rows[0]['object_id'],'2')
        self.assertEqual(rows[0]['training_approved'],'False')

    def test_export_and_rebind(self):
        source=self.base/'source.csv';export=self.base/'export';output=self.base/'enriched';emb=self.base/'emb';rebound=self.base/'rebound'
        csv_file(source,self.rows)
        with patch.object(sys,'argv',['pg_observations','--manifest',str(source),'--output',str(export)]):o.main()
        original,manifest=o.load_export(export);emb.mkdir();count=e.encode(original,fake_encoder,emb,4,self.root)
        c.write_json(emb/'embedding_profile.json',dict(observations_sha256=manifest['observations_sha256'],vectors_sha256=c.sha(emb/'sign_vectors.npz'),evidence_sha256=c.sha(emb/'crop_evidence.jsonl'),model='synthetic',revision='test',count=count))
        report=s.run(self.root,self.base,export,output,self.path)
        self.assertEqual(report['after']['symbol_names_present'],8)
        m.rebind(export,output,emb,rebound)
        self.assertEqual(c.sha(emb/'sign_vectors.npz'),c.sha(rebound/'sign_vectors.npz'))
        self.assertTrue((output/'source_readiness.json').exists())
        self.assertEqual(o.load_export(export)[1],manifest)


if __name__=='__main__':unittest.main()
