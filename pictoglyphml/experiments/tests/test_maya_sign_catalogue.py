"""Test exact source identities and report integrity for Maya catalogue staging."""
import json
import tempfile
import unittest
from pathlib import Path
from pictoglyphml.experiments.inventory_common import digest
from pictoglyphml.experiments.research_source_common import local_file, completed_report
from pictoglyphml.experiments.maya_sign_catalogue import stage, analyse


class MayaCatalogueTests(unittest.TestCase):
    def test_exact_namespace_and_unresolved(self):
        signs=[{'row_index':0,'record':{'sign_no':'007'}},{'row_index':1,'record':{'sign_no':'7'}}]
        graphs=[{'row_index':0,'record':{'graph_no':1,'sign_no':'007','artefact_ids':[1],'image_sha256':'a'*64}}, {'row_index':1,'record':{'graph_no':2,'sign_no':'missing'}}]
        catalogue,obs,issues=stage(signs,graphs)
        self.assertEqual([r['sign_id'] for r in catalogue],['007','7'])
        self.assertEqual(obs[0]['identity_status'],'EXACT_CATALOGUE_REFERENCE')
        self.assertIsNone(obs[0]['image_sha256'])
        self.assertEqual(obs[1]['identity_status'],'UNRESOLVED')
        self.assertEqual(len(issues),1)

    def test_duplicate_sign(self):
        row={'row_index':0,'record':{'sign_no':'7'}}
        with self.assertRaises(ValueError): stage([row,row],[])

    def test_report_and_tamper(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); source=root/'source';source.mkdir()
            (source/'signs.jsonl').write_text(json.dumps({'row_index':0,'record':{'sign_no':'7'}})+'\n')
            (source/'graphs.jsonl').write_text(json.dumps({'row_index':0,'record':{'graph_no':'g','sign_no':'7'}})+'\n')
            (source/'relationships.csv').write_text('header\n')
            manifest={'trainingDataApproved':False,'databaseImportApproved':False,'table_rows':{'signs':1,'graphs':1},'output_hashes':{p.name:digest(p) for p in source.iterdir()}}
            (source/'summary.json').write_text(json.dumps(manifest))
            output=root/'output'; result=analyse(source,output)
            self.assertEqual(result['catalogue_entries'],1)
            self.assertTrue((output/'index.html').is_file())
            self.assertFalse(result['trainingDataApproved'])
            from pictoglyphml.experiments.sign_coverage_analysis import analyse as coverage
            measured=coverage(output,root/'coverage')
            self.assertEqual(measured['status_counts'],{'RARE_GRAPH_REFERENCE':1})
            with self.assertRaises(FileExistsError): analyse(source,output)
            (source/'graphs.jsonl').write_text('changed')
            with self.assertRaises(ValueError): completed_report(source,['graphs.jsonl'])
            with self.assertRaises(ValueError): local_file(source,'../summary.json')
