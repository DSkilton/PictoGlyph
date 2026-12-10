import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from pictoglyphml.experiments import pg_historical_audit as a
from pictoglyphml.experiments import pg_observations as o
from pictoglyphml.experiments import pg_research_common as c


def obs(i, part='unassigned', review=False, material='stone'):
    r = {'schema_version':1,'observation_id':f'o{i}','artefact_id':f'a{i}' if review else None,'inscription_id':f'i{i}' if review else None,'partition':part,'grouping_status':'REVIEWED' if review else 'PROVISIONAL','review':{'reviewer':'reviewer','review_evidence':'source','boxes_reviewed':'YES','rights_reviewed':'YES','rights_evidence':'licence'} if review else None,'source_image':{'dataset':'MEH','image_sha256':f'{i:064x}','split_group':f'g{i}','width':'20','height':'10','orientation':'1','image_path':f'{i}.png'},'metadata':{'material':{'value':material,'status':'VERIFIED','source':'museum'}},'geometry_eligible':True,'occurrences':[{'occurrence_id':f's{i}','bbox':[0,0,10,10],'catalogue_code':'A1' if i%2 else 'B1','metadata':{}}]}
    r['revision_sha256']=o.digest(r)
    return r


def export(path, records, gate=False):
    path.mkdir()
    data=path/'observations.jsonl';data.write_text(''.join(json.dumps(r)+'\n' for r in records))
    (path/'manifest.json').write_text(json.dumps({'observations_sha256':c.sha(data),'review_gate_passed':gate}))


class HistoricalAuditTest(unittest.TestCase):
    def test_missing_and_zero(self):
        self.assertFalse(a.present('UNC'));self.assertTrue(a.present(0));self.assertEqual(a.assertion({'region':{'status':'VERIFIED','value':'unknown','source':'x'}},'region'),('INVALID',None))

    def test_reviewed_parent_and_conflict(self):
        r=obs(1);s=r['occurrences'][0]
        self.assertEqual(a.linked(r,s,'material')[0],'NOT_RECORDED')
        r=obs(1,'reference',True);s=r['occurrences'][0]
        self.assertTrue(a.valid_geometry(r,s));self.assertEqual(a.linked(r,s,'material')[0],'VERIFIED')
        s['metadata']['material']={'value':'wood','status':'SOURCE_RECORDED','source':'different'}
        self.assertEqual(a.linked(r,s,'material')[0],'CONFLICT')
        s['bbox']=[0,0,21,10];self.assertFalse(a.valid_geometry(r,s))

    def test_feasibility_requires_gate_variation_and_groups(self):
        rows=[obs(i,'reference' if i<3 else 'validation',True,'wood' if i%2 else 'stone') for i in range(1,5)]
        pairs=[(r,r['occurrences'][0]) for r in rows]
        self.assertEqual(a.feasibility(pairs,{},('material',))['status'],'INSUFFICIENT_REVIEWED_EVIDENCE')
        result=a.feasibility(pairs,{'review_gate_passed':True},('material',))
        self.assertEqual(result['status'],'PRELIMINARY_COUNTS_MET_REVIEW_REQUIRED');self.assertFalse(result['training_approved'])
        rows[0]['review']['rights_reviewed']='NO'
        self.assertEqual(a.feasibility(pairs,{'review_gate_passed':True},('material',))['status'],'INSUFFICIENT_REVIEWED_EVIDENCE')

    def test_full_audit_and_test_exclusion(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);root=base/'data';exp=base/'experiments';root.mkdir();exp.mkdir()
            source=exp/'source';export(source,[obs(1),obs(2,'test',True,'SECRET_TEST_VALUE')]);target=exp/'audit'
            met=root/'manifests/met-catalogue-v2';met.mkdir(parents=True)
            (met/'met-candidates.jsonl').write_text(json.dumps({'metadata':{'Department':'Egyptian Art','Medium':'stone','Object Date':'ancient'},'publicDomainReportedByCsv':True})+'\n')
            before=c.sha(source/'observations.jsonl')
            a.run(root,exp,target,[source])
            self.assertEqual(c.sha(source/'observations.jsonl'),before)
            summary=json.loads((target/'summary.json').read_text());self.assertFalse(summary['training_approved'])
            with (target/'observation_summary.csv').open() as f: self.assertEqual(list(csv.DictReader(f))[0]['signs'],'1')
            self.assertNotIn('SECRET_TEST_VALUE',(target/'index.html').read_text())
            with (target/'metadata_coverage.csv').open() as f: rows=list(csv.DictReader(f))
            self.assertTrue(any(r['field']=='material' and r['scope']=='observation' and r['verified']=='1' for r in rows))
            self.assertTrue(any(r['field']=='material' and r['scope']=='sign_with_reviewed_parent' and r['verified']=='0' for r in rows))
            with self.assertRaises(ValueError): a.run(root,exp,root/'bad',[source])
            with self.assertRaises(ValueError): a.run(root,exp,target,[source])
            (source/'observations.jsonl').write_text('tampered')
            with self.assertRaisesRegex(ValueError,'checksum'): a.inspect_export(source)

    def test_source_counts_do_not_include_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); meh=root/'meh.csv'; meh.write_text('level,status,image_sha256,partition\nsign,SOURCE_PROVIDED_UNVERIFIED,h,reference\nsign,SECRET,x,test\n')
            self.assertEqual(a.meh_manifest_audit(meh)['row_status_counts'],[{'level':'sign','status':'SOURCE_PROVIDED_UNVERIFIED','rows':1}])
            mummy=root/'mummy.jsonl'; mummy.write_text(''.join(json.dumps(r)+'\n' for r in [{'source_split':'train','granularity':'clauses','association_status':'EXACT_FILENAME_CANDIDATE'},{'source_split':'test','association_status':'SECRET'}]))
            self.assertEqual(a.mummy_stage_audit(mummy)['source_train_records'],1)
            self.assertNotIn('SECRET',json.dumps(a.mummy_stage_audit(mummy)))

    def test_mmm_without_vectors(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache=Path(tmp);path=cache/'split.csv'
            with path.open('w',newline='') as f:
                fields=['sha256','source_document','document_component','partition','benchmark_status','style'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
                for i,part in enumerate(('reference','validation','test'),1): w.writerow(dict(sha256=f'{i:064x}',source_document=f'd{i}',document_component=f'g{i}',partition=part,benchmark_status='ELIGIBLE',style='BAH' if i<3 else 'SECRET'))
            profile={'split_sha256':c.sha(path)};profile['profile_sha256']=hashlib.sha256(json.dumps(profile,sort_keys=True).encode()).hexdigest();(cache/'embedding_profile.json').write_text(json.dumps(profile))
            matrix,summary=a.mmm_audit(cache);self.assertEqual(summary['reference'],1);self.assertEqual(summary['validation'],1);self.assertTrue(all(r['partition']!='test' for r in matrix));self.assertTrue(all(r['verified']==0 for r in matrix))


if __name__=='__main__': unittest.main()
