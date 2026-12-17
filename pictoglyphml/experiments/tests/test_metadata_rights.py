import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from pictoglyphml.experiments import metadata_rights as m

class MetadataRightsTest(unittest.TestCase):
    def test_hieratic_hint_not_verified(self):
        row={'collection':'hieratic-papyrus-dataverse','path':'scripts/hieratic/Moller/Thebes/Sinuhe B/T14_0005.png','source_row_metadata':{'region':'Unknown','style':'MED'}}
        values=m.candidates(row,{})
        self.assertIn(('region','Thebes','UNVERIFIED_PATH_HINT'),[(v['field'],v['value'],v['basis']) for v in values])
        self.assertIn(('gardiner_label','T14','UNVERIFIED_PATH_HINT'),[(v['field'],v['value'],v['basis']) for v in values])
        self.assertFalse(any(v['value']=='Unknown' for v in values))
    def test_source_permission_requires_explicit_matching_checksum(self):
        with TemporaryDirectory() as d:
            root=Path(d); data=b'fixture archive'; file=root/'hhd_dataset.zip';file.write_bytes(data)
            entry={'collection':'hhd-hebrew-v2','path':file.name,'sha256':hashlib.sha256(data).hexdigest(),'decision':'PENDING'}
            registry={'entries':[entry]};m.expand_registry(registry,root,[],'');self.assertEqual(entry['decision'],'PENDING')
            result=m.expand_registry(registry,root,['hhd-hebrew-v2'],'DS');self.assertEqual(result[0]['status'],'CHECKSUM_OR_SOURCE_BLOCKED');self.assertEqual(entry['decision'],'PENDING')
            release={**m.RELEASES['hhd-hebrew-v2'],'published_md5':hashlib.md5(data).hexdigest()}
            with patch.dict(m.RELEASES,{'hhd-hebrew-v2':release}):
                self.assertEqual(m.expand_registry(registry,root,['hhd-hebrew-v2'],'DS')[0]['status'],'APPROVED_LOCAL')
            self.assertEqual(entry['approved_by'],'DS')
    def test_restrictive_license_not_automatically_approved(self):
        with self.assertRaises(ValueError):m.expand_registry({'entries':[]},Path('.'),['persian-mphd'],'DS')
    def test_preserve_original_files_and_conflicting_evidence(self):
        with TemporaryDirectory() as d:
            base=Path(d);root=base/'data';root.mkdir();pack=base/'pack';pack.mkdir();manifest={'status':'REVIEW_QUEUE_NOT_TRAINING','records':[{'record_id':'a','collection':'example','image_sha256':'a'*64,'path':'example.png','width':10,'height':10,'source_row_metadata':{'style':'MED'}}]};raw=json.dumps(manifest).encode();(pack/'manifest.json').write_bytes(raw);sha=hashlib.sha256(raw).hexdigest()
            reviews={'manifestSha256':sha,'reviews':[{'recordId':'a','decision':'SINGLE_SIGN','geometry':{'x':0,'y':0,'width':10,'height':10},'context':{'style':'SPL'},'contextEvidence':'review citation'}]};(pack/'reviews.json').write_text(json.dumps(reviews));reg=base/'registry.json';reg.write_text(json.dumps({'manifestSha256':sha,'entries':[]}));before=reg.read_bytes();report=m.run(pack,root,reg,base/'output');self.assertEqual(report['records'],1);self.assertEqual(report['issues'],1);self.assertEqual(reg.read_bytes(),before);self.assertEqual((pack/'manifest.json').read_bytes(),raw)

if __name__=='__main__': unittest.main()
