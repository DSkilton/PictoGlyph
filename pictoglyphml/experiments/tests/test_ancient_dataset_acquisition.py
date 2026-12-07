"""Test repository identity, licensing, file integrity and filename checks without networking."""
import hashlib
import tempfile
import unittest
from pathlib import Path
from pictoglyphml.experiments.ancient_dataset_acquisition import build_plan, verify, safe_name


class AcquisitionTests(unittest.TestCase):
    def test_zenodo(self):
        data=b'abc'; checksum=hashlib.md5(data).hexdigest()
        record={'id':17949595,'metadata':{'access_right':'open','license':{'id':'cc-by-nc-4.0'}},'files':[{'key':'sample.tar.gz','size':3,'checksum':'md5:'+checksum}]}
        p=build_plan('ebl-annotated-signs-2025',lambda _:record)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'sample.tar.gz';path.write_bytes(data)
            self.assertEqual(verify(path,p['files'][0]),hashlib.sha256(data).hexdigest())
            path.write_bytes(b'xyz')
            with self.assertRaises(ValueError):verify(path,p['files'][0])
        record['metadata']['license']={}
        with self.assertRaises(ValueError):build_plan('ebl-annotated-signs-2025',lambda _:record)

    def test_dataverse(self):
        record={'data':{'persistentId':'doi:10.11588/DATA/8TCR5C','latestVersion':{'versionState':'RELEASED','versionNumber':1,'versionMinorNumber':0,'license':{'uri':'https://creativecommons.org/licenses/by-sa/4.0/'},'files':[{'label':'data.zip','restricted':False,'dataFile':{'id':123,'filename':'data.zip','filesize':3,'checksum':{'type':'MD5','value':'0'*32}}}]}}}
        p=build_plan('maicubeda-ht',lambda _:record)
        self.assertEqual(p['files'][0]['name'],'123-data.zip')
        record['data']['latestVersion']['files'][0]['restricted']=True
        with self.assertRaises(ValueError):build_plan('maicubeda-ht',lambda _:record)

    def test_paths(self):
        for name in ('../x','/tmp/x','a\\b','CON.txt','file.','x:y'):
            with self.assertRaises(ValueError):safe_name(name)
