import hashlib
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from pictoglyphml.experiments import pg_multiscript_explorer as e


class ExplorerTests(unittest.TestCase):
    def fixture(self, folder, name, indices, rows_reversed=False, profile_override=None):
        run = folder / name
        run.mkdir()
        profile = {key:'fixture' for key in e.PROFILE_FIELDS}
        profile.update(model=e.MODEL, revision=e.REVISION, encoder_sha256='a'*64)
        profile.update(profile_override or {})
        rows = [dict(record_id=f'{name}-{i}', image_sha256=hashlib.sha256(str(i).encode()).hexdigest(), collection=name, kind='image', path=f'{i}.png', partition='unassigned', training_approved=False, canonical_observation=False) for i in indices]
        matrix = np.eye(768, dtype=np.float32)[indices]
        np.savez(run/'embeddings.npz', record_ids=np.array([r['record_id'] for r in rows]), vectors=matrix)
        (run/'observations.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in (rows[::-1] if rows_reversed else rows)))
        (run/'summary.json').write_text(json.dumps(dict(status='EXPLORATORY_ARCHIVE_IMAGE_EMBEDDINGS',training_approved=False,records=len(rows),protocol={'profile':profile,'root':str(folder/'data')})))
        return run

    def test_alignment_deduplication_and_neighbours(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            a=self.fixture(root,'a',[0,1,2],True)
            b=self.fixture(root,'b',[2,3,4])
            rows,x,profile,sources,dups=e.load_runs([b,a])
            self.assertEqual(len(rows),5)
            self.assertEqual(len(dups),1)
            self.assertEqual(rows[0]['record_id'],'a-0')
            np.testing.assert_array_equal(x,np.eye(768,dtype=np.float32)[:5])
            matches=e.neighbour_lists(x,rows,k=2)
            self.assertNotIn(0,[i for i,_ in matches[0]['all']])
            self.assertTrue(all(rows[i]['collection']=='b' for i,_ in matches[0]['other_collection']))

    def test_reject_profile_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            a=self.fixture(root,'a',[0,1,2])
            b=self.fixture(root,'b',[2,3,4],profile_override={'torch':'changed'})
            with self.assertRaisesRegex(ValueError,'Incompatible'):
                e.load_runs([a,b])

    def test_reject_id_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=self.fixture(Path(tmp),'a',[0,1,2,3])
            np.savez(run/'embeddings.npz',record_ids=np.array(['a-0','a-1','a-2','wrong']),vectors=np.eye(768,dtype=np.float32)[:4])
            with self.assertRaisesRegex(ValueError,'Record ID mismatch'):
                e.load_runs([run])

    def test_safe_json(self):
        encoded=e.safe_json({'name':'</script><script>alert(1)</script>'})
        self.assertNotIn('<',encoded)
        self.assertEqual(json.loads(encoded)['name'],'</script><script>alert(1)</script>')

    def test_nested_thumbnail_and_hash_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); output=root/'out'; output.mkdir()
            im=io.BytesIO(); Image.new('RGB',(10,20),'red').save(im,format='PNG'); data=im.getvalue()
            inner=io.BytesIO()
            with zipfile.ZipFile(inner,'w') as z: z.writestr('sample.png',data)
            with zipfile.ZipFile(root/'outer.zip','w') as z: z.writestr('train.zip',inner.getvalue())
            good=dict(record_id='good',source_root=str(root),path='outer.zip',kind='zip',image_sha256=hashlib.sha256(data).hexdigest(),source_row_metadata={'nested_archive_member':'train.zip','nested_archive_offset':0,'nested_image_member':'sample.png','archive_member_offset':0})
            bad={**good,'record_id':'bad','image_sha256':'0'*64}
            issues=e.thumbnails([good,bad],output)
            self.assertEqual(len(issues),1)
            self.assertTrue((output/good['thumbnail']).exists())
            self.assertNotIn('thumbnail',bad)

    def test_cpu_explorer_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); run=self.fixture(root,'a',list(range(12)))
            result=e.run([run],root/'explorer',skip_umap=True)
            self.assertEqual(result['records'],12)
            self.assertEqual(len(result['projections']),4)
            self.assertTrue((root/'explorer'/'index.html').exists())
            self.assertTrue((root/'explorer'/'plotly.min.js').stat().st_size>1000)


if __name__=='__main__':
    unittest.main()
