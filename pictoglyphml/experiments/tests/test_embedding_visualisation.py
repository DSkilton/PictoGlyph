"""Check vector provenance, sampling and projection behaviour."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
from pictoglyphml.experiments import embedding_visualisation as e


class EmbeddingTests(unittest.TestCase):
    def test_training_scope(self):
        with self.assertRaisesRegex(ValueError,'non-training'):
            e.read_vectors(b'row_id,partition,v0,v1\na,test,1,2\n', ['v0','v1'],'train')

    def test_source_checksum(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'vectors.csv'
            path.write_text('row_id,partition,v0,v1\n'+''.join(f'{i},train,{i},{i*i}\n' for i in range(5)))
            output = Path(tmp)/'source'
            e.prepare(path,output,'synthetic fixture','train')
            rows,values,*_ = e.load_source(output)
            self.assertEqual(values.shape,(5,2))
            (output/'vectors.csv').write_text('tampered')
            with self.assertRaisesRegex(ValueError,'checksum'):
                e.load_source(output)

    def test_projection_sample(self):
        values = np.random.default_rng(2).normal(size=(20,4))
        indices,maps,details = e.project(values,limit=10,use_umap=False)
        self.assertEqual(len(set(indices)),10)
        self.assertEqual(maps['tsne'].shape,(10,2))
        self.assertTrue(np.isfinite(maps['tsne']).all())
        self.assertEqual(details['umap_status'],'DISABLED')
