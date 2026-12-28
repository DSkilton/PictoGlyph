import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
from fastapi.testclient import TestClient
from onnx import TensorProto, helper
from PIL import Image, ImageDraw

from recogniser_model import Classifier, FORMAT, LIMIT, digest, preprocess
from server import build_app


def jpeg(size=(384,384), blank=False):
    image = Image.new('RGB', size, 'white')
    if not blank:
        ImageDraw.Draw(image).line((40, 40, 300, 300), width=25, fill='red')
    stream = io.BytesIO()
    image.save(stream, 'JPEG')
    return stream.getvalue()


def fixture(folder):
    labels = ['A','B','C']
    weights = folder / 'model.onnx'
    image = helper.make_tensor_value_info('image', TensorProto.FLOAT, [1,3,64,64])
    output = helper.make_tensor_value_info('logits', TensorProto.FLOAT, [1,3])
    nodes = [helper.make_node('ReduceMean',['image'],['logits'],axes=[2,3],keepdims=0)]
    network = helper.make_model(helper.make_graph(nodes,'test',[image],[output]), opset_imports=[helper.make_opsetid('',17)], ir_version=10)
    helper.set_model_props(network, {'labels':json.dumps(labels)})
    onnx.save(network, weights)
    info = {'format':FORMAT,'script':'Hiragana','modelSha256':digest(weights),'checkpointSha256':'a'*64,'releaseSha256':'b'*64,'labels':labels}
    (folder/'model.json').write_text(json.dumps(info))
    return info


class RecogniserTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.info = fixture(self.folder)

    def test_cpu_inference(self):
        image = jpeg()
        x = preprocess(image)
        self.assertEqual(x.shape,(1,3,64,64))
        self.assertEqual(x.dtype,np.float32)
        with TestClient(build_app(self.folder)) as client:
            metadata = client.get('/model').json()
            self.assertEqual(metadata['classes'],3)
            self.assertTrue(metadata['ready'])
            self.assertEqual(metadata['labels'],self.info['labels'])
            self.assertNotIn('checkpointSha256',metadata)
            response = client.post('/predict',content=image,headers={'Content-Type':'image/jpeg'})
            self.assertEqual(response.status_code,200)
            self.assertEqual(response.headers['Cache-Control'],'no-store')
            body = response.json()
            self.assertEqual(body['version'],metadata['version'])
            self.assertEqual(body['candidates'][0]['label'],'A')
            expected = np.exp(x.mean(axis=(0,2,3)))
            np.testing.assert_allclose([item['score'] for item in body['candidates']], np.sort(expected)[::-1]/expected.sum(), atol=1e-6)

    def test_reject_bad_images(self):
        with TestClient(build_app(self.folder)) as client:
            for payload,status in [(b'broken',422),(jpeg((384,200)),422),(jpeg(blank=True),422),(b'a'*(LIMIT+1),413)]:
                response = client.post('/predict',content=payload,headers={'Content-Type':'image/jpeg'})
                self.assertEqual(response.status_code,status)
                self.assertNotIn('candidates',response.json())
            self.assertEqual(client.post('/predict',content=jpeg(),headers={'Content-Type':'image/png'}).status_code,415)

    def test_verify_label_binding_and_weights(self):
        for key,value in [('labels',['X','Y','Z']),('modelSha256','0'*64)]:
            (self.folder/'model.json').write_text(json.dumps({**self.info,key:value}))
            with self.assertRaises(ValueError):
                Classifier(self.folder)


if __name__ == '__main__':
    unittest.main()
