import base64
import hashlib
import io
import unittest

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from app.api.observation_embedding import build_router, profile_for, DIMENSION


class ObservationEmbeddingApiTest(unittest.TestCase):
    def setUp(self):
        self.vector = np.zeros((1, DIMENSION)); self.vector[0, 0] = 1
        self.calls = 0
        self.profile = profile_for({'device': 'test'})
        app = FastAPI()
        app.include_router(build_router(lambda: self.profile, lambda: self.encode, lambda: 'test-token'))
        self.client = TestClient(app)
        self.headers = {'X-PictoGlyph-Import-Token': 'test-token'}
        buf = io.BytesIO(); Image.new('RGB', (20, 29), 'white').save(buf, format='PNG')
        data = buf.getvalue()
        self.payload = {'cropSha256': hashlib.sha256(data).hexdigest(), 'pngBase64': base64.b64encode(data).decode()}

    def encode(self, images):
        self.calls += 1
        self.assertEqual(images[0].size, (20, 29))
        return self.vector

    def test_profile_and_embed(self):
        r = self.client.get('/observations/embedding/profile', headers=self.headers)
        self.assertEqual(r.json(), self.profile); self.assertEqual(self.calls, 0)
        r = self.client.post('/observations/embedding', json=self.payload, headers=self.headers)
        self.assertEqual(r.status_code, 200); self.assertEqual(r.json()['profile'], self.profile)
        self.assertEqual(len(r.json()['vector']), DIMENSION); self.assertEqual(self.calls, 1)

    def test_authentication(self):
        self.assertEqual(self.client.get('/observations/embedding/profile').status_code, 401)
        self.assertEqual(self.client.post('/observations/embedding', json=self.payload).status_code, 401)
        self.assertEqual(self.calls, 0)

    def test_checksum(self):
        self.payload['cropSha256'] = '0'*64
        self.assertEqual(self.client.post('/observations/embedding', json=self.payload, headers=self.headers).status_code, 422)
        self.assertEqual(self.calls, 0)

    def test_invalid_vector(self):
        self.vector[0,0] = 2
        self.assertEqual(self.client.post('/observations/embedding', json=self.payload, headers=self.headers).status_code, 502)

    def test_profile_changes_with_configuration(self):
        self.assertNotEqual(profile_for({'device':'cpu'})['profileKey'], profile_for({'device':'cuda'})['profileKey'])


if __name__ == '__main__': unittest.main()
