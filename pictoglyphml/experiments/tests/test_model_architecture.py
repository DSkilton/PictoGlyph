import json
import tempfile
import unittest
from pathlib import Path
from pictoglyphml.reporting.model_architecture import describe


class ArchitectureTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'config.json'
        self.data = {'model_type': 'siglip2', 'vision_config': {'hidden_size': 768, 'intermediate_size': 3072, 'num_hidden_layers': 12, 'num_attention_heads': 12, 'patch_size': 16, 'num_channels': 3, 'hidden_act': 'gelu_pytorch_tanh', 'num_patches': 256}}

    def describe(self, **kwargs):
        self.path.write_text(json.dumps(self.data)); return describe(self.path, **kwargs)

    def test_dimensions(self):
        r = self.describe(); self.assertEqual(r['encoder_mlp'], [768, 3072, 768]); self.assertEqual(r['vision']['attention_head_dimension'], 64); self.assertEqual(r['vision']['flattened_rgb_patch'], 768)
        self.assertEqual(r['output_dimension'], 768); self.assertEqual(len(r['config_sha256']), 64)
        self.assertEqual(r['configuration_origin'], 'OPERATOR_SUPPLIED_NOT_REVISION_VERIFIED')

    def test_pinned_provenance(self):
        self.assertEqual(self.describe(pinned_cache=True)['configuration_origin'], 'PINNED_LOCAL_HUB_CACHE')

    def test_reject_wrong_architecture(self):
        self.data['vision_config']['num_hidden_layers'] = 24
        with self.assertRaises(ValueError): self.describe()

    def test_reject_disabled_pooling(self):
        self.data['vision_config']['vision_use_head'] = False
        with self.assertRaises(ValueError): self.describe()

    def test_reject_bad_attention(self):
        self.data['vision_config']['num_attention_heads'] = 11
        with self.assertRaises(ValueError): self.describe()
