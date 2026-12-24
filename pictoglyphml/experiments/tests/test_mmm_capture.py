import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from pictoglyphml.experiments import mmm_context_ranking as context, mmm_context_sensitivity as sensitivity
from pictoglyphml.provenance.capture import verify_capture
from pictoglyphml.provenance.mmm_audit import audit_mmm


def _moe_module():
    nn = SimpleNamespace(Module=object, functional=None)
    torch = SimpleNamespace(nn=nn, __version__='synthetic', use_deterministic_algorithms=lambda *a, **kw: None,
                            save=lambda data, path: path.write_bytes(b'synthetic'))
    data = SimpleNamespace(DataLoader=None, TensorDataset=None)
    spec = spec_from_file_location('synthetic_moe', Path(context.__file__).with_name('mmm_moe.py'))
    module = module_from_spec(spec)
    with patch.dict(sys.modules, {'torch': torch, 'torch.nn': nn, 'torch.utils.data': data}):
        spec.loader.exec_module(module)
    return module


class MMMCaptureTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.output = root / 'output'
        self.manifest = root / 'data' / 'manifest.csv'
        self.manifest.parent.mkdir()
        self.manifest.write_bytes(b'synthetic')
        self.cache = root / 'cache'
        self.cache.mkdir()
        (self.cache / 'split.csv').write_bytes(b'split')
        self.args = self.manifest, self.cache, root / 'audit', self.output
        self.start = self.output / 'provenance' / 'start.json'
        self.finish = self.start.with_name('finish.json')
        rows = []
        vectors = {}
        for partition in ('reference', 'validation', 'test'):
            for i, label in enumerate(('A', 'B')):
                key = partition + label
                rows.append(dict(partition=partition, gardiner_label=label, sha256=sha256(key.encode()).hexdigest(),
                                 style='private_style', source_document=key, relative_path='private/' + key, document_component=key))
                if partition != 'test':
                    for variant in ('shape', 'rgb'):
                        vectors[rows[-1]['sha256'], variant] = np.eye(2, dtype=np.float32)[i]
        self.enterContext(patch.object(context.cached, 'load_inputs', return_value=(rows, {'seed': 17}, 'a' * 64)))
        self.vectors = self.enterContext(patch.object(context.cached, 'load_vectors', return_value=vectors))
        self.enterContext(patch.object(context, 'verify_audit', return_value=({'limitations': []}, 'b' * 64)))
        self.enterContext(patch.dict(sys.modules, {'sklearn.metrics': SimpleNamespace(f1_score=lambda *a, **kw: 1.0)}))
        self.enterContext(redirect_stdout(io.StringIO()))

    def _before_scoring(self):
        self.assertTrue(self.start.is_file())
        self.assertFalse(self.finish.exists())
        return json.loads(self.start.read_bytes())

    def _completed(self, experiment):
        requested = self.vectors.call_args.args[1]
        self.assertEqual({r['partition'] for r in requested}, {'reference', 'validation'})
        start, finish = verify_capture(self.output)
        report = json.loads((self.output / 'summary.json').read_bytes())
        self.assertEqual(audit_mmm(self.output, report)['status'], 'verified')
        self.assertEqual(finish['status'], 'COMPLETED')
        self.assertEqual(finish['artifacts'], {'summary.json': context.mvp.sha(self.output / 'summary.json'), **report['output_hashes']})
        self.assertEqual(start['experiment'], experiment)
        self.assertEqual(start['seeds'], [17])
        self.assertEqual(start['inputs']['vectors'], report['vectors_sha256'])
        self.assertEqual(start['inputs']['manifest'], context.mvp.sha(self.manifest))
        self.assertEqual(start['implementation']['context'], context.mvp.sha(Path(context.__file__)))
        self.assertNotIn('private', json.dumps([start, finish]))
        self.assertNotIn(json.dumps(str(self.output.parent))[1:-1], json.dumps([start, finish]))
        return start, finish

    def test_selection_is_recorded_before_grid_scoring(self):
        score = context.visual_scores

        def checked(*args):
            start = self._before_scoring()
            self.assertEqual(start['selection']['tie_break'], 'smaller_alpha')
            self.assertEqual(start['parameters']['alpha_grid'], list(sensitivity.WEIGHTS))
            return score(*args)

        with patch.object(context, 'visual_scores', side_effect=checked):
            sensitivity.run(*self.args)
        _, finish = self._completed('mmm_context_sensitivity')
        self.assertEqual(finish['results']['selected_alpha'], 0.0)
        self.assertEqual(finish['results']['selected_validation_top_1'], 1.0)

    def test_fixed_weight_is_not_a_selection(self):
        context.run(*self.args)
        start, finish = self._completed('mmm_context_ranking')
        self.assertEqual(start['selection'], {'kind': 'none'})
        self.assertEqual(start['parameters']['alpha'], 0.05)
        self.assertEqual(finish['results']['contextual_top_1'], 1.0)

    def test_capture_precedes_both_expert_fits(self):
        module = _moe_module()

        def fit(*args):
            start = self._before_scoring()
            self.assertEqual(start['parameters']['epochs'], 2)
            model = SimpleNamespace(parameters=lambda: [], state_dict=lambda: {})
            scores = np.eye(2)
            return model, [], scores, np.full((2, 2), 0.5), scores, scores

        with patch.object(module, 'fit', side_effect=fit) as train:
            module.run(*self.args, epochs=2)
        self.assertEqual(train.call_count, 2)
        start, finish = self._completed('mmm_moe')
        self.assertEqual(start['selection'], {'kind': 'none'})
        self.assertEqual(finish['results']['learned_top_1'], 1.0)

    def test_failed_ranking_has_no_success_summary(self):
        with patch.object(context, 'visual_scores', side_effect=ValueError('private details')):
            with self.assertRaises(ValueError):
                context.run(*self.args)
        self.assertFalse((self.output / 'summary.json').exists())
        _, finish = verify_capture(self.output)
        self.assertEqual((finish['status'], finish['results']), ('FAILED', {}))
        self.assertNotIn('private details', self.finish.read_text())
