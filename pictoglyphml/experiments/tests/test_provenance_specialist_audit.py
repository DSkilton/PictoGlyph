import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pictoglyphml.provenance.files import encode, sha256
from pictoglyphml.provenance.specialist_audit import audit_specialist


class SpecialistAuditTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.roots = [self.root / 'first/experiments', self.root / 'second/experiments']
        self.report = self.root / 'specialist_evidence.json'
        self.runs = {}

    def add(self, kind, files, rows, folder='case-1', annotations=False, copies=1):
        paths = [root.parent / 'annotations' if annotations else root for root in self.roots[:copies]]
        for path in paths:
            (path / folder).mkdir(parents=True)
            for name, data in files.items():
                (path / folder / name).write_bytes(data)
        self.runs[kind] = dict(folder=folder, source_path='private/ignore', rows=rows,
                               source_sha256={name: sha256(data) for name, data in files.items()})

    def audit(self):
        data = encode(dict(schema=1, runs=self.runs))
        self.report.write_bytes(data)
        result = audit_specialist(self.report, self.roots)
        self.assertEqual(result['sha256'], sha256(data))
        self.assertNotIn('private', str(result))
        self.assertNotIn(str(self.root), str(result))
        return result

    def views(self, test=0):
        files = {'summary.json': encode(dict(status='DEVELOPMENT_VALIDATION_ONLY')),
                 'summary.csv': b'method,cohort,support,queries,mrr,top_1\nx,all,1,10,0.8,0.7\n',
                 'augmentation_audit.json': encode(dict(validation_augmented=0, test_augmented=test))}
        row = dict(method='x', cohort='all', support=1, queries=10, mrr=0.8, top_1=0.7)
        self.add('views', files, [row], copies=2)
        return files, row

    def test_matching_copies_count_once_and_changed_rows_are_rejected(self):
        files, row = self.views()
        files.pop('augmentation_audit.json')
        files['summary.json'] = encode(dict(status='DEVELOPMENT_VALIDATION_ONLY', primary_gallery='original_gallery',
                                             secondary_gallery='pooled_gallery'))
        files['configuration.json'] = b'{}'
        self.add('augmentation_training', files, [row.copy()], folder='training')
        result = self.audit()
        self.assertEqual((result['verified_files'], result['verified_rows']), (6, 2))
        self.assertEqual(result['runs']['views']['copies'], 2)
        row['mrr'] = 0.95
        self.assertEqual(self.audit()['runs']['views']['status'], 'mismatch')

    def test_divergent_copy_invalidates_the_run(self):
        self.views()
        (self.roots[1] / 'case-1/summary.csv').write_bytes(b'changed')
        result = self.audit()
        self.assertEqual((result['verified_files'], result['verified_rows']), (2, 0))
        self.assertEqual(result['runs']['views']['status'], 'mismatch')

    def test_gate_uses_largest_expert_set_and_only_the_correct_policy(self):
        files = {'report.json': encode(dict(status='COMPLETE', test_evaluated=False)),
                 'subset-comparison.csv': (
                     b'expert_count,quality_policy,subset,method,fraction,accuracy,balanced_accuracy,macro_f1,oracle_accuracy\n'
                     b'1,image-and-availability,a,x,0,1,1,1,1\n2,other,b,x,0,1,1,1,1\n'
                     b'2,image-and-availability,c,x,0.2,0.9,0.8,0.7,1\n')}
        self.add('gate', files, [dict(subset='c', method='x', fraction=0.2, accuracy=0.9, balanced_accuracy=0.8,
                                      macro_f1=0.7, oracle_accuracy=1.0)], annotations=True)
        self.assertEqual(self.audit()['verified_rows'], 1)
        self.runs['gate']['folder'] = 'unavailable'
        self.assertEqual(self.audit()['runs']['gate']['status'], 'incomplete')

    def test_both_expert_formats(self):
        keys = ('top_1', 'top_5', 'top_10', 'mrr', 'macro_top_1')
        aggregate = {name: {k: dict(mean=0.75, std=0.1) for k in keys} for name in ('dense', 'moe')}
        rows = [dict(method=name, metric=k, **values) for name, scores in aggregate.items() for k, values in scores.items()]
        self.add('moe', {'summary.json': encode(dict(partition='validation', aggregate=aggregate)),
                         'configuration.json': b'{}'}, rows)
        self.assertEqual(self.audit()['verified_rows'], 10)
        metrics = dict(all_queries=dict(queries=4, **dict.fromkeys(keys[:-1], 0.75)), macro_top_1_supported=0.5)
        learned = dict.fromkeys(('metrics', 'equal_gate_ablation_metrics', 'rgb_expert_metrics', 'shape_expert_metrics'), metrics)
        data = dict(models=dict(learned=learned, uniform=dict(metrics=metrics)), test_vectors_loaded=False,
                    training_completed=True, partition='validation', query_images=4)
        names = ('uniform', 'learned', 'equal_gate_ablation', 'rgb_expert', 'shape_expert')
        rows = [dict(method=name, metric=k, mean=0.5 if k == keys[-1] else 0.75, std=None) for name in names for k in keys]
        self.add('moe', {'summary.json': encode(data)}, rows, folder='mmm-moe-v1')
        self.assertEqual(self.audit()['verified_rows'], 25)

    def test_test_augmentation_denies_verification(self):
        self.views(test=1)
        self.assertEqual(self.audit()['runs']['views']['status'], 'protected')

    def test_rejects_paths_outside_allowlist_and_reparse_points(self):
        self.views()
        run = self.runs['views']
        for name in ('../private', '..', r'C:\private', '/private'):
            run['folder'] = name
            self.assertEqual(self.audit()['runs']['views']['status'], 'mismatch')
        run['folder'] = 'case-1'
        original = Path.lstat
        with patch.object(Path, 'lstat', lambda path: type('Stat', (), {'st_mode': 0, 'st_file_attributes': 1024})()
                          if path.name == 'case-1' else original(path)):
            self.assertEqual(self.audit()['runs']['views']['status'], 'mismatch')
        run['source_sha256']['../private'] = 'a' * 64
        self.assertEqual(self.audit()['runs']['views']['status'], 'mismatch')
