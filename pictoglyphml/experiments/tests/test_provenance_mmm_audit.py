import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from pictoglyphml.provenance.mmm_audit import audit_mmm


class MmmAuditTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.csv = (b'relative_path,document,expected_label,predicted_label,rank,supported\n'
                    b'private-a,page,A,A,1,True\nprivate-b,page,B,A,2,True\n')
        self.metrics = {'queries': 2, 'top_1': 0.5, 'top_5': 1.0, 'top_10': 1.0, 'mrr': 0.75}
        self.scores = {'all_queries': self.metrics, 'supported_queries': self.metrics, 'unsupported_queries': 0}
        self.paired = {'overall': {'queries': 2, 'visual_top_1': 0.5, 'context_top_1': 0.5, 'helped': 0, 'harmed': 0}}
        self.summary = {'partition': 'validation', 'test_vectors_loaded': False, 'seed': 9, 'classes': 2,
                        'query_images': 2, 'reference_images': 5, 'output_hashes': {}}

    def save(self, name, data):
        (self.root / name).write_bytes(data)
        self.summary['output_hashes'][name] = hashlib.sha256(data).hexdigest()

    def sensitivity(self):
        rows = [dict(self.metrics, alpha=a, helped=0, harmed=0, paired=self.paired) for a in (0.4, 0.0)]
        self.summary.update(results=rows, selected_alpha=0.0, selected_validation_top_1=0.5,
                            selection_rule='Maximum validation Top-1; ties favour smaller alpha.')
        for i in range(2):
            self.save(f'alpha_{i}_predictions.csv', self.csv)

    def test_ties_favour_smaller_alpha_even_when_it_is_second(self):
        self.sensitivity()
        report = audit_mmm(self.root, self.summary)
        self.assertEqual(report['status'], 'verified')
        self.assertEqual(report['recorded_alpha'], 0.0)
        self.assertEqual(report['prediction_rows_checked'], 4)
        self.assertEqual(report['metrics_checked'], 8)
        self.assertNotIn('private-a', json.dumps(report))
        self.summary['selected_alpha'] = 0.4
        self.assertEqual(audit_mmm(self.root, self.summary)['status'], 'mismatch')

    def test_detects_altered_rank_metric_or_membership_even_with_updated_hash(self):
        self.sensitivity()
        for altered in (self.csv.replace(b'private-b', b'private-a'), self.csv.replace(b'private-b', b'private-c'),
                        self.csv.replace(b'2,True', b'1,True'), self.csv.replace(b'2,True', b'2,False')):
            self.save('alpha_0_predictions.csv', altered)
            self.assertEqual(audit_mmm(self.root, self.summary)['status'], 'mismatch')
        self.save('alpha_0_predictions.csv', self.csv)
        self.summary['results'][0]['mrr'] = 0.7
        self.assertEqual(audit_mmm(self.root, self.summary)['status'], 'mismatch')

    def test_checks_paired_release_totals_by_identity(self):
        self.summary.update(visual=self.scores, contextual=self.scores, paired=self.paired)
        self.save('style_log_lifts.json', b'{}')
        self.save('visual_predictions.csv', self.csv)
        changed = self.csv.splitlines()[0] + b'\nprivate-b,page,B,B,1,True\nprivate-a,page,A,B,2,True\n'
        self.save('contextual_predictions.csv', changed)
        self.assertEqual(audit_mmm(self.root, self.summary)['status'], 'mismatch')
        self.paired['overall'].update(helped=1, harmed=1)
        self.assertEqual(audit_mmm(self.root, self.summary)['status'], 'verified')

    def test_never_follows_an_output_manifest_path(self):
        self.sensitivity()
        self.summary['output_hashes']['../private-name'] = 'f' * 64
        report = audit_mmm(self.root, self.summary)
        self.assertEqual(report['status'], 'mismatch')
        self.assertEqual(report['files_checked'], 0)
        self.assertNotIn('private-name', json.dumps(report))

    def test_missing_file_and_nonvalidation_input(self):
        self.sensitivity()
        (self.root / 'alpha_0_predictions.csv').unlink()
        self.assertEqual(audit_mmm(self.root, self.summary)['status'], 'incomplete')
        self.summary['test_vectors_loaded'] = True
        self.assertEqual(audit_mmm(self.root, self.summary)['status'], 'mismatch')

    def test_experts_verify_weights_and_checkpoint_bytes_without_deserialisation(self):
        learned = {'metrics': self.scores, 'rgb_expert_metrics': self.scores, 'shape_expert_metrics': self.scores,
                   'equal_gate_ablation_metrics': self.scores}
        self.summary.update(models={'uniform': {'metrics': self.scores}, 'learned': learned}, training_completed=True)
        for name in ('uniform', 'learned', 'rgb_expert', 'shape_expert', 'equal_gate_ablation'):
            self.save(name + '_predictions.csv', self.csv)
        self.save('learned.pt', b'not a checkpoint')
        self.save('uniform.pt', b'non-executable bytes')
        self.save('gate_weights.csv', b'relative_path,style,document_component,rgb_weight,shape_weight\n'
                 b'private-a,s,p,0.2,0.8\nprivate-b,s,p,0.4,0.6\n')
        report = audit_mmm(self.root, self.summary)
        self.assertEqual(report['status'], 'verified')
        self.assertEqual(report['files_checked'], 8)
        self.assertEqual(report['prediction_rows_checked'], 10)
        (self.root / 'learned.pt').write_bytes(b'changed')
        self.assertEqual(audit_mmm(self.root, self.summary)['status'], 'mismatch')
