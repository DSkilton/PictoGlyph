import json
import tempfile
import unittest
from pathlib import Path

from pictoglyphml.provenance.files import encode
from pictoglyphml.provenance.fusion_audit import audit_fusion


class FusionAuditTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.folder = self.root / 'seed-5'
        self.arm = self.folder / 'image_only'
        self.arm.mkdir(parents=True)
        self.config = {'reference': 2, 'validation': 2, 'classes': ['A', 'B'], 'seeds': [5],
                       'implementation_sha256': '0' * 64, 'alignment_eligible': False,
                       'distinct_present_metadata_reference': 0}
        self.index = [{'id': str(i), 'revision_sha256': str(i) * 64, 'label': label,
                       'group': str(i // 2), 'partition': 'reference' if i < 2 else 'validation'}
                      for i, label in enumerate('ABAZ')]
        scores = {'top_1': 0.5, 'top_5': 0.5, 'top_10': 0.5, 'mrr': 0.5, 'macro_top_1': 0.5}
        aggregate = {'image_only': {key: {'mean': value, 'std': 0.0} for key, value in scores.items()}}
        run = {'image_only': dict(scores, queries=2, unsupported=1, top_score_tied_queries=0)}
        skipped = {name: 'no context' for name in ('context_only', 'aligned_fusion', 'shuffled_context',
                                                  'direct_concat', 'gated_fusion', 'learned_fusion')}
        self.summary = {'reference': 2, 'validation': 2, 'partition': 'development_validation',
                        'per_seed': [run], 'classifier_per_seed': [run], 'aggregate': aggregate,
                        'classifier_aggregate': aggregate, 'skipped': skipped}
        (self.root / 'configuration.json').write_bytes(encode(self.config))
        (self.root / 'vector_index.json').write_bytes(encode(self.index))
        (self.folder / 'comparison.json').write_bytes(encode({'cosine': run, 'classifier': run}))
        self.ranks = [{'id': row['id'], 'label': row['label'], 'first_rank': 1 if row['label'] == 'A' else None,
                       'candidates': [{'label': 'A', 'score': 0.7}, {'label': 'B', 'score': 0.2}]}
                      for row in self.index[2:]]
        (self.arm / 'rankings.jsonl').write_bytes(b''.join(map(encode, self.ranks)))

    def test_both_metric_families_and_unsupported_queries(self):
        report = audit_fusion(self.root, self.summary)
        self.assertEqual(report['status'], 'verified')
        self.assertEqual(report['metrics_checked'], 10)
        self.assertEqual(report['unsupported_queries'], 1)
        self.assertEqual(report['ranking_queries_checked'], 2)
        self.assertEqual(report['files_checked'], 4)

    def test_rejects_inconsistent_rank_without_exposing_content(self):
        self.ranks[0]['id'] = 'private-value'
        (self.arm / 'rankings.jsonl').write_bytes(b''.join(map(encode, self.ranks)))
        report = audit_fusion(self.root, self.summary)
        self.assertEqual(report['status'], 'mismatch')
        self.assertNotIn('private-value', json.dumps(report))

    def test_rejects_changed_aggregate(self):
        self.summary['aggregate']['image_only']['mrr']['mean'] = 0.6
        self.assertEqual(audit_fusion(self.root, self.summary)['status'], 'mismatch')

    def test_missing_rankings_leave_verification_incomplete(self):
        (self.arm / 'rankings.jsonl').unlink()
        self.assertEqual(audit_fusion(self.root, self.summary)['status'], 'incomplete')

    def test_parent_declarations_are_compared_and_provisional_status_is_retained(self):
        child = self.root / 'fusion_metadata'
        child.mkdir()
        self.config['neighbour_dimension'] = 0
        (child / 'configuration.json').write_bytes(encode(self.config))
        (child / 'vector_index.json').write_bytes(encode(self.index))
        self.folder.rename(child / self.folder.name)
        preparation = {'status': 'provisional', 'source_hashes': {'features': 'b' * 64},
                       'parameters': {'seeds': [5]}, 'eligible_targets': 4, 'training_approved': False}
        (self.root / 'preparation.json').write_bytes(encode(preparation))
        (self.root / 'summary.json').write_bytes(encode(dict(preparation, modality_fusion={'metadata': self.summary})))
        provenance = {'parent_source_hashes': preparation['source_hashes'], 'data_status': preparation['status'],
                      'learning_implementation_sha256': self.config['implementation_sha256']}
        (self.root / 'fusion_provenance.json').write_bytes(encode(provenance))
        result = audit_fusion(child, self.summary)
        self.assertEqual(result['status'], 'verified')
        self.assertTrue(any('approval' in message for message in result['warnings']))
        provenance['learning_implementation_sha256'] = 'f' * 64
        (self.root / 'fusion_provenance.json').write_bytes(encode(provenance))
        self.assertEqual(audit_fusion(child, self.summary)['status'], 'mismatch')

    def test_recomputes_scores_even_if_first_rank_and_candidate_list_agree(self):
        self.ranks[0]['first_rank'] = 2
        self.ranks[0]['candidates'] = [{'label': 'B', 'score': 0.6}, {'label': 'A', 'score': 0.4}]
        (self.arm / 'rankings.jsonl').write_bytes(b''.join(map(encode, self.ranks)))
        result = audit_fusion(self.root, self.summary)
        self.assertEqual(result['status'], 'mismatch')
        self.assertIn('Recomputed', result['issues'][0])

    def test_rejects_leakage_and_held_out_partition(self):
        for change in ({'partition': 'test'}, {'group': '0'}, {'context_ids': ['1']}):
            index = [*self.index[:-1], dict(self.index[-1], **change)]
            (self.root / 'vector_index.json').write_bytes(encode(index))
            self.assertEqual(audit_fusion(self.root, self.summary)['status'], 'mismatch')
