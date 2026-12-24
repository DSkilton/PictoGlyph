import tempfile
import unittest
from pathlib import Path

from pictoglyphml.provenance.files import encode, read, sha256
from pictoglyphml.provenance.recognition_audit import audit_recognition


class RecognitionAuditTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / 'cases').mkdir()
        jobs, hashes, comparisons = {}, {}, []
        for ratio in (0.4, 0.25, 0.6):
            for seed in (17, 42):
                name = f'cnn-steps1-s{seed}'
                jobs[name] = sha256(name.encode())
                scores = dict(n=4, clean_top1=0.75, damaged_top1=0.5, top1=0.5, fixed=1, broken=1, delta_pp=0.0)
                row = dict(model='cnn', train_steps=1, steps=1, ratio=ratio, name=name, seed=seed, **scores,
                           supported=3, top5=0.75, clean_top5=0.75, damaged_top5=0.75, by_group={'private': scores},
                           predictions=dict(truth=[0, 0, 1, -1], clean=[0, 0, 1, 0], damaged=[1, 0, 1, 0], restored=[0, 1, 1, 0]),
                           replay=dict(masked_pixels=21, target_ink_pixels=9, masked_mae=0.2, saved_mae=0.2, mae_difference=0.0))
                filename = f'{len(hashes) + 1:03d}.json'
                (self.root / 'cases' / filename).write_bytes(encode(row))
                hashes[filename] = sha256(encode(row))
            comparisons.append(dict(model='cnn', train_steps=1, steps=1, ratio=ratio, seeds=2, n=4, supported=3,
                                    clean_top1=0.75, damaged_top1=0.5, clean_top5=0.75, damaged_top5=0.75,
                                    min_delta_pp=0.0, max_delta_pp=0.0, positive_seeds=0, mean_top1=0.5,
                                    mean_top5=0.75, mean_fixed=1.0, mean_broken=1.0, mean_delta_pp=0.0))
        run = dict(validation=4, mask_seed=8021, update_seed=91723, reserved_test_evaluated=False, weights=jobs,
                   summaries=jobs, code={'file.py': 'b' * 64}, classifier_sha256='c' * 64, classifier_summary='d' * 64,
                   release_sha256='e' * 64, cohort_sha256='f' * 64, plan_sha256='0' * 64)
        self.progress = dict(status='COMPLETED', total=6, completed=6, reserved_test_evaluated=False, results_sha256=hashes)
        self.summary = dict(status='COMPLETED_DEVELOPMENT', comparisons=comparisons, replay_mae_warnings=[],
                            reserved_test_evaluated=False, evaluation_count=6)
        (self.root / 'run.json').write_bytes(encode(run))
        self.save_progress()

    def save_progress(self):
        (self.root / 'progress.json').write_bytes(encode(self.progress))

    def modify_case(self, change):
        path = self.root / 'cases/001.json'
        row = read(path)[0]
        change(row)
        path.write_bytes(encode(row))
        self.progress['results_sha256'][path.name] = sha256(encode(row))
        self.save_progress()

    def audit(self):
        result = audit_recognition(self.root, self.summary)
        self.assertNotIn('private', str(result))
        self.assertNotIn(str(self.root), str(result))
        return result

    def test_verified_and_read_only(self):
        before = {p: p.read_bytes() for p in self.root.rglob('*.json')}
        result = self.audit()
        self.assertEqual(result['status'], 'verified')
        self.assertEqual((result['seeds'], result['cases'], result['files_checked']), (2, 6, 8))
        self.assertGreater(result['metrics_checked'], 50)
        self.assertEqual(before, {p: p.read_bytes() for p in self.root.rglob('*.json')})

    def test_rejects_recomputed_digest_when_paired_counts_wrong(self):
        self.modify_case(lambda row: row['predictions']['restored'].__setitem__(0, 1))
        self.assertEqual(self.audit()['status'], 'mismatch')

    def test_rejects_changed_group_and_changed_baseline(self):
        self.modify_case(lambda row: row['by_group']['private'].update(fixed=0, broken=0))
        self.assertEqual(self.audit()['status'], 'mismatch')
        self.modify_case(lambda row: row['by_group']['private'].update(fixed=1, broken=1))
        self.modify_case(lambda row: row['predictions'].update(clean=[0, 0, 1, 1]))
        self.assertEqual(self.audit()['status'], 'mismatch')

    def test_rejects_missing_job_duplicate_seed_and_unmatched_aggregate(self):
        self.modify_case(lambda row: row.update(seed=42, name='cnn-steps1-s42'))
        self.assertEqual(self.audit()['status'], 'mismatch')
        self.modify_case(lambda row: row.update(seed=17, name='cnn-steps1-s17'))
        self.summary['comparisons'][0]['mean_top5'] = 0.8
        self.assertEqual(self.audit()['status'], 'mismatch')
        self.summary['comparisons'].pop(0)
        self.assertEqual(self.audit()['status'], 'mismatch')

    def test_detects_unrecorded_drift(self):
        self.modify_case(lambda row: row['replay'].update(saved_mae=0.19, mae_difference=0.01))
        self.assertEqual(self.audit()['status'], 'mismatch')
        self.summary['replay_mae_warnings'] = ['cnn-steps1-s17 at 0.4/steps1']
        result = self.audit()
        self.assertEqual(result['status'], 'verified')
        self.assertIn('drift', str(result['warnings']))

    def test_stops_before_cases_if_protected_or_incomplete(self):
        self.progress.update(status='PAUSED')
        self.save_progress()
        self.assertEqual(self.audit()['status'], 'incomplete')
        self.progress.update(status='COMPLETED', reserved_test_evaluated=True)
        self.save_progress()
        result = self.audit()
        self.assertEqual((result['status'], result['files_checked']), ('protected', 2))

    def test_detects_modified_case_and_missing_case(self):
        path = self.root / 'cases/001.json'
        path.write_bytes(path.read_bytes() + b' ')
        self.assertEqual(self.audit()['status'], 'mismatch')
        path.unlink()
        self.assertEqual(self.audit()['status'], 'incomplete')

    def test_never_follows_ledger_filenames(self):
        ledger = self.progress['results_sha256']
        ledger['../private'] = ledger.pop('001.json')
        self.save_progress()
        result = self.audit()
        self.assertEqual((result['status'], result['files_checked']), ('mismatch', 2))
