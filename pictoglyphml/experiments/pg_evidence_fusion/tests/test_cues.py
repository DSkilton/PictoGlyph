import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from pictoglyphml.experiments.pg_evidence_fusion import cues


def fixture(folder, swap=False):
    rows, names = [], []
    with ZipFile(folder/'cues.zip', 'w') as archive:
        for index in range(8):
            group = f'g{index}'
            split = 'train' if index < 6 else 'validation'
            ids, sequences = [], []
            for i, text in enumerate(('αβα', 'γβγ')):
                identity = f'{group}-{i}'
                ids.append(identity)
                sequences.append(list(text))
                target = ('son', 'city')[i ^ int(swap and split == 'validation')]
                names.append(f'edition/{identity}.xml')
                archive.writestr(names[-1], f'<TEI><div type="edition" subtype="primary" xml:lang="grc">{text}</div>'
                                  f'<div type="translation" xml:lang="en"><p>{target}</p></div></TEI>')
            rows.append(dict(group=group, split=split, ids=ids, tokens=list('αβαγβγ'), sequences=sequences, sequence_ids=ids))
    return names, rows[:6], rows[6:]


class CueTests(unittest.TestCase):
    def test_replay_and_held_translations_do_not_select_experts(self):
        runs = []
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for swap in (False, True):
                names, train, val = fixture(root, swap)
                folder = root/str(swap)
                folder.mkdir()
                (folder/'small').mkdir()
                with patch.object(cues.isicily, '_verified', return_value=names):
                    prior = cues.semantics.run(train, val, 17, root/'cues.zip', include_bridge=True)['P18b']
                    run = cues.run(train, val, root/'cues.zip', 17, folder)
                    small = cues.run(train[:2], val, root/'cues.zip', 17, folder/'small')
                json.dumps(run, allow_nan=False)
                for phase in ('P22', 'P23'):
                    self.assertEqual(run[phase]['status'], 'COMPLETE')
                    for row in (run[phase], small[phase]):
                        self.assertEqual(row['validation_keys_sha256'], prior['validation_keys_sha256'])
                for key, value in prior['methods'].items():
                    self.assertEqual(run['P22']['methods'][key], value)
                self.assertEqual(small['P23']['status'], 'BLOCKED_DATA')
                self.assertEqual(run['P23']['routes']['kinship']['folds'], 5)
                self.assertEqual(run['P23']['routes']['kinship']['choice'], cues.MIX)
                self.assertEqual(run['P23']['paired_group_delta']['ci95'], [0., 0.])
                with (folder/'cue-scores.csv').open(encoding='utf8') as f:
                    records = list(csv.DictReader(f))
                self.assertEqual(len(records), 4*len(cues.TOPICS))
                for row in records:
                    self.assertEqual(float(row[cues.MIX]), .75*float(row['sequence'])+.25*float(row['damaged']))
                    row.pop('present')
                runs.append((run['P23']['routes'], records))
                self.assertEqual(run['P23']['value'], float(not swap))
        self.assertEqual(runs[0], runs[1])

    def test_group_resampling_respects_tied_auc_pairs(self):
        truth = np.array([[False], [True], [False], [True]])
        queries = [('a',), ('a',), ('b',), ('b',)]
        result = cues._interval(queries, truth, truth.astype(float), np.zeros(truth.shape), 17)
        self.assertEqual(result['valid_draws'], 10000)
        self.assertEqual(result['ci95'], [.5, .5])

    def test_whole_training_groups_held_out_in_each_inner_fold(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            names, train, val = fixture(root)
            with patch.object(cues.isicily, '_verified', return_value=names), patch.object(cues, '_readings', wraps=cues._readings) as calls:
                cues.run(train, val, root/'cues.zip', 17, root)
            held = []
            for call in calls.call_args_list[1:]:
                bank, subset, queries, _ = call.args
                groups = {r['group'] for r in subset}
                self.assertFalse(groups & {r['group'] for r in bank})
                self.assertEqual(groups, {q[0] for q in queries})
                held.extend(groups)
            self.assertCountEqual(held, [r['group'] for r in train])

    def test_intact_scores_are_reference_only(self):
        fit = [('a','a','αα','son'),('b','b','ββ','city')]
        readings = {key:['αα','ββ'] for key in ('clean','damaged',*cues.REPAIRS)}
        before = cues._predict(fit, readings, 17, True)
        readings['clean'].reverse()
        after = cues._predict(fit, readings, 17, True)
        self.assertFalse(np.array_equal(before.pop('clean'), after['clean']))
        for key in before:
            np.testing.assert_array_equal(before[key], after[key])

    def test_reserved_duplicates_and_missing_anchors(self):
        row = dict(group='a', ids=['1'], split='train')
        for other in (dict(row, split='test'), dict(row, split='validation'), dict(row, split='validation', group='b')):
            with self.assertRaises(ValueError):
                cues.run([row], [other], None, 17, None)
        blocked = cues._evaluate([], [], [], [], 17, None)
        self.assertTrue(all(d['status'] == 'BLOCKED_DATA' for d in blocked.values()))
