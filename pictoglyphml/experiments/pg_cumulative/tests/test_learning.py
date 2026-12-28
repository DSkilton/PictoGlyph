from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from pictoglyphml.experiments.pg_cumulative import learning
from pictoglyphml.experiments.pg_extended_research.common import json_write, sha
from pictoglyphml.experiments.pg_pattern_research import memory


def example(i, sequence, old=True, train=True):
    return dict(group=f"linear-a:T {i}", split="train" if train else "validation", ordered=True,
                sequences=[list(sequence)], tokens=list(sequence),
                meta=dict(site=memory.SITE if old else "zakros"))


def previous(path):
    rows = [example(0,"ABCAC"), example(1,"AFCH"), example(2,"ADCE",False), example(3,"GFCE",False),
            example(4,"AUC",True,False), example(5,"GXC",False,False)]
    data = {"previous":path, "linear-a":rows}
    directory = path/"P97-full"
    directory.mkdir()
    metrics = memory.run("P97",data,"full","cpu",directory)
    json_write(path/"plan.json", dict(arms=["full"],phases=["P97"]))
    digest = sha(path/"plan.json")
    (path/"plan.sha256").write_text(digest)
    checksums = {p.name:sha(p) for p in directory.iterdir()}
    json_write(directory/"results.json", dict(arm="full",phase="P97",checksums=checksums,
               plan_sha256=digest,rows=metrics,reserved_test_evaluated=False))
    (directory/"results.sha256").write_text(sha(directory/"results.json"))
    return data


class LearningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.work = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.work.cleanup)
        cls.path = Path(cls.work.name)
        cls.data = previous(cls.path)

    def test_all_phases_keep_questions_immutable_and_seal_earlier_models(self):
        old = self.path/"P97-full"
        checks = {p.name:sha(p) for p in old.iterdir()}
        reference = next(r for r in json.loads((old/"results.json").read_text())["rows"]
                         if r["dataset"].endswith("old"))
        for phase, (candidate,baseline) in learning.PRIMARY.items():
            stage = self.path/phase
            stage.mkdir()
            metrics = learning.run(phase,self.data,"full","cpu",stage)
            scores = [m for m in metrics if m["dataset"]==reference["dataset"] and m["metric"]=="equal_parent_top1"]
            self.assertEqual({r["eval_sha256"] for r in scores},{reference["eval_sha256"]})
            self.assertTrue(all(m["n"]==1 and m["value"]==0 for m in metrics))
            self.assertEqual(next(m["control"] for m in scores if m["method"]==candidate),baseline)
            self.assertTrue(any(m["method"]==baseline for m in scores))
            metadata = json.loads((stage/(phase.lower()+".json")).read_text())
            self.assertFalse(metadata["reserved_test_evaluated"])
            records = [json.loads(l) for l in (stage/"predictions.jsonl").read_text().splitlines()]
            self.assertEqual(len(records),2)
            self.assertEqual([r["target"] for r in records],["U","X"])
            if phase=="P104":
                self.assertEqual(len(records[0]["permuted_choices"]),learning.PERMUTATIONS)
            if phase=="P100":
                self.assertTrue(records[0]["sources"]["exact"])
                self.assertFalse(records[1]["sources"]["exact"])
        self.assertEqual(checks,{p.name:sha(p) for p in old.iterdir()})
        self.assertEqual(sha(self.path/"P103/replay.npz"),sha(self.path/"P106/replay.npz"))

    def test_masked_answers_cannot_change_predictions_or_retrieval(self):
        fit, panels, _ = learning._load(self.data,"full","cpu")
        with self.assertRaisesRegex(ValueError,"masked"):
            learning._predict("P101",fit,panels["old"],"old","cpu")
        changed = {side:[(*c[:-1],"A") for c in batch] for side,batch in panels.items()}
        for phase in ["P100","P101","P102","P105"]:
            self.assertEqual(learning._audit(phase,fit,panels,"cpu"),learning._audit(phase,fit,changed,"cpu"))
        with self.assertRaisesRegex(ValueError,"Training examples"):
            learning._predict("P100",fit,[(*fit.earlier[0][:-1],None)],"old","cpu")

    def test_rejects_changed_parent_panel_or_reserved_inputs(self):
        for index in (0,4):
            data = deepcopy(self.data)
            data["linear-a"][index] = example(index,"QKV",True,index==0)
            with self.assertRaisesRegex(ValueError,"lineage|panel"):
                learning._load(data,"full","cpu")
        data = deepcopy(self.data)
        data["linear-a"][1]["split"] = "test"
        with self.assertRaises(ValueError):
            learning._load(data,"full","cpu")
        with tempfile.TemporaryDirectory() as tmp:
            data = previous(Path(tmp))
            (Path(tmp)/"P97-full/p97-checkpoint.npz").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError,"SHA-256"):
                learning._load(data,"full","cpu")

    def test_retrieval_is_parent_weighted_with_tied_neighbours_and_no_unknown_bias(self):
        vocab = ["A","B","C"]
        model = (vocab,torch.ones(7,3,dtype=torch.float64))
        train = [(str(i),0,1,"A","C","B") for i in range(8)]
        train.append(("0",0,3,"A","C","A"))
        panel = [("query",0,1,"A","C",None),("query",0,3,"?","?",None)]
        tied, empty = learning._nearest(model, train, panel, "cpu")
        self.assertEqual(len(tied),8)
        self.assertEqual(len(tied["0"]),2)
        self.assertFalse(empty)
        votes = learning._votes(tied,{"A":0,"B":1,"C":2})
        np.testing.assert_allclose(votes.mean(axis=0),[1/16,15/16,0])

    def test_challenger_needs_unique_winner_after_every_single_parent_drop(self):
        scores = np.array([.7,.3])
        for votes in [[],[[0,1]],[[1,0],[0,1],[0,1]]]:
            np.testing.assert_array_equal(learning._challenge(scores,np.array(votes)),scores)
        decision = learning._challenge(scores,np.array([[1,0],[0,1],[0,1],[0,1]]))
        np.testing.assert_allclose(decision,[.25,.75])

    def test_derangement_preserves_checkpoint_and_sign_set(self):
        source = ["AA","B","C","AB"]
        values = torch.arange(36).reshape(9,4)
        labels,w = learning._scramble((source,values),10401)
        self.assertEqual(sorted(labels),sorted(source))
        self.assertIs(w,values)
        self.assertTrue(all(x!=y for x,y in zip(labels,source)))

    def test_non_regression_uses_weaker_domain_and_reports_uncertainty(self):
        def panel(x):
            return dict(contrasts={"replay_minus_site":dict(delta=x,interval=[x-.02,x+.02])})
        for change, result in ((.03,(True,True)),(.01,(True,False)),(-.01,(False,False))):
            item = learning._retention(dict(old=panel(.2),new=panel(change)))
            self.assertEqual((item["point_non_regression"],item["both_lower_bounds_nonnegative"]),result)
        self.assertEqual(learning._credit(["X","Y"],"Y"),.5)
