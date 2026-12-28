import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from pictoglyphml.experiments.pg_extended_research.common import sha
from tools import image_plans as plans


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(TemporaryDirectory())).resolve() / "post-submission"
        self.library, self.graph, self.previous = (self.base / k for k in ("library", "graph", "previous"))
        self.library.mkdir(parents=True)
        (self.library / "configuration.json").write_text("{}")
        self.sources = {"selected": ["hiragana"], "pins": {"configuration": "pin"}}
        for suite in plans.SUITES.values():
            self.enterContext(patch.object(suite, "environment", return_value={"python": "3.11"}))
        self.enterContext(patch.object(plans.images, "sources", return_value=self.sources))
        self.enterContext(patch("pictoglyphml.experiments.pg_image_library.sequence.identity", return_value="ordered"))

    def find(self, phase="123", scope=None):
        return plans.find_saved(self.base, phase, self.library, self.graph, self.previous, scope)

    def save(self, name, phase="123", **overrides):
        output = self.base / name
        output.mkdir()
        plan = plans._settings(self.base, phase, self.library, self.graph, self.previous)
        plan.update(output=str(output), environment={"python": "3.11"}, sources=self.sources, reserved_test_evaluated=False)
        if phase == "123":
            plan.update(sequence="ordered")
        if phase == "131":
            plan.update(decisions=None, scope=plans.decisions.review(self.library, None),
                        index={"sha256": "inventory"}, parquet={"rows": 1}, bullinger={"status": "ABSENT"})
        plan.update(overrides)
        (output / "plan.json").write_text(json.dumps(plan))
        (output / "plan.sha256").write_text(sha(output / "plan.json"))
        return output

    def test_cross_folder_prefers_completed_then_newest(self):
        previous = self.save("manual")
        fresh = self.save("p116-p123-20261228-200000")
        os.utime(previous / "plan.json", times=(1, 1))
        self.assertEqual(self.find(), fresh)
        for arm in ("selected", "full", "sequence", "result"):
            (previous / arm).mkdir()
            (previous / arm / "receipt.sha256").write_text("seen")
        self.assertEqual(self.find(), previous)

    def test_changed_settings_sources_and_code_are_not_matches(self):
        for i, change in enumerate([dict(device="cpu"), dict(epochs=1), dict(resnet18=False), dict(sequence="other"),
                                    dict(graph="other"), dict(sources={"pins": {}}), dict(requested=[]),
                                    dict(environment={}), dict(reserved_test_evaluated=True), dict(panel="four")]):
            self.save(str(i), **change)
        self.assertIsNone(self.find())

    def test_linked_or_corrupt_plan_is_not_adopted(self):
        target = self.save("corrupt")
        (target / "plan.json").write_text("{}")
        linked = self.save("linked")
        (linked / "plan.sha256").rename(self.base / "sidecar")
        (linked / "plan.sha256").symlink_to(self.base / "sidecar")
        (self.base / "alias").symlink_to(linked)
        self.assertIsNone(self.find())

    def test_p115_matches_only_the_requested_streams(self):
        with patch.object(plans.unified, "inputs", return_value=([], {})), patch.object(plans.unified, "_identity", return_value=self.sources):
            self.save("extra", "115", extended=True)
            self.save("other", "115", previous="elsewhere")
            self.assertIsNone(self.find("115"))
            joint = self.save("joint", "115")
            self.assertEqual(self.find("115"), joint)

    def test_no_implicit_local_opt_in_and_no_scope_drift(self):
        scope = self.base / "manual.csv"
        scope.write_text("path,action,evidence\nitem,LOCAL_TRAIN_AND_SCORE,approved\n")
        with patch.object(plans.decisions, "ledger", return_value={"item": {"state": "PENDING"}}):
            plan = self.save("full", "131", decisions=str(scope), scope=plans.decisions.review(self.library, scope))
            self.assertIsNone(self.find("131"))
            self.assertEqual(self.find("131", scope), plan)
            scope.write_text("path,action,evidence\nitem,HOLD,\n")
            self.assertIsNone(self.find("131", scope))
            held = self.save("safe", "131", decisions=str(scope), scope=plans.decisions.review(self.library, scope))
            self.assertEqual(self.find("131"), held)

    def test_different_pretraining_is_not_the_same_job(self):
        for i, change in enumerate([dict(seed=5), dict(local_academic=False), dict(passes=2), dict(library="other")]):
            self.save(str(i), "131", **change)
        self.assertIsNone(self.find("131"))
