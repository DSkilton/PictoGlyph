from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pictoglyphml.experiments.pg_scaling import recall


def row(group, *runs, split="train"):
    return dict(group=f"linear-a:{group}", sequences=[list(r) for r in runs], corpus="linear-a", split=split)


class RecallTests(unittest.TestCase):
    def test_full_matches_first_without_crossing_runs_or_inflating_parent_counts(self):
        rows = [row("1", "abc", "xabcy"), row("2", "ab", "c", "adc"), row("3", "abc")]
        a, b = recall.parallels(rows, "linear-a", ["x", "a"], ["c", "y"])
        self.assertEqual((a["token"], a["occurrences"], a["parents"], a["full_context_hits"]), ("b", 3, 2, 1))
        self.assertEqual((a["examples"][0]["run"], a["examples"][0]["position"]), (2, 3))
        self.assertEqual((b["token"], b["occurrences"], b["full_context_hits"]), ("d", 1, 0))
        self.assertEqual(recall.parallels(rows, "linear-a", ["notseen"], ["c"]), [])

    def test_reject_unsupported_memories(self):
        r = row("a", "abc")
        for rows in ([r, r], [dict(r, split="validation")], [dict(r, split="test")],
                     [dict(r, corpus="indus")], [dict(r, ordered=False)]):
            with self.assertRaises(ValueError):
                recall.parallels(rows, "linear-a", ["a"], ["c"])

    def test_only_training_data_can_change_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "post-submission").mkdir()
            rows = [row(i, "abc" if i % 2 else "adc") for i in range(64)]
            rows.append(row(64, "azc", split="validation"))
            def read(job="full-s17"):
                return recall.recall(root, "pilot", job, "linear-a", ["a"], ["c"])
            with patch.object(recall.study, "records", return_value=(rows, dict(rows_sha256="unit"))):
                first = read()
                rows[-1]["sequences"] = [list("abc")]
                self.assertEqual(first, read())
                self.assertEqual([a["token"] for a in first["training_parallels"]], ["b", "d"])
                self.assertEqual(first["statistical"]["graph_leaders"], ["b", "d"])
                self.assertIsNone(first["routed"])
                selected = read("selected-s17")
                self.assertLess(selected["training_parents"], len(rows) - 1)
                self.assertEqual(sum(c["occurrences"] for c in selected["training_parallels"]), selected["training_parents"])
                recall.study.location(root, "pilot").mkdir()
                with self.assertRaises(ValueError):
                    read()

    def test_ready_reader_requires_verified_sources_and_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "post-submission").mkdir()
            records = [row(i, "abc") for i in range(64)] + [row(64, "azc", split="validation")]
            source = dict(rows_sha256="pinned")
            folder = recall.study.location(root, "pilot")
            folder.mkdir()
            plan = dict(source=source, environment=recall.study.environment())
            with patch.object(recall.study, "records", return_value=(records, source)), patch.object(recall.study, "load", return_value=plan), \
                    patch.object(recall.study, "result", return_value={"ready": True}) as result, \
                    patch.object(recall.experiment, "predict", return_value=dict(candidates=[dict(token="a")])) as predict:
                args = root, "pilot", "full-s17", "linear-a", ["a"], ["c"]
                response = recall.recall(*args)
                result.assert_called_once_with(folder, "full-s17", deep=True)
                self.assertTrue(response["reader_ready"])
                self.assertEqual(response["routed"]["candidates"][0]["frame_hits"], 0)
                plan["source"] = dict(rows_sha256="different")
                with self.assertRaises(ValueError):
                    recall.recall(*args)
                predict.assert_called_once()
