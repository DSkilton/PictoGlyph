import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pictoglyphml.experiments.pg_pattern_research import replication as rep

PATTERNS = [dict(rank=1, signs=["AB81", "AB2"]), dict(rank=2, signs=["A31", "A31"])]
OLD = ("A1", "A2", "A3", "A4", "A5", "A6")


def item(group="NEW 8", runs=None):
    return dict(group=group, ordered=True, aliases=[], split="replication", sequences=runs or [["AB81", "AB2", "A49"]])


def panel(*items):
    return dict(source="Example archive", edition="v1", script="linear-a", unit="sign", licence="Example",
                reviewer="Review 1", plan_sha256="plan", lock_sha256="lock", objects=list(items),
                **dict.fromkeys(rep.APPROVALS, True))


def screen(source):
    return rep._screen(source, "plan", "lock", ({"HT118"}, {OLD}))


class ReplicationTests(unittest.TestCase):
    def test_screen_includes_unused_catalogue_entries_and_joined_faces(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            sigla, gorila = cache / "sigla-corpus.json", cache / rep.numbers.FILE
            sigla.write_text(json.dumps({"documents": [
                {"id": "OLD 1", "attestations": []},
                {"id": "OLD 2a", "attestations": [dict(series="AB", number=31, kind="sign")]},
                {"id": "OLD 2b", "attestations": [dict(series="A", number=101, kind="sign")]}]}))
            gorila.write_text(json.dumps([dict(id="OLD3+4a", glyphs="\N{LINEAR A SIGN AB001}", transcription=""),
                                          dict(id="OLD3+4b", glyphs="\N{LINEAR A SIGN AB002}", transcription="")]))
            with patch.object(rep.sources, "cached", return_value=sigla), \
                    patch.object(rep.numbers, "cached", return_value=gorila):
                identities, copies = rep._exclusions(cache)
        self.assertEqual(identities, {"OLD1", "OLD2", "OLD3", "OLD4"})
        self.assertIn(("AB31", "A101"), copies)
        self.assertIn(("AB1", "AB2"), copies)

    def test_identity_and_sequence_exclusions(self):
        self.assertEqual(rep._keys("linear-a:HT 042+59a"), {"HT42", "HT59"})
        for row in (item("HT 118b"), dict(item(), aliases=["HT-0118"]),
                    item(runs=[list(OLD)]), item(runs=[list(OLD[::-1])]),
                    item(runs=[list(OLD[:-1])]), item(runs=[list(OLD[1:][::-1]) + ["A9"]])):
            with self.subTest(row=row), self.assertRaises(ValueError):
                screen(panel(row))
        with self.assertRaisesRegex(ValueError, "parent"):
            screen(panel(item(), item("NEW8b", [["A27"]])))
        with self.assertRaisesRegex(ValueError, "copy"):
            screen(panel(item(), item("NEW9", [["A49", "AB2", "AB81"]])))

    def test_approval_partition_order_and_opaque_ids(self):
        for flag in rep.APPROVALS:
            with self.subTest(flag=flag), self.assertRaises(ValueError):
                screen(dict(panel(item()), **{flag: False}))
        for key in ("licence", "source", "edition", "reviewer", "lock_sha256", "plan_sha256"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                screen(dict(panel(item()), **{key: ""}))
        for row in (dict(item(), ordered=False), dict(item(), split="test"), item(runs=[["KU", "RO"]]),
                    dict(item(), label="answer"), item(runs=[[]]), item(runs=[["A001"]])):
            with self.subTest(row=row), self.assertRaises(ValueError):
                screen(panel(row))

    def test_coverage_counts_physical_objects_once_and_never_bridges_a_gap(self):
        rows = screen(panel(item(), item("NEW 9", [["AB81"], ["AB2"]]),
                            item("NEW 10", [["A31", "A31"], ["A31", "A31"]]), item("NEW 11", [["A31"]])))
        self.assertEqual(rep._opportunities(rows, ["AB81", "AB2"]), {"NEW 8"})
        self.assertEqual(rep._opportunities(rows, ["A31", "A31"]), {"NEW 10"})

    def test_positive_direction_threshold_and_missing_opportunities(self):
        case = dict(hits=2, expected=1, p_max=.05, opportunities=2)
        self.assertEqual(rep._decision(case), "SUPPORTED")
        self.assertEqual(rep._decision(dict(case, opportunities=1)), "INSUFFICIENT_OPPORTUNITIES")
        self.assertEqual(rep._decision(dict(case, expected=2)), "NO_POSITIVE_EXCESS")
        self.assertEqual(rep._decision(dict(case, p_max=.051)), "INCONCLUSIVE")

    def test_missing_wrong_or_shared_replay_parents_refused(self):
        rows = screen(panel(item()))
        for bad in ([], [item()], [dict(rows[0], split="train")], [dict(rows[0], split="test")],
                    [{"group": "NEW7"}], rows + rows):
            with self.subTest(rows=bad), self.assertRaises(ValueError):
                rep._audit(bad, [], "cpu")

    def test_development_replay_is_never_external_replication(self):
        rows = []
        for i, seq in enumerate([["A1", "A2"], ["AB81", "AB2"], ["AB81", "AB2", "A31", "A31"], ["A31", "AB81"]]):
            rows.append(dict(group="X" + str(i), sequences=[seq], tokens=seq, ordered=True,
                             split="train" if i < 2 else "validation"))
        data = {"linear-a": rows, "shortlist": dict(arm="full", patterns=PATTERNS)}
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)
            results = rep.run("P98", data, "full", "cpu", stage)
            lock = json.loads((stage / "p98.json").read_bytes())
        self.assertEqual(results[-1]["status"], "BLOCKED_DATA")
        self.assertIsNone(results[-1]["value"])
        self.assertEqual(lock["status"], "BLOCKED_DATA")
        self.assertEqual(lock["development"]["hit_parents"], 1)
        self.assertEqual(lock["development"]["opportunity_parents"], 1)
        self.assertEqual(lock["development"]["parents"], 2)
        with self.assertRaises(ValueError):
            rep.run("P98", data, "selected-17", "cpu", stage)

    def test_separate_hashed_panel_score_and_no_overwrite(self):
        locks = {arm: PATTERNS for arm in rep.ARMS}
        with tempfile.TemporaryDirectory() as tmp:
            source, study, dest = (Path(tmp) / f for f in ("panel.json", "study", "replication"))
            study.mkdir()
            source.write_text(json.dumps(panel(item(), item("NEW 9", [["A31", "A31"]]))))
            with patch.object(rep, "_locks", return_value=(locks, None, "plan", "lock")), \
                    patch.object(rep, "_exclusions", return_value=(set(), set())):
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    rep.replicate(study, source, "0" * 64, dest)
                self.assertFalse(dest.exists())
                report = rep.replicate(study, source, rep.sha(source), dest)
                self.assertTrue((dest / "graph.json").is_file())
                self.assertEqual(report["arms"]["full"]["patterns"][0]["decision"], "INSUFFICIENT_OPPORTUNITIES")
                self.assertEqual(report["arms"]["selected-17"]["patterns"][0]["decision"], "SENSITIVITY_ONLY")
                with self.assertRaisesRegex(ValueError, "new sibling"):
                    rep.replicate(study, source, rep.sha(source), dest)
                self.assertEqual(list(study.iterdir()), [])
