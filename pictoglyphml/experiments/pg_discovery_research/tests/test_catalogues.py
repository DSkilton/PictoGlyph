import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from pictoglyphml.experiments.pg_discovery_research import sources, study, catalogues
from pictoglyphml.experiments.pg_extended_research.common import json_write, sha


class CorpusTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)

    def make(self, data, name="data.json"):
        path = self.base / name
        json_write(path, data)
        return path

    def test_aegean_readings_never_enter_linear_a(self):
        mark = dict(kind="syllable", series="AB", number=8, sign="invented")
        second = dict(mark, kind="logogram", series="A", number=201)
        a = dict(id="HT 4a", attestations=[mark, second, dict(mark, kind="blank"), second])
        b = dict(id="HT 4b", attestations=[mark])
        path = self.make(dict(documents=[a, b]))
        self.assertEqual(list(catalogues.linear_a(path)), [("HT 4", [["AB8", "A201"], ["A201"], ["AB8"]], None)])
        record = dict(trismegistos=122, content=".2  pa-si-te-o-i  OLE 3  ]ta-se  de-we\n.3  da-?-ka  ka-ra")
        records = self.make(dict(documents=[record]))
        self.assertEqual(list(catalogues.linear_b(records)), [("122", [["pa","si","te","o","i"], ["de","we"], ["ka","ra"]], None)])

    def test_indus_line_damage_uncertainty_and_description_breaks(self):
        archive = self.base / "sample.zip"
        graphemes = [dict(id=f"P{i:03}", features=value) for i, value in enumerate(
            [(0,1,0), (0,1,0), (0,2,0), (10,2,0), (0,2,0), (0,2,20), (0,2,0)], 1)]
        with ZipFile(archive, "w") as z:
            z.writestr("repo/corpus/m001_m099/m001.json", json.dumps([dict(description="P450", graphemes=graphemes)]))
            z.writestr("repo/features/m002.json", "unused")
        self.assertEqual(list(catalogues.indus(archive)), [("m001", [["P001","P002"],["P003"],["P005"],["P007"]], None)])

    def test_coptic_dev_exclusions_and_boundaries(self):
        a, b = self.base / "train", self.base / "dev"
        a.write_text("# newdoc id = a\n# text_en = ignore\n# text = Ⲛⲟϥ ⲡ|ⲉ\n# newdoc id = sahidica.mark:03\n# text = Ⲛⲟϥ")
        b.write_text("# newdoc id = b\n# text = ⲏⲡ")
        self.assertEqual(list(catalogues.coptic(a,b)), [("a",[list("ⲛⲟϥ"),["ⲡ"],["ⲉ"]],"train"), ("b",[list("ⲏⲡ")],"validation")])

    def test_parent_split_and_reversed_copies(self):
        records = [(str(i), [["a", str(i), "c"]], None) for i in range(25)]
        rows, audit = sources.rows_for("indus", records + [("alias",[["c","1","a"]],None)])
        self.assertEqual(audit["duplicate_parents"], 1)
        full, val = sources.cohort({"indus": rows}, "indus", "full")
        self.assertEqual([len(full),len(val)], [20,5])
        for arm in study.ARMS:
            selected, held = sources.cohort({"indus": rows}, "indus", arm)
            self.assertEqual(val, held)
            self.assertTrue(all(r in full for r in selected))
        for extra in [records[0], ("reserved",[["z"]],"test"), ("mixed",[["z"]],"train")]:
            with self.assertRaises(ValueError):
                sources.rows_for("indus", records + [extra])
        with self.assertRaisesRegex(ValueError, "Identical"):
            sources.rows_for("x", [("a", [["x"]], "train"), ("b", [["x"]], "validation")])

    def test_optional_requires_attested_approval_and_order(self):
        self.assertIsNone(sources._local(self.base, "demotic"))
        cfg = dict(script="demotic", unit="sign", source="example", licence="local", reviewer="expert",
                   approved_local_research=True, reserved_excluded=True, overlap_reviewed=True)
        row = dict(group="a", split="train", ordered=True, sequences=[["a","b"]])
        def load(data):
            p = self.make(data,"demotic.json")
            p.with_suffix(".sha256").write_text(sha(p))
            return sources._local(self.base, "demotic")
        self.assertEqual(load(dict(cfg,objects=[row]))[0][0][0], "a")
        for changes in [dict(approved_local_research=False), dict(overlap_reviewed=False), dict(unit="word"), dict(reserved_excluded=False)]:
            with self.assertRaises(ValueError):
                load(dict(dict(cfg,objects=[row]), **changes))
        for changes in [dict(split="test"), dict(ordered=False)]:
            with self.assertRaises(ValueError):
                load(dict(cfg,objects=[dict(row, **changes)]))
        (self.base / "demotic.json").write_text("changed")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            sources._local(self.base, "demotic")

    def test_offline_is_strict_and_corruption_never_replaced(self):
        with patch.object(sources, "urlopen", side_effect=AssertionError):
            with self.assertRaises(FileNotFoundError):
                sources.cached(self.base, "cisi.zip", True)
            (self.base / "cisi.zip").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                sources.cached(self.base, "cisi.zip", False)
            self.assertEqual((self.base / "cisi.zip").read_bytes(), b"changed")

    def test_previous_hash_in_path_and_p46_results_bound_to_release(self):
        out = self.base / "post-submission" / "p43-p50#"
        out.mkdir(parents=True)
        plan = dict(root=str(self.base), output=str(out), public_only=False, device="cuda", arms=list(study.ARMS),
                    phases=list(study.symbols.PHASES), sources=dict(hiragana="ok"), reserved_test_evaluated=False)
        json_write(out / "plan.json", plan)
        digest = sha(out / "plan.json")
        (out / "plan.sha256").write_text(digest)
        with self.assertRaisesRegex(ValueError, "Missing original"):
            study.p46_source(self.base, out, "ok")
        for arm in study.ARMS:
            stage = out / ("P46-" + arm)
            stage.mkdir()
            files = {}
            for suffix in (".npz",".json"):
                path = stage / ("hiragana-clusters" + suffix)
                path.write_text("fixture")
                files[path.name] = sha(path)
            json_write(stage / "results.json", dict(arm=arm, phase="P46", rows=[1], plan_sha256=digest,
                       checksums=files, reserved_test_evaluated=False))
            (stage / "results.sha256").write_text(sha(stage / "results.json"))
        self.assertEqual(len(study.p46_source(self.base, out, "ok")["arms"]), 4)
        with self.assertRaisesRegex(ValueError, "release"):
            study.p46_source(self.base, out, "other")
        (out / "P46-selected-42" / "hiragana-clusters.npz").write_text("changed")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            study.p46_source(self.base, out, "ok")
