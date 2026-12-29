import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pictoglyphml.experiments.pg_resnet_research import report


AUDIT = dict(total=27, source_total=25, added=4, removed=2)


def _job(arm="full", recipe="labels", seed=119):
    return dict(arm=arm, recipe=recipe, seed=seed, passes=int(recipe != "labels"))


def _image(score=.3, n=20):
    base = dict(dataset="images", n=n, top1=score, top3=.9, equal_script_top1=.25)
    rows = [dict(base, phase="P133", method="backbone"), dict(base, phase="P134", method="known", top1=.89),
            dict(base, phase="P139", method="chosen", control_top1=.2),
            dict(base, phase="P139", method="confidence", dataset="accepted-images", coverage=.5, n=n//2)]
    fit = dict(path="/cache/backbone", sha256="a" * 64, reused=True, epochs=3, exposures=100, n_train=55)
    return dict(rows=rows, fit=fit, reader_sha256="b" * 64, calibration={"chosen": "soft"})


class ReportingTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)

    def read(self, name):
        with (self.path / name).open(encoding="utf8", newline="") as stream:
            return list(csv.DictReader(stream))

    def test_initial_partial_and_verified_sequence(self):
        plan = dict(previous="/previous", jobs={"<unsafe>": _job(), "P138": _job("both", "sequence")})
        report.render(self.path, plan, {}, AUDIT)
        self.assertFalse(self.read("models.csv"))
        self.assertIn("&lt;unsafe&gt;", (self.path / "index.html").read_text())
        report.render(self.path, plan, {"<unsafe>": _image()}, AUDIT)
        self.assertEqual(json.loads((self.path / "progress.json").read_text())["pending"], ["P138"])
        seq = dict(p123_sha256="c" * 64, reader_sha256="d" * 64,
                   rows=[dict(phase="P138", dataset="full/" + name, n=55, method="bigru", top1=.33,
                              top3=.42, control_top1=.29) for name in ("all", "coptic")])
        report.render(self.path, plan, {"P138": seq, "<unsafe>": _image()}, AUDIT)
        page = (self.path / "index.html").read_text()
        self.assertNotIn("<unsafe>", page)
        self.assertNotIn("89.00%", page)
        self.assertEqual(page.count("bigru"), 1)
        self.assertEqual(len(self.read("summary.csv")), 6)
        a, b = self.read("models.csv")
        self.assertEqual((a["path"], a["sha256"]), ("/cache/backbone/model.pt", "a" * 64))
        self.assertEqual(a["reader_sha256"], "b" * 64)
        self.assertEqual(b["path"], "/previous/sequence/model.pt")
        self.assertEqual(b["reader_path"], str(self.path / "P138/sequence.pt"))
        self.assertEqual(json.loads((self.path / "progress.json").read_text())["status"], "COMPLETED_DEVELOPMENT")

    def test_paired_controls_and_no_oracle_or_selected_confidence_panel(self):
        jobs = {f"{arm}-{recipe}-{seed}": _job(arm, recipe, seed)
                for arm in ("full", "selected") for recipe in ("labels", "library", "matched") for seed in (17, 42, 119)}
        jobs.update(deep=_job("full", "deep"), legacy=_job("full", "legacy"))
        results = {k: _image(.4 if j["recipe"] == "library" else .3) for k, j in jobs.items()}
        report.render(self.path, dict(jobs=jobs), results, AUDIT)
        pairs = self.read("paired-gains.csv")
        self.assertEqual(len(pairs), 40)
        self.assertEqual({r["method"] for r in pairs}, {"chosen", "backbone"})
        for row in pairs:
            self.assertEqual(jobs[row["job"]]["seed"], jobs[row["control_job"]]["seed"])
            self.assertAlmostEqual(float(row["gain_pp"]), 0 if "selected" in row["comparison"] else
                                   10 if row["comparison"].startswith("library") else -10)
        self.assertEqual(sum(r["oracle"] == "1" for r in self.read("summary.csv")), len(jobs))

    def test_matched_alphabet_scores_and_reader_choices(self):
        jobs = {"a": _job(recipe="library"), "b": _job(recipe="matched")}
        results = {k: _image() for k in jobs}
        for k, result in results.items():
            method = result["calibration"]["chosen"] = "hard" if k == "a" else "soft"
            result["alphabets"] = [dict(dataset="<alphabet>", method=m, n=9, top1=.6 if k=="a" else .5, top3=.8)
                                   for m in ("shared", method)]
        report.render(self.path, dict(jobs=jobs), results, AUDIT)
        rows = self.read("alphabet-gains.csv")
        self.assertEqual(len(rows), 2)
        self.assertAlmostEqual(float(rows[1]["gain_pp"]), 10)
        self.assertIn("&lt;alphabet&gt;", (self.path / "index.html").read_text())

    def test_bad_results_cannot_replace_verified_report(self):
        plan = dict(jobs=dict(a=_job(), b=_job(recipe="library")))
        report.render(self.path, plan, {"a": _image()}, AUDIT)
        old = {p.name: p.read_bytes() for p in self.path.iterdir()}
        for bad in (_image(n=18), dict(_image(), calibration={"chosen":"known"}), dict(_image(), reserved_test_evaluated=True)):
            with self.assertRaises(ValueError):
                report.render(self.path, plan, {"a": _image(), "b": bad}, AUDIT)
        self.assertEqual(old, {p.name: p.read_bytes() for p in self.path.iterdir()})
