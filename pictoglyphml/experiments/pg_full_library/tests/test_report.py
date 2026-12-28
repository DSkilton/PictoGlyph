import csv
import json
from pathlib import Path
import tempfile
import unittest

from pictoglyphml.experiments.pg_full_library import report


def measures(p):
    details = {k: dict(n=10, top1=value, top3=.9) for k, value in (("x", p-.1), ("y", p+.1))}
    return dict(n=20, top1=p, top3=.9, equal_script_top1=p, by_script=details)


def metrics(arch, control=False):
    methods = {"shared": measures(.5 if control else .6)}
    if arch == "cnn":
        methods.update(scratch=measures(.4), known=measures(.8))
    return dict(arch=arch, seed=119, epochs=24, passes=0 if control else 2, exposures=0 if control else 120,
                n_train=40, n_unlabelled=60, n_calibration=10, order=["x","y"],
                names={"x":"Beta", "y":"<script>alert(1)</script>"}, tokens={"x":["1","2"], "y":["1","2"]},
                methods=list(methods), chosen="shared", metrics=methods, reserved_test_evaluated=False)


class ReportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        pool = self.root / "pool"
        pool.mkdir()
        self.counts = dict(scanned=dict(labelled=40,inventory=30), total=60, kept=dict(labelled=40,inventory=20),
                           labelled=dict(train=dict(x=20,y=20), calibration=dict(x=5,y=5), validation=dict(x=10,y=10)))
        (pool / "counts.json").write_text(json.dumps(self.counts))
        (pool / "coverage.csv").write_text("source,collection,decision,included,images\n"
                                           "labelled,train,PASS,1,40\ninventory,extra,PASS,1,20\n"
                                           "inventory,extra,HOLDOUT,0,10\n")
        self.plan = dict(passes=2, epochs=24, device="cuda", sources=dict(skipped={"old":"Missing <file>"}),
                         parquet=dict(issues=[dict(collection="line", status="Missing <fragment>")]))
        for arch in report.PHASES:
            self.save(arch,metrics(arch))
            if arch != "cnn":
                self.save(arch+"-control",metrics(arch, True))

    def save(self, folder, data):
        dest = self.root / folder
        dest.mkdir(exist_ok=True)
        (dest / "metrics.json").write_text(json.dumps(data))

    def rows(self, name="summary.csv"):
        with (self.root/name).open(encoding="utf8") as file:
            return list(csv.DictReader(file))

    def test_only_verified_ready_and_explicit_baselines(self):
        self.save("residual", {})
        report.refresh(self.root, self.plan, [])
        self.assertEqual(self.rows(), [])
        report.refresh(self.root, self.plan, ["cnn","gru"])
        rows = {(r["arch"], r["method"]): r for r in self.rows()}
        self.assertEqual(set(rows), {("cnn","shared"), ("cnn","scratch"), ("cnn","known"), ("gru","shared"), ("gru","scratch")})
        self.assertEqual(len(self.rows("alphabets.csv")), 10)
        self.assertEqual(rows["cnn","known"]["oracle"], "1")
        self.assertEqual(rows["cnn","known"]["scored"], "0")
        self.assertEqual(rows["gru","shared"]["scored"], "60")
        self.assertEqual(rows["gru","scratch"]["exposures"], "0")
        self.assertAlmostEqual(float(rows["gru","shared"]["gain_pp"]), 10.)
        self.assertAlmostEqual(float(rows["cnn","shared"]["gain_pp"]), 20.)
        page = (self.root / "index.html").read_text()
        self.assertIn("2 of 5", page)
        self.assertIn("HOLDOUT", page)
        self.assertIn("Missing &lt;file&gt;", page)
        self.assertIn("Missing &lt;fragment&gt;", page)
        self.assertNotIn("<script>alert(1)", page)
        self.assertIn("oracle", page)

    def test_immutable_previous_report_on_pairing_failures(self):
        report.refresh(self.root, self.plan, list(report.PHASES))
        files = ["index.html", "summary.csv", "alphabets.csv"]
        before = [(self.root/f).read_bytes() for f in files]
        for change in ("order", "size", "vocabulary", "count", "exposure", "oracle"):
            with self.subTest(change=change):
                data = metrics("gru", True)
                if change == "order":
                    data["order"].reverse()
                elif change == "size":
                    data["metrics"]["shared"]["n"] += 1
                elif change == "vocabulary":
                    data["tokens"]["y"].reverse()
                elif change == "count":
                    data["metrics"]["shared"]["by_script"]["x"]["n"] += 1
                elif change == "exposure":
                    data["exposures"] = 120
                else:
                    data["chosen"] = "known"
                self.save("gru-control", data)
                with self.assertRaises(ValueError):
                    report.refresh(self.root, self.plan, ["cnn", "gru"])
                self.assertEqual([(self.root/f).read_bytes() for f in files], before)

    def test_coverage_and_ready_guards(self):
        for ready in (["cnn","cnn"], ["new"]):
            with self.assertRaises(ValueError):
                report.refresh(self.root, self.plan, ready)
        self.counts["total"] -= 1
        (self.root/"pool/counts.json").write_text(json.dumps(self.counts))
        with self.assertRaisesRegex(ValueError, "Coverage"):
            report.refresh(self.root, self.plan, [])
