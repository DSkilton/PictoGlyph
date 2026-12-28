import json
import tempfile
import unittest
from pathlib import Path

from pictoglyphml.experiments.pg_accounting_research import boundaries as b


def panel(*args):
    doc = dict(id="T1", lines=[line.split() for line in args])
    return b._panel([{"group": "T"}], {"T": [doc]})[0]


class BoundaryTests(unittest.TestCase):
    def test_windows_preserve_fraction_reset_and_stop_at_gaps(self):
        for gap in ("?", "X 𐝫", "X 3 [?]", "KU-RO 42", "PO-TO-KU-RO 15", "3", "—"):
            cases = panel("X 42", gap, "A 𐄁 1 ³⁄₄", "B 2", "C 3", "KU-RO 6 ³⁄₄")
            x = cases[-1]
            self.assertEqual(x["windows"]["strict"], ["2", "3"])
            for rule in ("divider", "wider", "uncertain"):
                self.assertEqual(x["windows"][rule], ["7/4", "2", "3"])
                self.assertTrue(b._score(x["windows"][rule], x["observed"])["exact"])
            self.assertEqual(b._score(x["windows"]["strict"], x["observed"])["gap"], "7/4")

    def test_distinct_expanded_cases_and_damaged_amount_rejection(self):
        x = panel("X 3", "B GRA 3", "KU-RO 6")[0]
        self.assertFalse(x["original"])
        self.assertEqual(x["windows"]["wider"], ["3", "3"])
        self.assertEqual(b._score([], "6")["closeness"], 0)
        x = panel("X 3", "VIR+[?] 3", "KU-RO 6")[0]
        self.assertEqual(x["windows"]["wider"], [])
        self.assertEqual(x["windows"]["uncertain"], ["3", "3"])
        self.assertFalse(panel("B 3", "C 2", "KU-RO [?]"))

    def test_fit_is_shared_and_does_not_see_held_amount(self):
        a = panel("A X 4", "B 2", "C 1", "KU-RO 7")[0]
        self.assertEqual(b._fit([a, a], "cpu")["rule"], "strict")
        train = [a, dict(a, group="U")]
        forecasts = []
        with tempfile.TemporaryDirectory() as tmp:
            for target in ("3", "7"):
                val = panel("A X 4", "B 2", "C 1", "KU-RO " + target)
                b._p83([train, val], {}, "cpu", Path(tmp))
                audit = json.loads((Path(tmp)/"p83-boundaries.json").read_bytes())
                forecasts.append(audit["validation"][0]["scores"]["trained"])
                self.assertEqual(audit["fit"]["rule"], "wider")
        self.assertEqual([r["expected"] for r in forecasts], ["7", "7"])
        self.assertEqual([r["exact"] for r in forecasts], [False, True])

    def test_interleaving_uses_the_label_and_reports_correct_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            for total, side in [(30, 15), (25, 9)]:
                val = panel("A 15", "KI 10", "B 6", "KI 4", "C 4", "KI 1", "D 10", f"KU-RO {total}", f"KI {side}")
                scores = b._p84([[], val], "cpu", Path(tmp))
                self.assertEqual(val[0]["scores"]["separated"]["expected"], "35")
                self.assertEqual(val[0]["side"]["score"]["expected"], "15")
                obs = json.loads((Path(tmp)/"p84-interleaved.json").read_bytes())["observations"]
                self.assertIn("T1 row 9", obs[0]["detail"])
                self.assertIn("T1 row 8", obs[1]["detail"])
                self.assertEqual(scores[-1]["status"], "BLOCKED_DATA")
                if side == 15:
                    control = val[0]["side"]["control"]
                    self.assertEqual((control["matches"], control["subsets"]), (4, 35))

    def test_no_singleton_or_different_qualifier_column(self):
        for lines in (("A 1","B 2","C 1","KU-RO 2","B 2"), ("A 1","B 2","C 1","B 3","KU-RO 2","B GRA 5")):
            self.assertIsNone(panel(*lines)[0]["side"])
