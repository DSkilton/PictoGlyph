import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from pictoglyphml.experiments.pg_extended_research.common import json_write, sha
from pictoglyphml.experiments.pg_sign_investigation import aegean, numbers


def _row(group, seq, split):
    return dict(group=group, ordered=True, tokens=seq, sequences=[seq], split=split)


class TestAegean(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)

    def read(self, name):
        return json.loads((self.path / name).read_bytes())

    def test_reference_is_exact_without_reading_sigla_values(self):
        reference = aegean.key()
        self.assertEqual((reference["AB8"], reference["AB81"], reference["AB2"]), ("a", "ku", "ro"))
        self.assertTrue({"A8", "AB21F", "AB22", "A28B", "AB120"}.isdisjoint(reference))
        self.assertEqual(len(reference), len(set(reference.values())))
        mark = dict(word=0, kind="syllable", series="AB", number=8, sign="IGNORED")
        items = [mark, dict(mark, number=2), dict(mark, word=1), dict(mark, word=1, kind="logogram"),
                 dict(mark, word=2), dict(mark, word=2, kind="blank"), dict(mark, word=None)]
        docs = {"a": [dict(attestations=items)]}
        self.assertEqual(list(aegean._words_a([dict(group="a")], docs)), [["AB8", "AB2"]])

    def test_profiles_see_only_repetitions_and_order(self):
        words = [["AB1", "AB2", "AB1"], ["AB3", "AB1"]]
        first, second = aegean._encode(words), aegean._encode([["q", "t", "q"], ["g", "q"]])
        self.assertEqual(first[1], second[1])
        profile, freq = aegean._profiles(first[1], 3)
        np.testing.assert_allclose(profile[0, :4], [1/3, 2/3, 1/3, 2/3])
        np.testing.assert_allclose(np.exp(freq[:, 0]), [.6, .2, .2])
        scores = aegean._credits(np.array([[1., 1., 1., 1.]]))
        np.testing.assert_allclose(scores[0, 0], [.25, .75, (1 + .5 + 1/3 + .25)/4])

    def test_unseen_reference_is_a_miss_and_labels_never_determine_predictions(self):
        words = [["AB8", "AB2"], ["AB8", "AB1"]], [["AB8", "AB81"]], [["a", "ro"], ["da", "u"]], [["a", "u"]]
        def run(ref):
            with patch.object(aegean, "words", return_value=words), patch.object(aegean, "key", return_value=ref):
                results = aegean.p62({}, "full", "cpu", self.path)
            self.assertTrue(all(r["n"] == 2 and r["value"] <= .5 for r in results))
            self.assertEqual(next(r["value"] for r in results if (r["method"], r["metric"]) == ("shuffled", "top3")), .375)
            queries = self.read("p62-correspondence.json")["queries"]
            self.assertEqual(queries[1]["profile_top3"], 0)
            return queries[0]["profile"]
        self.assertEqual(run({"AB8": "a", "AB81": "ku"}), run({"AB8": "ro", "AB81": "ku"}))

    def test_unknowns_and_row_numbers_are_not_amounts(self):
        doc = dict(id="3", content=".1 ma-ki *123 2[\n.2  ]ta 3\n.3  GRA 11\n.4  U ¹⁄₂ 4")
        cases = list(numbers._cases("linear-b-quantities", [dict(group="b")], {"b": [doc]}))
        self.assertEqual([(q[-2], q[-1]) for q in cases], [("ma-ki", 0), ("GRA", 1)])
        self.assertEqual(numbers._ap(np.array([1, 0, 0, 1]), np.array([4, 4, 1, 1])), .5)

    def test_joins_damage_and_fractions_break_arithmetic(self):
        lines = [["A", "2"], ["B", "3"], ["S", "5"], ["C", "1", "¹⁄₂"], ["D", "5"],
                 ["E", "10["], ["A", "2"], ["B", "1"], ["C", "8"]]
        groups = numbers._tablets([dict(id=label, support="Tablet", lines=lines) for label in ("HT1a", "HT1b", "HT1+2")])
        rows = [dict(group="linear-a:HT 1")]
        checks = list(numbers._prefixes(rows, groups))
        self.assertEqual([q["exact"] for q in checks], [True, False, True, False])
        self.assertEqual([q["permuted"] for q in checks], [1/3, 0, 1/3, 0])
        result = numbers._arithmetic((rows, rows), groups, self.path)
        self.assertTrue(all(r["status"] == "BLOCKED_DATA" for r in result))
        self.assertEqual(self.read("p63-linear-a-arithmetic.json")["recurrent_markers"], [])

    def test_shared_cohorts_and_distinct_quantity_sources(self):
        data = {"cache": self.path, "linear-a": [], "linear-b": []}
        sigla, damos, tablets = [], [], []
        for i in range(18):
            split = "train" if i < 15 else "validation"
            a = f"HT {i}"
            mark = dict(kind="syllable", word=0, series="AB", number=8)
            fraction = dict(kind="fraction", word=None, series="A", number=707)
            sigla.append(dict(id=a, attestations=[mark, dict(mark, number=2), fraction]))
            damos.append(dict(id=str(i), trismegistos=i, content=".1 ma-ki GRA 3"))
            tablets.append(dict(id=f"HT{i}", support="Tablet", lines=[["X", "A", "2"], ["B", "3"], ["S", "5"]]))
            data["linear-a"].append(_row("linear-a:" + a, ["AB8", "AB2", "A707"], split))
            data["linear-b"].append(_row(f"linear-b:{i}", ["ma", "ki"], split))
        json_write(self.path / "sigla-corpus.json", dict(documents=sigla))
        json_write(self.path / "damos-corpus.json", dict(documents=damos))
        path = self.path / numbers.FILE
        json_write(path, tablets)
        source = numbers.SOURCE[0], path.stat().st_size, sha(path)
        with patch.object(numbers, "SOURCE", source):
            aegean.prepare(self.path, True)
            selected, full = (aegean.p63(data, arm, "cpu", self.path) for arm in ("selected-17", "full"))
            for a, b in zip(selected, full, strict=True):
                self.assertEqual((a["n"], a["eval_sha256"]), (b["n"], b["eval_sha256"]))
                self.assertLess(a["train_n"], b["train_n"])
            self.assertEqual(sum(r["method"] == "context" and r["value"] == 1 for r in full), 3)
            self.assertEqual(self.read("p63-linear-a-arithmetic.json")["marker_checks"],
                             [dict(marker="S", eligible=3, exact=3, parents=3)])
            path.write_text("[]")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                aegean.prepare(self.path, True)
        data["linear-a"][0]["split"] = "test"
        with self.assertRaises(ValueError):
            aegean.words(data, "full")
