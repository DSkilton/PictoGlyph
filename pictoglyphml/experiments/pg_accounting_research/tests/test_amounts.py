import unittest
from fractions import Fraction

from pictoglyphml.experiments.pg_accounting_research import amounts


def check(doc, inputs, total, start=1, divider=None):
    return dict(group=doc, document=doc, row=start + len(inputs), numbers=inputs, observed=total,
                fractional=any("/" in x for x in [*inputs, total]), divider_test=divider)


class FractionTests(unittest.TestCase):
    def setUp(self):
        self.glyphs = {"a": ["𐄇𐝆", "𐄇𐝆", "𐄉"], "b": ["𐄁𐄇𐝕", "𐄇𐝆", "𐄇𐝆", "𐄊𐝕"]}
        self.train = check("a", ["3/2", "3/2"], "3")
        self.held = check("b", ["3/2", "3/2"], "19/4", 2, {"extra_amount": "7/4"})

    def panel(self, train, val, divider=True):
        return amounts._fraction_panel(train, val, self.glyphs, divider, "cpu")

    def test_tied_maps_and_unconstrained_signs(self):
        rows, audit, _ = self.panel([self.train], [self.held])
        self.assertEqual(audit["fit"]["retained"], 121)
        self.assertEqual(audit["fit"]["marginal_numerators"]["A707"], [6])
        self.assertEqual(audit["fit"]["marginal_numerators"]["A732"], list(range(1, 12)))
        self.assertEqual(audit["validation"][0]["coefficients"], [2, 0, 0])
        self.assertEqual(rows[0]["value"], 1.)
        self.assertAlmostEqual(rows[1]["value"], 1 / 11)
        self.assertEqual(rows[2]["value"], 1.)
        self.assertEqual(self.panel([self.train], [self.held], False)[0][0]["value"], 0)

    def test_training_without_fractions_and_paired_evaluation(self):
        rows, audit, _ = self.panel([], [self.held])
        self.assertFalse(audit["fit"]["fitted"])
        self.assertEqual(rows[0]["value"], rows[1]["value"])
        paired = self.panel([self.train], [self.held])[0]
        self.assertEqual(rows[0]["eval_sha256"], paired[0]["eval_sha256"])
        self.assertTrue(all(x["status"] == "BLOCKED_DATA" for x in self.panel([self.train], [])[0]))

    def test_edition_values_and_validation_do_not_choose_maps(self):
        original = self.panel([self.train], [self.held])[1]
        revised = dict(self.train, numbers=["7/4", "7/4"])
        self.glyphs["b"][-1] = "𐄋𐝕"
        changed = self.panel([revised], [dict(self.held, observed="23/4")])[1]
        self.assertEqual(original["fit"], changed["fit"])
        self.assertNotEqual(original["validation"], changed["validation"])

    def test_ambiguous_lines_and_unrepresented_rows_rejected(self):
        with self.assertRaises(ValueError):
            amounts._raw("𐄇𐝆𐝆", Fraction(3, 2))
        with self.assertRaises(ValueError):
            amounts._equation(dict(self.train, row=4), self.glyphs, False)
        self.assertTrue(amounts._raw("𐄇\U0001076b𐝆", Fraction(3, 2))[-1])


class MaskTests(unittest.TestCase):
    def test_changing_hidden_amount_cannot_change_guesses(self):
        for component in (True, False):
            original = check("a", ["3/2", "4"], "11/2")
            altered = dict(original, numbers=["9", "4"]) if component else dict(original, observed="9")
            first, second = [next(amounts._masks([x], component)) for x in (original, altered)]
            self.assertNotEqual(first[1], second[1])
            self.assertEqual(first[0], second[0])
            self.assertEqual(amounts._predict(first[0], []), amounts._predict(second[0], []))
            self.assertEqual(amounts._predict(first[0], [])["arithmetic"], [first[1]])

    def test_unbalanced_rows_keep_credit_denominator_and_parent_weights(self):
        train = [check("training", ["1", "2"], "3")]
        held = [check("a", ["1", "2", "3"], "6"), check("b", ["6", "5"], "3")]
        rows, audit, _ = amounts._masked_panel(train, held, True, "cpu")
        self.assertEqual(rows[0]["n"], 5)
        self.assertEqual(rows[0]["value"], .5)
        self.assertEqual(audit["diagnostics"]["unbalanced"]["abstentions"], 2)
        self.assertEqual(audit["diagnostics"]["omitting_object"], {"a": 0, "b": 1})
        self.assertEqual(audit["validation"][0]["credit"]["train_mode"], .5)

    def test_totals_are_masked_once_and_unavailable_prior_blocks(self):
        held = [check("a", ["1", "2"], "3"), check("b", ["3/2", "1"], "1")]
        rows, audit, notes = amounts._masked_panel([], held, False, "cpu")
        self.assertEqual(rows[0]["n"], 2)
        self.assertEqual(rows[0]["value"], .5)
        self.assertEqual(rows[-1]["status"], "BLOCKED_DATA")
        self.assertEqual([n["relation"] for n in notes], ["supports", "challenges"])
        self.assertTrue(all(x["visible_total"] is None for x in audit["validation"]))

    def test_reserved_and_overlapping_parents_rejected_before_io(self):
        rows = [dict(group=g, split=part, tokens=["A"], sequences=[["A"]], ordered=True)
                for g, part in (("A", "train"), ("B", "train"), ("C", "validation"))]
        for invalid in (dict(rows[-1], split="test"), dict(rows[-1], group="A")):
            with self.assertRaises(ValueError):
                amounts.run("P86", {"linear-a": [*rows[:2], invalid]}, "full", "cpu", None)
