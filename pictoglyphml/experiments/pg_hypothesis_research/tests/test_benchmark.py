import json
import tempfile
import unittest
from pathlib import Path

from pictoglyphml.experiments.pg_hypothesis_research import benchmark as b


def word(index, glyph, label):
    return dict(zaehler=str(index), hiero_unicode=f"&#x{ord(glyph):x};", hiero="A", lineCount="1",
                written_form="ok", pos=label, cotext_translation=label, lemmaID=label)


def line(index, form, pos, misc="_"):
    return "\t".join([str(index), form, "lemma", pos, "_", "_", "_", "_", "_", misc])


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_terminal_entity_only_and_no_identity(self):
        self.assertEqual(b._entity("Entity=person-John)|Orig=abc"), "person")
        self.assertEqual(b._entity("Entity=(time)"), "time")
        for text in ("Entity=(person", "Entity=person)time)", "Entity=(place)place)", "Entity=(time)|Entity=(place)", "_"):
            self.assertIsNone(b._entity(text))

    def test_coptic_boundaries_labels_and_sahidica(self):
        path = self.root / "train"
        lines = ["# newdoc id = a", line("1-2", "ⲡⲁ", "X"), line(1, "ⲡ", "DET", "Entity=(object"),
                 line(2, "ⲁ", "NOUN", "Entity=object)"), line(3, ".", "PUNCT"), line(4, "ⲃ", "NOUN"),
                 line(6, "ⲥ", "ADV"), "", line(1, "ⲁ", "VERB", "Entity=(time)"), "",
                 "# newdoc id = sahidica.mark", line(1, "ⲣ", "NOUN")]
        path.write_text("\n".join(lines))
        allowed = {"coptic:a"}
        expected = [("ⲡ", "ⲁ"), ("ⲃ",), ("ⲥ",), ("ⲁ",)]
        self.assertEqual(b._coptic_file(path, allowed, None), expected)
        refs = b._refs("entity", "pos")
        self.assertEqual(b._coptic_file(path, allowed, refs), [])
        self.assertEqual(set(refs["entity"]["ⲁ"]), {"object", "time"})
        self.assertEqual(set(refs["pos"]["ⲁ"]), {"NOUN", "VERB"})
        path.write_text(path.read_text().replace("NOUN", "OTHER").replace("object", "person"))
        self.assertEqual(b._coptic_file(path, allowed, None), expected)
        with self.assertRaises(ValueError):
            b._coptic_file(path, {"coptic:sahidica.mark"}, None)

    def test_egyptian_word_boundaries_repeats_owners_and_hidden_labels(self):
        a, c, d = "𓀀", "𓀁", "𓀂"
        train = [dict(group=b.EGYPT + ":a", sequences=[[a, c]])]
        held = [dict(group=b.EGYPT + ":b", sequences=[[d, c]])]
        r = dict(corpus="bbawgrabinschriften", text="a", token=[word(1, a, "hidden"), word(2, c, "hidden")])
        v = dict(corpus=r["corpus"], text="b", token=[word(1, d, "N"), word(2, c, "undefined")])
        variants = [r, r, v, dict(v, token=[word(1, d, "V"), word(2, c, "undefined")])]
        runs, refs = b._egyptian(variants, train, held)
        self.assertEqual(runs, [(a, c)])
        self.assertEqual(set(refs["pos"]), {d})
        self.assertEqual(set(refs["lemma"][d]), {"N", "V"})
        r["token"][0]["lemmaID"] = "changed"
        self.assertEqual(b._egyptian(variants, train, held)[0], runs)
        with self.assertRaisesRegex(ValueError, "owner"):
            b._egyptian([r, v, dict(v, text="c")], train, held)
        with self.assertRaisesRegex(ValueError, "Missing"):
            b._egyptian([r], train, held)

    def test_unknown_pairs_ambiguity_counterexamples_and_freeze(self):
        runs = [("a","x"), ("b","x"), ("c","y"), ("d","y")]
        def evaluate(labels, data=runs):
            refs = b._refs("role")
            for word_id, label in zip("abcd?e", labels):
                b._note(refs, "role", word_id, label, "coptic:" + word_id)
            b._note(refs, "role", "e", "other", "coptic:x")
            rows = b._audit("coptic", "role", data, refs["role"], "cpu", self.root)
            return rows, json.loads((self.root / "p82-coptic-role.json").read_text())
        rows, audit = evaluate("112221")
        self.assertEqual(rows[0]["n"], 10)
        self.assertEqual(rows[0]["control"], "shuffled")
        self.assertEqual((audit["unsupported_pairs"], audit["ambiguous_forms"]), (4, 1))
        self.assertEqual(len(audit["shuffled_draws"]), 39)
        self.assertEqual(audit["comparison_coverage"], 8/24)
        self.assertTrue(any(r["relation"] == "challenges" for r in audit["observations"]))
        self.assertTrue(all(r["related_groups"] for r in audit["observations"]))
        changed, second = evaluate("121221")
        self.assertNotEqual(changed[0]["value"], rows[0]["value"])
        def predictions(a):
            return [(p["left"],p["right"],p["similarity"]) for p in a["strongest"]]
        self.assertEqual(predictions(audit), predictions(second))
        reduced, _ = evaluate("112221", runs[:-1])
        self.assertEqual(reduced[0]["eval_sha256"], rows[0]["eval_sha256"])
        blocked, audit = evaluate("111111")
        self.assertTrue(all(r["status"] == "BLOCKED_DATA" for r in blocked))
        self.assertEqual(audit["observations"], [])

    def test_reserve_and_unknown_arm_guard(self):
        with self.assertRaises(ValueError):
            b.run({}, "dev", "cpu", self.root)
        with self.assertRaises(ValueError):
            b.run({"coptic": [dict(group="bad", split="test", tokens=["x"])]}, "full", "cpu", self.root)
