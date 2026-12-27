import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from pictoglyphml.experiments.pg_translation_research import context


def metadata(place=""):
    return dict(period="", locality=place, material="", document_type="")


def fixture():
    train = [("a", "i1", "αβα", "father", metadata("palermo")),
             ("b", "i2", "γδε", "mother", metadata("messina"))]
    held = [("c", "i3", "αβ", "father", metadata("palermo")),
            ("d", "i4", "δε", "mother", metadata("messina"))]
    return train, held


class TranslationContextTests(unittest.TestCase):
    def test_unknowns_ties_and_duplicate_choices_stay_in_panel(self):
        train, _ = fixture()
        held = [(str(i), str(i), "ζ", word, metadata("new")) for i, word in enumerate(["child", "brother", "child"])]
        with TemporaryDirectory() as tmp:
            rows = context._language("en", train, held, "cpu", Path(tmp))
            cases = [json.loads(line) for line in (Path(tmp) / "translations-en.jsonl").read_text().splitlines()]
            self.assertEqual(len(cases), 3)
            for case in cases:
                self.assertFalse(case["target_in_vocabulary"])
                self.assertFalse(any(case["supported"].values()))
                self.assertIsNone(case["methods"]["combined"]["best"])
            for r in rows:
                self.assertEqual(r["n"], 3)
                self.assertEqual(r["value"], {"mrr": .75, "top1": .5, "top3": 1}[r["metric"]])

    def test_changing_gold_or_ids_cannot_direct_predictions(self):
        train, held = fixture()
        other = [("e", "i9", "αβ", "mother", metadata("palermo")),
                 ("f", "i8", "δε", "father", metadata("messina"))]
        outputs, values = [], []
        for panel in (held, other):
            with TemporaryDirectory() as tmp:
                rows = context._language("en", train, panel, "cpu", Path(tmp))
                values.append(next(r["value"] for r in rows if r["metric"] == "top1" and r["method"] == "combined"))
                cases = (Path(tmp) / "translations-en.jsonl").read_text().splitlines()
                outputs.append([{k: v["best"] for k, v in json.loads(row)["methods"].items()} for row in cases])
        self.assertEqual(outputs[0], outputs[1])
        self.assertEqual(values, [1., 0.])

    def test_group_shuffle_and_ablation_are_isolated(self):
        train, _ = fixture()
        a, b = metadata("palermo"), metadata("messina")
        self.assertEqual(context._shuffle_groups(["a", "a", "b"], [a, a, b]), [b, b, a])
        scores, _ = context._scores(train, ["ζ", "ζ"], [a, b], ["father", "mother"], "cpu")
        np.testing.assert_allclose(scores["without_locality"], scores["text_only"])
        np.testing.assert_allclose(scores["text_only"], 0.)
        self.assertEqual(scores["combined"].argmax(axis=1).tolist(), [0, 1])
        self.assertEqual(scores["shuffled_metadata"].argmax(axis=1).tolist(), [1, 0])

    def test_controlled_fields_exclude_prose_and_uncertain_dates(self):
        xml = '<TEI><textClass><term ana="#function.dedication.votive">private prose</term></textClass></TEI>'
        self.assertEqual(context._function(xml), "dedication")
        self.assertFalse(context._function(xml.replace("<term", '<term cert="low"')))
        self.assertFalse(context._function(xml.replace("dedication.votive", "unknown")))
        row = dict(ids=[], date_min=-1, date_max=1, region="Palermo", material="marble from Messina")
        self.assertEqual(context._metadata(row, None, {}), dict(metadata("palermo"), material="marble"))
        self.assertEqual(context._metadata(dict(row, date_min=-200, date_max=-1), None, {})["period"], "-1")

    def test_reserved_or_reused_edition_rejected_before_snapshot(self):
        data = {"sicily-greek": [dict(ids=["a"], group=str(i), split="validation" if i == 2 else "train",
                                      tokens=["β"]) for i in range(3)]}
        with self.assertRaisesRegex(ValueError, "Repeated"):
            context.p40(data, "full", "cpu", None)
        data["sicily-greek"][1]["split"] = "test"
        with self.assertRaisesRegex(ValueError, "disjoint"):
            context.p40(data, "full", "cpu", None)

    def test_selected_and_full_use_identical_validation_and_languages_do_not_mix(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.zip"
            rows = []
            with ZipFile(path, "w") as archive:
                for i in range(10):
                    key = str(i)
                    word = ["father", "mother", "husband", "sister", "brother", "child", "daughter", "son"][i % 8]
                    rows.append(dict(ids=[key], group=key, tokens=["β"], split="validation" if i >= 8 else "train",
                                     date_min=None, date_max=None, region="", material=""))
                    archive.writestr(key + ".xml", f'<TEI><div type="edition" subtype="primary" xml:lang="grc">αβ{chr(945+i)}</div>'
                                     f'<div type="translation" xml:lang="en"><p>{word}</p></div></TEI>')
            data = {"sicily-greek": rows, "snapshot": path}
            digests = set()
            with patch.object(context.isicily, "_verified", lambda archive: archive.namelist()):
                for arm, n in (("selected-17", 2), ("full", 8)):
                    output = Path(tmp) / arm
                    output.mkdir()
                    results = context.p40(data, arm, "cpu", output)
                    for row in results:
                        if row["dataset"].endswith("italian"):
                            self.assertEqual(row["status"], "BLOCKED_DATA")
                        else:
                            self.assertEqual(row["train_n"], n)
                            self.assertEqual(row["n"], 2)
                            digests.add(row["eval_sha256"])
            self.assertEqual(len(digests), 1)
