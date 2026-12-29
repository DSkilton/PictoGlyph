import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from pictoglyphml.experiments.pg_resnet_research import sequence as s


def panel():
    records = []
    for corpus in ("linear-a", "indus"):
        for i in range(88):
            token = ("B", "D")[i % 2] if i != 87 else "unseen"
            records.append(dict(corpus=corpus, group=f"{corpus}-{i}", split="train" if i < 80 else "validation",
                                site=("HT", "KH")[i % 2] if corpus == "linear-a" else None,
                                sequences=[["A", token, "C"], ["C", "D"]]))
    return records


class SequenceTests(unittest.TestCase):
    def test_frozen_gap_query_and_metadata_support(self):
        records = panel()
        parts = s.features.partition(records)
        key = "linear-a"
        data = s.old._data(parts, "full")[key]
        ref = s._reference(parts[key]["train"], data)
        x, y = data["validation"]
        self.assertEqual(y[-1], -1)
        self.assertEqual(x.tolist(), [[-2, -2, -2, 0, 2, -2, -2, -2]] * 8)
        model = s.old.SequenceModel({key: data["tokens"]}, True).eval()
        scores = s._base(key, ref, x, {"bigru": model}, "cpu")
        for row in records:
            if row["split"] == "validation":
                row["sequences"][0][1] = "C"
        other = s.old._data(s.features.partition(records), "full")[key]
        changed = s._base(key, ref, other["validation"][0], {"bigru": model}, "cpu")
        for name in scores:
            np.testing.assert_array_equal(scores[name], changed[name])
        table = s.Metadata(ref)
        attrs = [s.features.metadata({"site": value}) for value in ("HT", "KH", None, "unseen")]
        factors, support = table.factors(s.features.FIELDS, attrs)
        self.assertEqual(support.tolist(), [1, 1, 0, 0])
        self.assertGreater(factors[0, 1], factors[1, 1])
        adjusted = s._reweight(scores["blend"][:4], factors, np.arange(4))
        np.testing.assert_array_equal(adjusted[2:], scores["blend"][2:4])
        self.assertEqual(s._credit(adjusted, np.full(4, -1)).sum(), 0.)

    def test_reuse_controls_identity_and_saved_reader(self):
        records = panel()
        source = dict(rows_sha256="tiny", reserved_test_evaluated=False)
        with TemporaryDirectory() as directory, patch.object(s.sources, "from_cache", return_value=(records, source)), \
                patch.object(s.sources, "CORE", ("linear-a", "indus")), patch("builtins.print"):
            root = Path(directory)
            base, stage = root / "sequence", root / "p138"
            base.mkdir()
            stage.mkdir()
            old = s.old.run(root, base, "cpu", expected="tiny")
            with patch.object(s.old, "_fit", side_effect=AssertionError("Duplicate training")):
                result = s.run(root, root, stage, "cpu")
            self.assertEqual({p.name for p in stage.iterdir()}, {"scores.csv", "sequence.pt"})
            json.dumps(result, allow_nan=False)
            summary = {(r["dataset"], r["method"]): r for r in result["rows"]}
            for a in old["rows"]:
                key = a["arm"] + "/" + a["corpus"]
                b = summary[key, a["method"]]
                self.assertEqual(a["n"], b["n"])
                for metric in ("top1", "top3"):
                    self.assertAlmostEqual(a[metric], b[metric])
            for method in ("blend_site", "blend_metadata", "blend_shuffled"):
                self.assertAlmostEqual(summary["full/indus", method]["top1"], summary["full/indus", "blend"]["top1"])
            self.assertLess(result["details"]["selected"]["linear-a"]["training_parents"], 80)
            prediction = s.predict(stage, root, "linear-a", ["A"], ["C"], k=3, metadata={"site": "HT"})
            self.assertEqual(prediction["supported_fields"], 1)
            self.assertEqual(len(prediction["candidates"]), 3)
            self.assertNotIn("unseen", [r["token"] for r in prediction["candidates"]])
            json.dumps(prediction, allow_nan=False)
            with self.assertRaises(ValueError):
                s.predict(stage, root, "linear-a", ["A"], ["C"], metadata={"answer": "D"})
            with self.assertRaises(ValueError):
                s.run(root, root, stage, "cpu")
            other = root / "other"
            other.mkdir()
            source["rows_sha256"] = "changed"
            with self.assertRaisesRegex(ValueError, "original"):
                s.run(root, root, other, "cpu")
            source["rows_sha256"] = "tiny"
            checkpoint = base / "model.pt"
            data = torch.load(checkpoint, map_location="cpu", weights_only=True)
            data["arms"]["selected"]["vocabularies"]["linear-a"].reverse()
            torch.save(data, checkpoint)
            with self.assertRaisesRegex(ValueError, "vocabulary"):
                s.run(root, root, other, "cpu")
            with self.assertRaisesRegex(ValueError, "different"):
                s.predict(stage, root, "linear-a", ["A"], ["C"])

    def test_shared_section_bootstrap_and_joint_metadata_permutations(self):
        positive = np.array([[4., 1., 0., 0.], [2., -1., 0., 0.]])
        negative = positive.copy()
        negative[:, 1] *= -1
        parents = ["stone:1", "stone:2"]
        clusters = {"rosetta-G": (parents, positive), "rosetta-D": (parents, negative)}
        intervals = s._intervals(clusters)
        self.assertEqual(intervals["all"]["blend_vs_both_counts"], [0., 0.])
        self.assertLess(intervals["rosetta-G"]["blend_vs_both_counts"][0], 0.)
        records = panel()
        for r in records:
            r["motif"] = r["site"]
        part = s.features.partition(records)["linear-a"]
        data = s.old._data({"linear-a": part}, "full")["linear-a"]
        meta = s.Metadata(s._reference(part["train"], data))
        query = [s.features.metadata({"site": "HT", "motif": "HT"})]
        rotated = np.roll(np.arange(len(meta.attrs)), 1)
        factors, support = meta.factors(("site", "motif"), query, rotated)
        self.assertEqual(support.tolist(), [2])
        np.testing.assert_allclose(factors, meta.factors(("site",), query, rotated)[0])
        self.assertGreater(meta.factors(("site",), query)[0][0, 1], factors[0, 1])

    def test_reject_validation_reference_and_linked_editions(self):
        records = panel()
        with self.assertRaisesRegex(ValueError, "training"):
            s._reference(records, None)
        with self.assertRaises(ValueError):
            s.features.partition([dict(corpus="rosetta-H", group="h:s1", split="train", sequences=[["A"]]),
                                  dict(corpus="rosetta-G", group="g:s1", split="validation", sequences=[["X"]])])


if __name__ == "__main__":
    unittest.main()
