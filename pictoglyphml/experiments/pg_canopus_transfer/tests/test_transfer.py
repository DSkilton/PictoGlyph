"""Offline transfer invariants and an optional replay of the cached editions."""

import hashlib
import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from pictoglyphml.experiments.pg_canopus_transfer import evaluate, model, sources
from pictoglyphml.experiments.pg_rosetta_research import corpus, signs


def training():
    texts = {lang: {i: (i,) for i in range(8)} for lang in "DG"}
    texts["D"][8] = (8,)
    forms = {"D": dict(enumerate("abcdefghx")), "G": dict(enumerate("αβγδεζηθ"))}
    return corpus.Corpus(texts, {("D", "G", i): {0: {0}} for i in range(8)}, forms, {})


def passages():
    return [sources.Clause(str(i), f"topic {i}", (x,), {"kom": (y,), **({"tanis": (y,)} if i else {})}, {})
            for i, (x, y) in enumerate(zip("abcde", "αβγδε"))]


class SourceTests(unittest.TestCase):
    def test_offline_missing_truncated_or_modified_cache(self):
        expected = ("https://example.invalid/", 3, hashlib.sha256(b"abc").hexdigest())
        with tempfile.TemporaryDirectory() as folder, patch.dict(sources.FILES, {"fixture": expected}), \
                patch("urllib.request.urlopen", side_effect=AssertionError):
            root = Path(folder)
            path = root / "fixture"
            with self.assertRaises(FileNotFoundError):
                sources.acquire(root, "fixture", offline=True)
            for payload in (b"ab", b"abd"):
                path.write_bytes(payload)
                with self.assertRaises(ValueError):
                    sources.acquire(root, "fixture", offline=False)
            path.write_bytes(b"abc")
            self.assertEqual(sources.acquire(root, "fixture", offline=True), path)

    def test_rosetta_provenance_checked_before_loading_corpus(self):
        inputs = dict(revision=corpus.REVISION, xml_sha256=corpus.XML_SHA256, tei_sha256=signs.SHA256)
        summary = dict(status="COMPLETED_DEVELOPMENT", reserved_test_evaluated=False, inputs=inputs)
        with tempfile.TemporaryDirectory() as folder:
            for change in (dict(status="PENDING"), dict(reserved_test_evaluated=True),
                           *(dict(inputs={**inputs, k: "changed"}) for k in inputs)):
                (Path(folder) / "summary.json").write_text(json.dumps({**summary, **change}), encoding="utf-8")
                with self.assertRaises(ValueError):
                    sources.rosetta(folder)

    def test_passage_keys_and_non_overlapping_half_open_spans(self):
        rows = sources.read_table("passages.csv")
        keys = {row["id"] for row in rows}
        self.assertEqual(len(keys), 40)
        self.assertEqual(len({row["tla_row"] for row in rows}), len(rows))
        for witness, count in (("kom", 40), ("tanis", 39)):
            spans = sorted((int(r[witness+"_start"]), int(r[witness+"_end"])) for r in rows if r[witness+"_start"])
            self.assertEqual(len(spans), count)
            self.assertTrue(all(0 <= a < b for a, b in spans))
            self.assertTrue(all(x[1] <= y[0] for x, y in zip(spans, spans[1:])))
        for ref in sources.read_table("probes.csv"):
            self.assertIn(ref["id"], keys)


class TransferTests(unittest.TestCase):
    def test_frozen_training_uses_paired_sections_and_deranged_controls(self):
        data = training()
        full = model.fit(data, "DG", "full", repeats=4)
        self.assertEqual(full.train, tuple(range(8)))
        self.assertNotIn("x", full.source.exact)
        self.assertEqual(full.fingerprint, model.fit(data, "DG", "full", repeats=4).fingerprint)
        for shifted in full.shift:
            self.assertCountEqual(shifted, full.train)
            self.assertTrue(all(i != j for i, j in zip(full.train, shifted)))
        for weights in (full.model.strength, full.linked, *full.shuffled):
            self.assertFalse(weights.flags.writeable)
        for seed in (17, 42, 73):
            selected = model.fit(data, "DG", f"selected-{seed}")
            self.assertEqual(len(selected.train), len(full.train)//2)
            self.assertLess(set(selected.train), set(full.train))

    def test_word_links_only_affect_supervised_evidence(self):
        data = training()
        left, right = [("a",), ("b",)], [("β",), ("α",)]
        before, _ = evaluate.predict(model.fit(data, "DG", "full"), left, right)
        after, _ = evaluate.predict(model.fit(replace(data, gold={}), "DG", "full"), left, right)
        self.assertFalse(np.array_equal(before["linked"], after["linked"]))
        for key in before.keys() - {"linked"}:
            np.testing.assert_array_equal(before[key], after[key])
        np.testing.assert_array_equal(before["combined"].argmax(axis=1), [1, 0])

    def test_mapping_prefers_exact_then_frequent_spelling_and_preserves_unknowns(self):
        greek = model.Lookup(["ὁ", "ὅ", "ὅ"], "G")
        self.assertEqual(greek.map(("ὁ", "Ο", "unknown")), ("ὁ", "ὅ", "unknown"))
        self.assertEqual(greek.map(("Ο",), raw=True), ("Ο",))
        self.assertEqual(model.Lookup(["it"], "D").map(("ꞽ(t).w",)), ("it",))

    def test_ties_at_top_three_boundary_and_invalid_evidence(self):
        row = evaluate.rank([3, 2, 1, 1, 1], 3)
        self.assertEqual((row["first"], row["last"], row["top1"]), (3, 5, 0))
        self.assertAlmostEqual(row["top3"], 1/3)
        self.assertAlmostEqual(row["rr"], (1/3 + 1/4 + 1/5)/3)
        scores = np.array([[[1, 1], [1, 0]], [[0, 1], [0, 1]]])
        np.testing.assert_allclose(evaluate.top_credit(scores, [1, 0]), [0.75, 0.5])
        with self.assertRaises(ValueError):
            evaluate.rank([1, np.nan], 0)

    def test_paired_cohorts_ignore_topics_and_order_and_reject_duplicates(self):
        clauses = passages()
        changed = [replace(c, topic="hidden", evidence={"note": "changed"}) for c in reversed(clauses)]
        for direction in ("DG", "GD"):
            full = model.fit(training(), direction, "full", repeats=3)
            rows, details, diagnostic = evaluate.evaluate(full, clauses, "kom-all")
            self.assertEqual((rows, details, diagnostic), evaluate.evaluate(full, changed, "kom-all"))
            self.assertEqual(len(diagnostic["shuffles"]), 3)
            self.assertEqual(diagnostic["combined"], 1.0)
            self.assertEqual(diagnostic["length"], 0.2)
            for cohort in ("kom-common", "tanis-common"):
                rows, details, diagnostic = evaluate.evaluate(full, clauses, cohort)
                self.assertEqual({r["id"] for r in details}, {"1", "2", "3", "4"})
                self.assertEqual({r["n"] for r in rows}, {4})
                self.assertFalse(diagnostic)
            with self.assertRaises(ValueError):
                evaluate.evaluate(full, clauses + [clauses[0]], "kom-all")

    def test_unseen_words_abstain_and_probes_reverse_indices(self):
        clause = sources.Clause("A", "", ("unknown",), {"kom": ("α", "β")}, {})
        spec = [dict(id="A", d_index="0", g_offset="1")]
        for direction, pair in (("DG", ("unknown", "β")), ("GD", ("β", "unknown"))):
            full = model.fit(training(), direction, "full")
            row, = evaluate.probes(full, [clause], spec)
            self.assertEqual((row["query"], row["expected"]), pair)
            self.assertEqual((row["abstain"], row["lexical_choices"], row["lexical_top1"]), (True, "", 0.0))

    @unittest.skipUnless(os.environ.get("PG_ROSETTA_DATA") and os.environ.get("PG_CANOPUS_DATA"),
                         "Set PG_ROSETTA_DATA and PG_CANOPUS_DATA for the cached replay")
    def test_pinned_transfer(self):
        with patch("urllib.request.urlopen", side_effect=AssertionError):
            data, _ = sources.rosetta(Path(os.environ["PG_ROSETTA_DATA"]))
            clauses, metadata = sources.load(Path(os.environ["PG_CANOPUS_DATA"]), offline=True)
        self.assertEqual(set(metadata), set(sources.WITNESSES.values()))
        self.assertEqual([c.key for c in clauses if "tanis" not in c.greek], ["C26"])
        spec = sources.read_table("probes.csv")
        for direction, top1 in (("DG", 0.2375), ("GD", 0.20833333333333334)):
            full = model.fit(data, direction, "full", repeats=2)
            self.assertEqual(len(full.train), 46)
            rows, _, diagnostic = evaluate.evaluate(full, clauses, "kom-all")
            self.assertEqual({r["n"] for r in rows}, {40})
            self.assertAlmostEqual(diagnostic["combined"], top1)
            self.assertEqual(diagnostic["coverage"]["D"]["tokens"], 747)
            self.assertEqual(diagnostic["coverage"]["G"]["tokens"], 520)
            probes = evaluate.probes(full, clauses, spec)
            self.assertEqual(len(probes), 29)
            ptolemy, = [p for p in probes if p["label"] == "Ptolemy"]
            self.assertEqual({ptolemy["query"], ptolemy["expected"]}, {"ptlwmys", "πτολεμαιωι"})
