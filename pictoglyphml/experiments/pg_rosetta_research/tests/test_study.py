"""Offline invariants and an opt-in replay of both pinned Rosetta editions."""

import io
import itertools
import json
import os
import tempfile
import unittest
import zipfile
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree as ET

import numpy as np

from pictoglyphml.experiments.pg_rosetta_research import align, blind, corpus, report, signs, structure, study


def group(*forms):
    root = ET.Element("wds")
    for i, form in enumerate(forms):
        word = ET.SubElement(root, "w", n=str(i))
        ET.SubElement(word, "text").text = form
        ET.SubElement(word, "refs", nrefs="")
    return root


def sections():
    languages = "".join(f'<language xml:lang="{name}"/>' for name in corpus.LABELS)
    columns = []
    for idx, (stream, word) in enumerate(zip("HDG", ("a", "b", "γ")), 1):
        refs = "|".join(s for s in "HDG" if s != stream)
        columns.append(f'<wds lnum="L{idx}"><w n="{stream}"><text>{word}</text><refs nrefs="{refs}"/></w>'
                       '<w><text>###</text></w><w><text>English</text></w></wds>')
    return {f"{i:05}.xml": f"<root><id>{i:05}</id><title>Section {i}</title>{languages}{''.join(columns)}</root>"
            for i in range(1, 48)}


class CorpusTests(unittest.TestCase):
    def test_english_markers_and_editorial_variants(self):
        g = group("|x+1", "a", "[", "added", "]", "###", "{", "lost", "}", "β", "###", "English", "###", "gloss")
        self.assertEqual([v for _, v, _ in corpus.tokens(g, True)], ["a", "β"])
        self.assertEqual([v for _, v, _ in corpus.tokens(g, False)], ["a", "added", "lost", "β"])
        self.assertEqual(corpus.source_words(group("[", "…", "]")), [])
        for invalid in (("a",), ("a", "###", "b", "###", "c"), ("[", "a", "###", "b"), ("]", "a", "###", "b")):
            with self.assertRaises(ValueError):
                list(corpus.tokens(group(*invalid), True))

    def test_reference_layout_and_english_exclusion(self):
        docs = sections()
        data = corpus.parse(docs)
        self.assertEqual(data.gold["D", "G", 1], {0: {0}})
        self.assertEqual(data.forms["G"], {0: "γ"})
        self.assertEqual(data, corpus.parse({k: v.replace("English", "changed") for k, v in docs.items()}))
        for before, after in (('lnum="L1"', 'lnum="L3"'), ('nrefs="D|G"', 'nrefs="D"'),
                              ('n="D"', 'n="G"'), ('lang="GRC"', 'lang="EGY"')):
            with self.assertRaises(ValueError):
                corpus.parse({**docs, "00001.xml": docs["00001.xml"].replace(before, after)})
        docs.pop("00001.xml")
        with self.assertRaises(ValueError):
            corpus.parse(docs)

    def test_reject_unpinned_sources(self):
        payload = io.BytesIO()
        with zipfile.ZipFile(payload, "w") as archive:
            for name, xml in sections().items():
                archive.writestr(name, xml)
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            corpus.documents(payload.getvalue())
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "berlin.xml"
            file.write_bytes(b"<invalid/>")
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                signs.load(file)


class AlignmentTests(unittest.TestCase):
    def test_fold_guards_paired_queries_and_shuffle(self):
        with self.assertRaises(ValueError):
            align.partition(range(8), 0, "full")
        data = corpus.parse(sections())
        report, _ = align.run(data)
        self.assertEqual(set(report), {"".join(p) for p in itertools.permutations("HDG", 2)})
        for arms in report.values():
            for phase in ("P27", "P28"):
                self.assertEqual(len({a[phase]["queries_sha256"] for a in arms.values()}), 1)
            self.assertEqual([i for f in arms["full"]["folds"] for i in f["held_out"]], list(range(1, 48)))
            for arm, result in arms.items():
                for fold, full in zip(result["folds"], arms["full"]["folds"]):
                    self.assertEqual(fold["held_out"], full["held_out"])
                    self.assertFalse(set(fold["train"]) & set(fold["held_out"]))
                    self.assertLessEqual(set(fold["train"]), set(full["train"]))
                    if arm != "full":
                        self.assertEqual(len(fold["train"]), len(full["train"]) // 2)
                    self.assertCountEqual(fold["train"], fold["shuffled_targets"])
                    self.assertTrue(all(a != b for a, b in zip(fold["train"], fold["shuffled_targets"])))

    def test_unknown_and_ties(self):
        model = align.Lexicon([((1, 2), (4, 5))])
        self.assertTrue(np.allclose(model.evidence((8,), (4, 9)), 0))
        self.assertAlmostEqual(align.credit(np.ones(3), {0, 2}), 2/3)
        row, = align.token_rows(2, (8,), (4, 5), model, model, {0: {1}})
        self.assertIsNone(row["prediction"])
        self.assertEqual(row["combined"], 0.5)
        for candidates in ([(1, (4,))], [(2, (4,)), (2, (5,))]):
            with self.assertRaises(ValueError):
                align.passage_row(2, (1,), candidates, model, model)

    def test_relabelling_targets_cannot_change_predictions(self):
        data = corpus.parse(sections())
        texts = {s: {i: (0, 1, i % 3) for i in range(1, 13)} for s in "HDG"}
        data = replace(data, texts=texts)
        changed = replace(data, gold={k: {0: {2}} for k in data.gold}, forms={}, audit={})
        _, left, before = align.experiment(data, "D", "G", "full")
        _, right, after = align.experiment(changed, "D", "G", "full")
        self.assertEqual(before, after)
        self.assertEqual([r["prediction"] for r in left], [r["prediction"] for r in right])
        self.assertNotEqual([r["combined"] for r in left], [r["combined"] for r in right])


class BlindTests(unittest.TestCase):
    def test_anonymous_token_ids_and_candidate_order(self):
        rows = [(0, 1, 2), (3, 1), (3, 3, 4, 1), (3,)]
        ids = [2, 0, 3, 1]
        hidden = [tuple(101 - 7*x for x in reversed(rows[i])) for i in ids]
        a, b = blind.compare(rows, rows), blind.compare(rows, hidden)
        for method in ("length", "recurrence"):
            self.assertTrue(np.allclose(a[method][:, ids], b[method]))
            self.assertAlmostEqual(blind.score(b[method], np.argsort(ids), permutations=9)["top1"], 1)
        self.assertAlmostEqual(blind.similarity(blind.profile(rows)[0], blind.profile(hidden)[0]), 1)

    def test_no_preferred_pair_or_position_for_ties(self):
        scores = blind.score(np.ones((4, 4)), np.arange(4), permutations=9)
        self.assertEqual((scores["top1"], scores["permutation_tail"]), (0.25, 1))
        rows = {s: [(1, 2)] * 4 for s in "HDG"}
        self.assertEqual(blind.matched_counts(rows, repeats=5)["wins"], {"tie": 5})
        with self.assertRaises(ValueError):
            blind.run({s: {i: (1,) for i in range(3)} for s in "HDG"})


class SignTests(unittest.TestCase):
    def test_markup_is_hidden_and_gaps_break_patterns(self):
        template = '<zone n="hieroglyphic_version">{}</zone>'
        line = '<line n="x+{}"><seg rend="cartouche">𓀀𓀁𓀂𓀃</seg>𓀄<gap/>𓀅𓀆<g ref="#X"/>𓀇𓀈</line>'
        payload = '<TEI>' + template.format("".join(line.format(i) for i in range(1, 15))) + '</TEI>'
        lines, truth = signs.decode(payload)
        self.assertEqual(lines[1], "𓀀𓀁𓀂𓀃𓀄|𓀅𓀆|𓀇𓀈")
        self.assertEqual(sum(truth[1]), 4)
        unmarked, hidden = signs.decode(payload.replace('rend="cartouche"', ""))
        self.assertFalse(any(hidden[1]))
        self.assertEqual(signs.repeats(lines), signs.repeats(unmarked))
        self.assertEqual(signs.repeats(lines)[0][0], "𓀀𓀁𓀂𓀃𓀄")
        self.assertFalse(signs.repeats({1: lines[1] * 3, 2: lines[2]}))


class StudyTests(unittest.TestCase):
    def test_overlap_graph_is_independent_of_spelling_and_order_inside_sections(self):
        first = {i: (i, i // 2, i % 5) for i in range(20)}
        second = {i: tuple(f"token-{x}" for x in reversed(row)) for i, row in first.items()}
        r = structure.compare(first, second, repeats=49)
        self.assertEqual(r["graphs"][0], r["graphs"][1])
        self.assertAlmostEqual(r["correlation"], 1)
        self.assertLess(r["shuffle"]["mean"], 0.5)
        self.assertEqual(structure.compare(first, dict.fromkeys(first, (1,)))["status"], "BLOCKED_DATA")
        with self.assertRaises(ValueError):
            structure.compare(first, {1: (1,)})

    def test_graph_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            with self.assertRaises(FileExistsError):
                study.execute(path)
            summary = {**study.check_keys(None), "scope": "reference_only", "snapshot": {"bridges": 2}}
            study.save(path/"summary.json", summary)
            study.save(path/"graph.json", study.build_graph())
            self.assertEqual(study.check_keys(path)["bridges_reported"], 2)
            study.save(path/"graph.json", {})
            with self.assertRaises(ValueError):
                study.check_keys(path)
            study.save(path/"summary.json", {**summary, "catalogue_sha256": "0"*64})
            with self.assertRaisesRegex(ValueError, "catalogue"):
                study.check_keys(path)

    def test_name_diagnostic_counts_only_scored_full_direction(self):
        data = corpus.Corpus({"D": {1: (0, 0), 2: (0,)}, "G": {1: (6,)}}, {}, {"D": {0: "Ptlwmyꜣs"}}, {})
        row = dict(direction="DG", arm="full", section=1, index=0, position=0, combined=0.5)
        result = study.name_diagnostic(data, [row, dict(row, arm="selected-17"), dict(row, direction="GD")])
        self.assertEqual((result["total"], result["scorable"], result["correct"]), (2, 1, 0.5))

    @unittest.skipUnless(os.environ.get("PG_ROSETTA_DATA"), "Set PG_ROSETTA_DATA to replay the cached editions")
    def test_real_editions(self):
        data = Path(os.environ["PG_ROSETTA_DATA"])
        with tempfile.TemporaryDirectory() as folder, patch("urllib.request.urlopen", side_effect=AssertionError):
            output = Path(folder) / "replay"
            study.execute(output, archive=data/"ugarit.zip", tei=data/"berlin.xml")
            result = json.loads((output/"summary.json").read_text(encoding="utf-8"))
            self.assertFalse(result["reserved_test_evaluated"])
            self.assertFalse(result["training_release_created"])
            self.assertEqual(result["P30"]["primary"]["n"], 19)
            self.assertEqual(result["P30"]["primary"]["closest_pairs"], ["HD"])
            self.assertEqual(result["signs"]["unicode_signs"], 1422)
            self.assertEqual(result["signs"]["patterns"][1]["inside_cartouche"], 3)
            self.assertEqual(len(result["comparisons"]), 12)
            self.assertEqual(result["alignment"]["DG"]["full"]["P28"]["n"], 46)
            self.assertEqual(result["alignment"]["HD"]["full"]["P27"]["n"], 679)
            name = result["name_example"]
            self.assertEqual((name["total"], name["scorable"], name["correct"]), (11, 9, 5))
            self.assertEqual(result["P30"]["dot_joined"]["matched_counts"]["wins"], {"HG": 200})
            self.assertAlmostEqual(result["overlap_graphs"]["primary"]["DG"]["correlation"], 0.48289, places=5)
            report.render(output/"index.html", result)
            html = (output/"index.html").read_text(encoding="utf-8")
            self.assertIn("14 / 46", html)
            self.assertIn("Canopus Decree", html)
            self.assertNotIn("<script", html)
