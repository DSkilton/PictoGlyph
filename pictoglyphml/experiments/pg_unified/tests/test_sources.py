import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from pictoglyphml.experiments.pg_unified import sources as s


def group(*forms):
    result = ET.Element("wds")
    for i, text in enumerate(forms):
        word = ET.SubElement(result, "w", n=str(i))
        ET.SubElement(word, "text").text = text
        ET.SubElement(word, "refs", nrefs="hidden")
    return result


def row(identity, split="train", names=None):
    return dict(group=identity, ids=names or [identity], ordered=True, split=split, tokens=["a", "b"],
                sequences=[["a"], ["b"]], region="Athens", material="stone", date_min=-20, date_max=-10)


class SourceTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.base = self.root / "post-submission"
        self.base.mkdir()

    def test_rosetta_breaks_exclude_english_hidden_markup_and_cross_links(self):
        xml = group("a", "b", "[", "supplied", "]", "c", "###", "d", "###", "English", "###", "gloss")
        self.assertEqual(list(s._runs(xml)), [["a", "b"], ["c"], ["d"]])
        for node in xml.findall("w/refs"):
            node.set("nrefs", "unrelated")
        self.assertEqual(list(s._runs(xml)), [["a", "b"], ["c"], ["d"]])

    def test_all_three_versions_hold_the_same_sections(self):
        archive = self.base / "ugarit.zip"
        archive.touch()
        docs = {}
        for i in range(1, 48):
            item = ET.Element("root")
            ET.SubElement(item, "title").text = f"Section {i}"
            ET.SubElement(item, "id").text = f"{i:05}"
            for index, lang in enumerate(s.corpus.LABELS):
                ET.SubElement(item, "language", {"{http://www.w3.org/XML/1998/namespace}lang": lang})
                column = group(f"w{i}", "###", "ignored")
                column.set("lnum", f"L{index + 1}")
                column.find("w").set("n", str(index))
                item.append(column)
            docs[f"{i:05}.xml"] = ET.tostring(item)
        with patch.object(s.corpus, "documents", return_value=docs):
            all_rows = list(s._rosetta(archive))
        self.assertEqual(len(all_rows), 3)
        for name, rows, info in all_rows:
            self.assertEqual([row["sequences"][0][0] for row in rows if row["split"] == "validation"],
                             [f"w{i}" for i in range(5, 48, 5)])
            self.assertEqual(len(rows), 47)
            self.assertEqual(info["unit"], "editorial word form")
            self.assertTrue(all(record["group"].startswith(name + ":") for record in rows))

    def test_optional_latin_excludes_shared_greek_component_and_preserves_splits(self):
        path = self.base / "contextual-cache" / f"isicily-{s.isicily.REVISION}.zip"
        path.parent.mkdir()
        with ZipFile(path, "w") as z:
            for name, authority in (("a", "HD000123"), ("b", "HD000151"), ("c", "HD000201")):
                z.writestr(f"ISicily-{s.isicily.REVISION}/inscriptions/{name}.xml",
                           f'<root><publicationStmt><idno type="EDH">{authority}</idno></publicationStmt></root>')
        greek = [row("a", names=["a", "b"]), row("c", "validation")]
        latin = [row("lire:abc")]
        aliases = {s._alias("EDH-ID", "151")}
        with patch.object(s.isicily, "load", return_value=({s.SICILY: greek}, {})), \
                patch.object(s, "_latin", return_value=(latin, aliases, {})):
            result = list(s._classical(self.root, True))
        self.assertEqual(len(result), 2)
        self.assertEqual(result[1][2]["excluded_shared_alias_groups"], 1)
        self.assertEqual([(r["group"], r["split"]) for r in result[1][1]], [("c", "validation")])
        self.assertEqual(result[1][1][0]["period"], "200–1 BCE")

    def test_lire_reads_only_approved_components_and_never_yields_reserved_tokens(self):
        path = self.root / "releases/lire-pilot-v1-approved/sequences.jsonl"
        path.parent.mkdir(parents=True)
        entries = []
        for i, split in enumerate(("train", "validation", "test")):
            entries.append(dict(id=f"lire:{i}", group=f"lire:component:{i}", partition=split,
                                signs=list(("AVE", "VALE", "HIDDEN")[i]), source=s.lire.SOURCE, reading_order_verified=True,
                                candidate_evidence=dict(source_aliases={"EDH-ID": str(i + 1)}),
                                context=dict(language="Latin", date_start=30, date_end=60)))
        path.write_text("".join(json.dumps(r) + "\n" for r in entries))
        review, approval = path.with_name("review.json"), path.with_name("approval.json")
        checks = dict.fromkeys(s.lire.CHECKS, True)
        review.write_text(json.dumps(dict(training_approved=True, approve_all_remaining_rows=True, reviewer="test",
                                          checks=checks, evidence=dict.fromkeys(s.lire.CHECKS, "fixture"))))
        approval.write_text(json.dumps(dict(training_approved=True, reviewer="test", checks=checks,
                                            sha256=s.sha(path), review_sha256=s.sha(review))))
        with patch.multiple(s.lire, RELEASE_SHA=s.sha(path), APPROVAL_SHA=s.sha(approval)):
            rows, aliases, info = s._latin(self.root)
            self.assertEqual([r["split"] for r in rows], ["train", "validation"])
            self.assertEqual(aliases, {("EDH", "1"), ("EDH", "2"), ("EDH", "3")})
            self.assertNotIn("HIDDEN", json.dumps(info))
            review.write_text("{}")
            with self.assertRaisesRegex(ValueError, "checksum"):
                s._latin(self.root)

    def test_unverified_or_missing_sources_never_fall_back(self):
        with self.assertRaisesRegex(ValueError, "sequences.jsonl"):
            s._latin(self.root)
        with self.assertRaisesRegex(ValueError, "plan.json"):
            s.load(self.base)
        with self.assertRaisesRegex(FileNotFoundError, "Ugarit"):
            s.from_cache(self.root)
        with self.assertRaisesRegex(ValueError, "boundaries"):
            s._ordered("test", dict(row("a"), ordered=False), {})
        with self.assertRaisesRegex(ValueError, "Unexpected P107"):
            list(s._signs(self.base, {}))

    def test_reordered_cached_projection_cannot_replace_source(self):
        cache = self.base / "cache"
        cache.touch()
        raw = [row("a"), row("b", "validation")]
        altered = [dict(raw[0], sequences=[["a", "b"]]), raw[1]]
        with patch.dict(s.cat.READERS, {"linear-a": (lambda _: [], None, None, "catalogue ID")}, clear=True), \
                patch.object(s.cat.sources, "cached", return_value=cache), \
                patch.object(s.cat.sources, "rows_for", return_value=(raw, {})), \
                patch.object(s.cat, "_metadata", return_value={}):
            self.assertEqual(len(list(s._signs(self.base, {"linear-a": raw}))), 1)
            with self.assertRaisesRegex(ValueError, "P107 order"):
                list(s._signs(self.base, {"linear-a": altered}))

    def test_reserved_or_duplicate_groups_rejected_and_digest_stable(self):
        rows = [s._ordered("toy", row("a"), {}), s._ordered("toy", row("b", "validation"), {})]
        with patch.object(s, "CORE", ("toy",)), patch.object(s, "_signs", return_value=[("toy", rows, {})]), \
                patch.object(s, "_rosetta", return_value=[]), patch.object(s, "_classical", return_value=[]):
            first, manifest = s._collect(self.root, False, "cached")
            rows.reverse()
            other, check = s._collect(self.root, False, "cached")
            self.assertEqual(first, other)
            self.assertEqual(manifest, json.loads(json.dumps(check)))
            self.assertEqual(manifest["corpora"]["toy"]["train_units"], 2)
            rows[1]["split"] = "test"
            with self.assertRaises(ValueError):
                s._collect(self.root, False, "cached")
            rows[1]["split"] = "train"
            rows[1]["group"] = rows[0]["group"]
            with self.assertRaises(ValueError):
                s._collect(self.root, False, "cached")
