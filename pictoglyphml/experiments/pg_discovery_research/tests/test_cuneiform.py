import json
import unittest
from io import BytesIO
from zipfile import ZipFile

from pictoglyphml.experiments.pg_discovery_research import cuneiform as c


def start(n):
    return dict(node="d", type="line-start", ref=f"P000001.{n}")


def word(ref, signs):
    label = "P000001." + ref
    parts = [dict(id=f"{label}.{j}", gdl_utf8=s, v="ignored") for j, s in enumerate(signs)]
    return dict(node="l", ref=label, f=dict(lang="akk-x-neoass", gdl=parts, norm="ignored"))


def tablet(*nodes):
    return dict(project=c.PROJECT, type="cdl", textid="P000001", cdl=[dict(node="c", cdl=list(nodes))])


class CuneiformTests(unittest.TestCase):
    def test_no_reading_or_gap_bridges(self):
        a = word("1.1", ["𒀀", "𒀁", "𒀂", "𒀃𒀄", "𒀀", "x", "𒀁", "𒀀", "𒀀"])
        parts = a["f"]["gdl"]
        parts[1]["break"] = "missing"
        parts[7]["queried"] = "1"
        other = word("2.1", ["𒀂", "𒀃"])
        other["f"]["lang"] = "other"
        data = tablet(start(1), a, word("1.2", ["𒀁"]), word("1.4", ["𒀀"]),
                      start(2), other, word("2.2", ["𒀀"]))
        self.assertEqual(c._sequences(data), [list(s) for s in ("𒀀", "𒀂", "𒀀", "𒀁", "𒀀𒀁", "𒀀", "𒀀")])

    def test_only_identical_adjacent_word_refs_collapse(self):
        a = word("1.1", ["𒀀"])
        b = word("1.2", ["𒀂"])
        self.assertEqual(c._sequences(tablet(start(1), a, a, b)), [list("𒀀𒀂")])
        for nodes in ((start(2), a), (start(1), a, b, a), (start(1), a, word("1.1", ["𒀁"]))):
            with self.assertRaises(ValueError):
                c._sequences(tablet(*nodes))

    def test_public_tablets_and_duplicate_museum_guard(self):
        record = dict(project=c.PROJECT, public="yes", museum_no="K 01234+", object_type="tablet", id_text="P000001")
        for alias in (False, True):
            members = dict(P000001=record, X000002=record, P000003=dict(record, public="no"))
            if alias:
                members["P000002"] = dict(record, museum_no="K01234", id_text="P000002")
            with ZipFile(BytesIO(), "w") as archive:
                archive.writestr(c.PREFIX + "catalogue.json", json.dumps(dict(project=c.PROJECT, members=members)))
                data = tablet(start(1), word("1.1", ["𒀀", "𒀁", "𒀂"]))
                archive.writestr(c.PREFIX + "corpusjson/P000001.json", json.dumps(data))
                if alias:
                    with self.assertRaisesRegex(ValueError, "museum"):
                        c._records(archive)
                else:
                    self.assertEqual(c._records(archive), [("saao1:P000001", [list("𒀀𒀁𒀂")], None)])
