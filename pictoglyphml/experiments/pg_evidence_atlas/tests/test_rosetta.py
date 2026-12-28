import unittest

from pictoglyphml.experiments.pg_evidence_atlas.rosetta import from_summary
from pictoglyphml.experiments.pg_rosetta_research import context


def example():
    a = [[1, .5, 0], [.5, 1, .25], [0, .25, 1]]
    b = [[1, .125, .5], [.125, 1, .25], [.5, .25, 1]]
    hd = dict(status="COMPLETE", sections=[2, 4, 7], graphs=[a, b], n=3)
    dg = dict(hd, graphs=[b, a])
    return dict(status="COMPLETED_DEVELOPMENT", reserved_test_evaluated=False,
                overlap_graphs={"primary": {"HD": hd, "DG": dg}}, corpus={"section_files": {"4": "25688"}})


class RosettaTests(unittest.TestCase):
    def test_overlap_views_keep_section_ids_and_positive_undirected_links_once(self):
        h, d, g = from_summary(example())
        self.assertEqual([len(x["edges"]) for x in (h, d, g)], [2, 3, 2])
        self.assertEqual(h["nodes"][1]["id"], g["nodes"][1]["id"])
        self.assertEqual(d["nodes"][1]["ugarit_id"], "25688")
        self.assertEqual([x["weight"] for x in d["edges"]], [.125, .5, .25])
        self.assertTrue(all(not x["directed"] and x["source"] != x["target"] for x in h["edges"]))

    def test_combined_primary_preserves_ties_and_reference_ids(self):
        graph = from_summary(dict(example(), P29=context.run()))[-1]
        self.assertEqual((len(graph["nodes"]),len(graph["edges"])), (6, 9))
        rosetta = [e["target"] for e in graph["edges"] if e["source"] == "pgkeys:artefact:rosetta-bm"]
        self.assertEqual(rosetta, ["pgkeys:artefact:canopus"])
        self.assertTrue(any(e["tied_leaders"] > 1 for e in graph["edges"]))
        self.assertTrue(graph["directed"])

    def test_missing_blocked_and_reserved(self):
        data = example()
        data["overlap_graphs"]["primary"]["HD"] = {"status": "BLOCKED_DATA"}
        self.assertEqual(len(from_summary(data)), 2)
        self.assertEqual(from_summary(dict(data, overlap_graphs={})), [])
        for missing in (True, None):
            with self.assertRaises(ValueError):
                from_summary(dict(data, reserved_test_evaluated=missing))

    def test_invalid_weights_duplicate_sections_unmatched_witness(self):
        for value in (-1, True, float("nan"), 0.125):
            data = example()
            data["overlap_graphs"]["primary"]["HD"]["graphs"][0][0][1] = value
            with self.assertRaises(ValueError):
                from_summary(data)
        data = example()
        data["overlap_graphs"]["primary"]["DG"]["sections"] = [4, 4, 7]
        with self.assertRaises(ValueError):
            from_summary(data)
        records = context.run()
        records["queries"]["combined"]["all"][0]["neighbours"] = ["unknown"]
        with self.assertRaises(ValueError):
            from_summary(dict(example(), P29=records))
