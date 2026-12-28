from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pictoglyphml.experiments.pg_evidence_atlas import builder


def graph():
    nodes = [dict(id="a", type="subject", label="KU-RO"), dict(id="b", type="object", label="HT 9")]
    return dict(title="Accounting", nodes=nodes, edges=[dict(source="a", target="b", relation="on")])


def embedded(page):
    text = page.split('<script type="application/json" id="graphs">', 1)[1].split("</script>", 1)[0]
    return json.loads(text)


def save(path, data):
    raw = json.dumps(data).encode()
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


class BuilderTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()

    def test_validate_limits_endpoints_and_reference_edge_names(self):
        item = graph()
        a, b = item["nodes"]
        edge = item["edges"][0]
        cases = [None, dict(item, reserved_test_evaluated=True), dict(item, nodes=[]),
                 dict(item, nodes=[a, a]), dict(item, nodes=[a, dict(b, label=" ")]),
                 dict(item, nodes=[a, dict(b, id=1)]), dict(item, edges=[dict(edge, target="missing")]),
                 dict(item, edges=[dict(edge, relation="")]), dict(item, nodes=[a] * 25001),
                 dict(item, edges=[edge] * 80001)]
        for index, bad in enumerate(cases):
            with self.subTest(index=index), self.assertRaises(ValueError):
                builder.validate(bad)
        reference = builder.validate(builder.reference())
        self.assertEqual(reference["scope"], "reference_only")
        self.assertFalse(reference["training_approved"])
        self.assertTrue(any(n["id"] == "pgkeys:artefact:rosetta-bm" for n in reference["nodes"]))

    def test_embedded_json_round_trip_and_duplicate_snapshots(self):
        first = graph()
        payload = '</script><script id="untrusted">bad()</script> 𐘀'
        first["nodes"][0]["label"] = payload
        duplicate = dict(first, title="Second copy")
        changed = dict(first, edges=[dict(first["edges"][0], relation="near")])
        page = builder.build([first, duplicate, changed])
        self.assertEqual(embedded(page), [first, changed])
        self.assertNotIn(payload, page)
        self.assertNotIn('script id="untrusted"', page)
        for token in ("/*GRAPHS*/", "/*STYLE*/", "/*APP*/"):
            self.assertNotIn(token, page)

    def test_output_is_private_exclusive_and_validated_first(self):
        target = self.root / "atlas.html"
        with self.assertRaises(ValueError):
            builder.write(self.root / "atlas.json", [graph()])
        with self.assertRaises(ValueError):
            builder.write(target, [])
        with self.assertRaises(ValueError):
            builder.write(target, [dict(graph(), weight=float("nan"))])
        self.assertFalse(target.exists())
        builder.write(target, [graph()])
        prior = target.read_bytes()
        self.assertEqual(embedded(prior.decode()), [graph()])
        self.assertFalse(target.stat().st_mode & 0o077)
        with self.assertRaises(FileExistsError):
            builder.write(target, [builder.reference()])
        self.assertEqual(target.read_bytes(), prior)
        link = self.root / "alias.html"
        link.symlink_to(self.root / "other.html")
        with self.assertRaises(FileExistsError):
            builder.write(link, [graph()])
        self.assertFalse(link.exists())

    def test_scan_scope_external_links_and_unverified_files(self):
        base = self.root / "post-submission"
        folder = base / "p83-p90-20261228#"
        nested = folder / "view"
        nested.mkdir(parents=True)
        rosetta = base / "rosetta-20261226"
        rosetta.mkdir()
        evidence, local, summary = folder / "evidence-graph.json", nested / "graph.json", rosetta / "summary.json"
        for path in (evidence, local, summary, folder / "summary.json", self.root / "graph.json"):
            save(path, graph())
        (base / "outside").symlink_to(self.root, target_is_directory=True)
        (folder / "outside").symlink_to(self.root, target_is_directory=True)
        self.assertCountEqual(builder.series(self.root), [summary, evidence, local])
        with self.assertRaises(ValueError):
            builder.from_file(evidence, checked=True)
        self.assertEqual(builder.from_file(local)[0]["category"], "Local")
        link = self.root / "alias.json"
        link.symlink_to(local)
        with self.assertRaises(ValueError):
            builder.from_file(link)
        with patch.object(builder, "LIMIT", 10), self.assertRaises(ValueError):
            builder.read(local)

    def test_completed_study_is_rebuilt_before_display(self):
        from pictoglyphml.experiments.pg_accounting_research import graph as accounts, study

        folder = self.root / "p83-p90-20261228"
        folder.mkdir()
        plan = dict(output=str(folder), phases=list(study.PHASES), arms=list(study.ARMS), public_only=True,
                    device="cpu", reserved_test_evaluated=False)
        digest = save(folder / "plan.json", plan)
        (folder / "plan.sha256").write_text(digest)
        path = folder / "evidence-graph.json"
        save(path, dict(graph(), plan_sha256=digest))
        with self.assertRaisesRegex(ValueError, "incomplete"):
            builder.from_file(path, checked=True)
        results = {}
        for phase in plan["phases"]:
            for arm in plan["arms"]:
                key = f"{phase}-{arm}"
                run = folder / key
                run.mkdir()
                results[key] = dict(phase=phase, arm=arm, reserved_test_evaluated=False, plan_sha256=digest,
                                    checksums={}, rows=[dict(metric="example", value=1)])
                checksum = save(run / "results.json", results[key])
                (run / "results.sha256").write_text(checksum)
        expected, _, _ = accounts.build(folder, results, digest)
        save(path, expected)
        atlas = builder.from_file(path, checked=True)[0]
        self.assertEqual(atlas["nodes"], expected["nodes"])
        self.assertEqual(atlas["category"], "Research")
        save(path, dict(expected, nodes=expected["nodes"][:-1]))
        with self.assertRaisesRegex(ValueError, "differs"):
            builder.from_file(path, checked=True)
        save(path, expected)
        (folder / "P83-full/results.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            builder.from_file(path, checked=True)
