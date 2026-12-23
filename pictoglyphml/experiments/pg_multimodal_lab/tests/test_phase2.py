import io
import json
import tempfile
import tarfile
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from pictoglyphml.experiments.pg_multimodal_lab.data import Cohort, digest, read_rows, write_json, write_rows
from pictoglyphml.experiments.pg_multimodal_lab.phase2.__main__ import run, summarise
from pictoglyphml.experiments.pg_multimodal_lab.phase2.datasets import approve, catmus_rows, fetch, honkoku_rows, select_files, stage
from pictoglyphml.experiments.pg_multimodal_lab.phase2.research import BlockedData, chronology, context, execute, metadata_links, parallel_rank, relation, text_sequence


class PhaseTwoTests(unittest.TestCase):
    def test_download_budget_and_publisher_train(self):
        files = [SimpleNamespace(rfilename=n, size=s) for n, s in [("train/L-Lat.C-10.A.parquet", 10), ("train/L-Lat.C-12.B.parquet", 10), ("test/forbidden.parquet", 1), ("dev/forbidden.parquet", 1), ("train/large.parquet", 100)]]
        selected = select_files("catmus", files, 3, 20)
        self.assertEqual(len(selected), 2)
        self.assertTrue(all(n.startswith("train/") for n, _ in selected))

    def test_resumable_download_with_per_shard_cap(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "download"
            output.mkdir()
            names = ["train/L-Lat.C-7.A.parquet", "train/L-Lat.C-8.B.parquet", "train/L-Lat.C-9.big.parquet", "test/forbidden.parquet"]
            items = [SimpleNamespace(rfilename=n, size=size) for n, size in zip(names, [4, 4, 100000000, 4])]
            requested = []
            failed = True
            def fake_download(repo, name, *, repo_type, revision, local_dir):
                self.assertEqual(revision, "a" * 40)
                requested.append(name)
                if name == names[1] and failed:
                    raise RuntimeError("simulated CAS failure")
                path = Path(local_dir) / name
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(b"test")
                return str(path)
            api = SimpleNamespace(dataset_info=lambda *a, **kw: SimpleNamespace(sha="a" * 40, siblings=items))
            hub = SimpleNamespace(HfApi=lambda: api, hf_hub_download=fake_download)
            with patch.dict(sys.modules, {"huggingface_hub": hub}):
                with self.assertRaises(RuntimeError):
                    fetch("catmus", output, "main", 4, 1, resume=True, max_shard_mib=1, attempts=1)
                self.assertEqual(requested, names[:2])
                self.assertFalse((output / "download.json").exists())
                self.assertTrue((output / "download-progress.json").exists())
                failed = False
                fetch("catmus", output, "main", 4, 1, resume=True, max_shard_mib=1, attempts=1)
                self.assertEqual(requested, [*names[:2], names[1]])
                record = json.loads((output / "download.json").read_text())
                self.assertEqual([r["path"] for r in record["files"]], names[:2])
                with self.assertRaises(ValueError):
                    fetch("catmus", output, "main", 5, 1, resume=True, max_shard_mib=1)
                (output / names[0]).write_bytes(b"oops")
                with self.assertRaises(ValueError):
                    fetch("catmus", output, "main", 4, 1, resume=True, max_shard_mib=1)

    def test_dates_use_interval_and_group_unit(self):
        self.assertEqual(relation((901, 1000), (901, 1000), 100), 1)
        self.assertEqual(relation((901, 1000), (1001, 1100), 100), -1)
        self.assertEqual(relation((901, 1000), (1201, 1300), 100), 0)
        rows, vectors = [], []
        for i, start in enumerate([901, 901, 901, 1301, 1301, 1301]):
            for k in range(3):
                rows.append({"group": str(i), "source": "source", "script": "Latin", "date_min": str(start), "date_max": str(start + 99), "date_basis": "manuscript_century", "date_evidence": "reviewed catalogue"})
                vectors.append([1, 0] if i < 3 else [0, 1])
        result, pairs = chronology(rows, np.asarray(vectors), 100, 17, 20)
        self.assertEqual(result["artefacts"], 6)
        self.assertEqual(len(pairs), 15)
        self.assertEqual(result["auc"], 1)
        for row in rows:
            row["date_basis"] = "publication"
        with self.assertRaises(BlockedData):
            chronology(rows, np.asarray(vectors), 100, 17, 20)

    def test_text_target_excluded_and_rank(self):
        self.assertEqual(context(list("abc"), 1, 2, "causal"), (("a",), ()))
        self.assertEqual(context(list("abc"), 1, 2, "masked"), (("a",), ("c",)))
        row = lambda name, text: {"id": name, "group": name, "text": text, "text_evidence": "source"}
        cohort = Cohort([row("t", "abababab")], [row("v", "ababx")], set())
        results = text_sequence(cohort, "causal", 1, "real", 17)
        self.assertEqual(results[1]["rank"], 1)
        self.assertFalse(results[-1]["supported"])

    def test_review_gated_parallel_and_metadata_edges(self):
        def row(id, group, script, parallel):
            return {"id": id, "group": group, "source": "s", "script": script, "parallel_id": parallel, "parallel_kind": "passage_alignment", "parallel_evidence": "documented", "reviewer": "reviewer", "evidence": "rights review", "label": "", "style": parallel}
        train = [row("a", "g1", "Latin", "p1"), row("b", "g2", "Greek", "p1"), row("c", "g3", "Latin", "p2"), row("d", "g4", "Greek", "p2")]
        val = [row("e", "g5", "Greek", "p1"), row("f", "g6", "Latin", "p2")]
        cohort = Cohort(train, val, set())
        features = (np.array([[1., 0.], [1., 0.], [0., 1.], [0., 1.]]), np.eye(2))
        rows, d = parallel_rank(cohort, features, "passage", True, .25, "real", 17)
        self.assertTrue(all(r["top1"] for r in rows))
        self.assertEqual(d["modified_references"], 4)
        links, _ = metadata_links(cohort, features, "style", 0, "real", 17)
        self.assertTrue(all(r["top1"] for r in links))
        for r in val:
            r["parallel_evidence"] = ""
        with self.assertRaises(BlockedData):
            parallel_rank(cohort, features, "passage", True, 0., "real", 17)

    def test_honkoku_rejects_test_and_low_confidence(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "lines.tar"
            image = io.BytesIO()
            Image.new("L", (20, 10), 255).save(image, format="JPEG")
            with tarfile.open(path, "w") as archive:
                for key, split, distance, licence in [("ok", "train", .05, "CC-BY-4.0"), ("validation", "val", .01, "PDM-1.0"), ("test", "test", .0, "CC-BY-4.0"), ("noisy", "train", .2, "CC-BY-4.0"), ("restricted", "train", .0, "CC-BY-NC-4.0")]:
                    metadata = {"image_id": key, "item_id": key, "split": split, "plain_text": "あいう", "edit_distance": distance, "image_license": licence, "iiif_image_url": "https://example.test/image", "iiif_region_url": "https://example.test/region", "image_index": 0}
                    for suffix, content in [(".json", json.dumps(metadata).encode()), (".jpg", image.getvalue())]:
                        member = tarfile.TarInfo(key + suffix)
                        member.size = len(content)
                        archive.addfile(member, io.BytesIO(content))
            rows = [row for row, _ in honkoku_rows(path, "fixture")]
            self.assertEqual({row["id"] for row in rows}, {"honkoku:ok", "honkoku:validation"})
            self.assertEqual({row["partition"] for row in rows}, {"train", "validation"})
            self.assertTrue(all(row["alignment_status"] == "automatic_line_alignment_filtered" for row in rows))

    def test_catmus_preserves_original_row_offsets_and_quarantines_date_conflict(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as folder:
            shard = Path(folder) / "fixture.parquet"
            fields = {"im": {"bytes": b"fixture", "path": None}, "text": "text", "shelfmark": "Salamanca, Biblioteca Histórica USAL, 2011", "project": "fixture", "century": 14, "language": "Castilian", "region": "MainZone", "script_type": "style"}
            pq.write_table(pa.Table.from_pylist([dict(fields, gen_split="test"), dict(fields, gen_split="train"), dict(fields, gen_split="dev")]), shard)
            rows = [row for row, _ in catmus_rows(shard, "fixture")]
            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertEqual(row["source_reference"], "fixture#row=1")
            self.assertEqual(row["publisher_century"], "14")
            self.assertEqual(row["date_review"], "CONFLICT_PENDING")
            self.assertFalse(row["date_min"] or row["date_max"] or row["region"])
            self.assertEqual(row["layout_region"], "MainZone")
            pq.write_table(pa.Table.from_pylist([fields]), shard)
            with self.assertRaisesRegex(ValueError, "Unexpected CATMuS schema"):
                list(catmus_rows(shard, "fixture"))

    def test_catmus_fixture_staging_approval_and_alignment(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            download = root / "download"
            (download / "train").mkdir(parents=True)
            records = []
            for i in range(36):
                image = Image.new("L", (70, 12), 255)
                image.putpixel((i + 1, 4), 0)
                buffer = io.BytesIO()
                image.save(buffer, format="PNG")
                records.append({"im": {"bytes": buffer.getvalue(), "path": None}, "text": ("alpha beta" if i % 2 else "gamma delta") + str(i), "shelfmark": f"MS {i // 3}", "project": "fixture", "century": 11 + (i // 3) % 3, "language": "Latin", "region": "MainZone", "script_type": "style", "gen_split": "train"})
            records.extend([dict(records[0], gen_split="dev"), dict(records[1], gen_split="test"), dict(records[2], gen_split=None)])
            shard = download / "train/fixture.parquet"
            pq.write_table(pa.Table.from_pylist(records), shard)
            write_json(download / "download.json", {"kind": "catmus", "repository": "CATMuS/medieval", "revision": "a"*40, "files": [{"path": "train/fixture.parquet", "sha256": digest(shard)}], "publisher_test_used": False})
            staged = root / "stage"
            self.assertEqual(len(list(catmus_rows(shard, "fixture"))), 36)
            stage(download, staged, 3, 100, 17)
            manifest = staged / "manifest-staged.csv"
            rows = read_rows(manifest)
            self.assertEqual(len(rows), 36)
            self.assertTrue(all(r["training_approved"] == "false" for r in rows))
            self.assertTrue(all(r["publisher_gen_split"] == "train" and r["region"] == "" and r["layout_region"] == "MainZone" for r in rows))
            protected = root / "protected.csv"
            write_rows(protected, [{"id": "old", "group": "old", "sha256": "b"*64}])
            approved = root / "approved"
            approve(staged, digest(manifest), [(protected, digest(protected))], "test reviewer", "fixture review", approved)
            config = json.loads((approved / "config.json").read_text())
            cohort = Cohort.create(config)
            self.assertFalse({r["group"] for r in cohort.train} & {r["group"] for r in cohort.val})
            result_dir = root / "result"
            result_dir.mkdir()
            result = execute(config, {"family": "alignment", "view": "line-gradient", "method": "ridge", "text_mode": "chars", "control": "group_shuffle", "seed": 17}, result_dir)
            self.assertIn("image_to_text_paired", result["metrics"])
            run_root = root / "runs"
            args = SimpleNamespace(output=run_root, view=["line-gradient"], priority=[5], resume=False, limit=1, only_job=None, stop_on_failure=True)
            run(config, args)
            args.resume = True
            run(config, args)
            _, statuses = summarise(run_root)
            self.assertEqual(sum(r["status"] == "COMPLETE" for r in statuses), 2)
            overlap = root / "overlap.csv"
            write_rows(overlap, [{"id": "old", "group": "old", "sha256": rows[0]["sha256"]}])
            with self.assertRaises(ValueError):
                approve(staged, digest(manifest), [(overlap, digest(overlap))], "reviewer", "reference", root / "rejected")


if __name__ == "__main__":
    unittest.main()
