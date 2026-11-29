import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import download_language_sources as subject


class LanguageSourcesTest(unittest.TestCase):
    def test_catalogue_is_pinned_and_text_only(self):
        entries = subject.catalogue()
        self.assertEqual(11, len(entries))
        for entry in entries.values():
            self.assertRegex(entry["git_commit"], r"^[0-9a-f]{40}$")
            self.assertIn(entry["git_commit"], entry["url"])
            self.assertEqual("linguistically_annotated_text", entry["kind"])
            self.assertTrue(entry["licence"].startswith("CC BY"))

    def test_preview_does_not_create_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "absent"
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(0, subject.main(["--root", str(root), "--ids", "ud-bengali", "ud-bengali"]))
            self.assertFalse(root.exists())
            rows = json.loads(out.getvalue())["sources"]
            self.assertEqual(1, len(rows))
            self.assertEqual("PLANNED", rows[0]["status"])
            self.assertFalse(rows[0]["trainingDataApproved"])

    def test_execute_requires_acknowledgement_and_explicit_selection(self):
        for argv in (["--execute", "--all"], ["--execute", "--acknowledge-access"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
                subject.main(argv)
            self.assertEqual(2, raised.exception.code)

    def test_new_source_delegates_without_force(self):
        with tempfile.TemporaryDirectory() as tmp:
            core = Mock()
            entry = subject.catalogue()["ud-latin"]
            root = Path(tmp)
            self.assertEqual("ACQUIRED_OR_RESUMED", subject.acquire(entry, root, 10, 20, core))
            core.download_one.assert_called_once_with(entry, root, 10, False, True, 20, False)

    def test_untracked_archive_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            entry = subject.catalogue()["ud-latin"]
            folder = Path(tmp) / entry["group"] / entry["id"]
            folder.mkdir(parents=True)
            (folder / entry["filename"]).write_bytes(b"untracked")
            core = Mock()
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                subject.acquire(entry, Path(tmp), 10, 20, core)
            core.download_one.assert_not_called()

    def test_changed_archive_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            entry = subject.catalogue()["ud-latin"]
            folder = Path(tmp) / entry["group"] / entry["id"]
            folder.mkdir(parents=True)
            archive = folder / entry["filename"]
            archive.write_bytes(b"changed")
            (folder / "acquisition.json").write_text(json.dumps({
                "source_url": entry["url"], "local_filename": archive.name, "sha256": "0" * 64
            }))
            core = Mock()
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                subject.acquire(entry, Path(tmp), 10, 20, core)
            core.download_one.assert_not_called()

    def test_verified_archive_is_reused(self):
        with tempfile.TemporaryDirectory() as tmp:
            entry = subject.catalogue()["ud-latin"]
            folder = Path(tmp) / entry["group"] / entry["id"]
            folder.mkdir(parents=True)
            archive = folder / entry["filename"]
            archive.write_bytes(b"archive")
            sha = subject.sha256_file(archive)
            (folder / "acquisition.json").write_text(json.dumps({
                "source_url": entry["url"], "local_filename": archive.name, "sha256": sha
            }))
            (folder / "extracted").mkdir()
            (folder / "inventory.json").write_text(json.dumps({"archive_sha256": sha}))
            core = Mock()
            self.assertEqual("VERIFIED_ARCHIVE_REUSED", subject.acquire(entry, Path(tmp), 10, 20, core))
            core.validate_archive.assert_called_once_with(archive)
            core.download_one.assert_not_called()


if __name__ == "__main__":
    unittest.main()
