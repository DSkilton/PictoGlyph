"""Isolated Git tests for the local housekeeping command."""

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import research_housekeeping as h


class LocalTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.repo = self.base/"repo"
        self.repo.mkdir()
        self.enterContext(contextlib.chdir(self.repo))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        h.git("init", "-q", "-b", "development")
        h.git("config", "user.name", "Fixture")
        h.git("config", "user.email", "fixture@example.invalid")
        Path("module.py").write_text("current")
        h.git("add", "module.py")
        self.commit()
        self.enterContext(patch.object(h, "CANOPUS", h.git("rev-parse", "HEAD").strip()))
        self.previous = self.base/"pictoglyph-backup.fixture"
        self.previous.mkdir()
        (self.previous/"module.py").write_text("unique older content")
        self.notebook = Path(h.NOTEBOOK)
        self.notebook.write_text('{"cells":[]}')
        self.a, self.b = map(Path, h.FOLDERS)
        for folder in (self.a, self.b):
            folder.mkdir()
            (folder/"draft.tex").write_text("same")
        self.set_dates()

    def set_dates(self):
        for i, folder in enumerate((self.a, self.b)):
            os.utime(folder/"draft.tex", (100+i, 100+i))
            os.utime(folder, (110+i, 110+i))

    def commit(self):
        h.git("-c", "commit.gpgsign=false", "commit", "-qm", "fixture")

    def test_verified_move_preserves_originals_history_and_ignored_paths(self):
        Path("local work.py").write_text("private")
        (self.b/"extra").write_text("more")
        h.run(self.previous, True, True)
        dest, = self.base.glob("pictoglyph-private-*")
        self.assertFalse(self.a.exists())
        self.assertTrue(self.b.is_dir())
        self.assertTrue((dest/"COMPLETE").exists())
        self.assertEqual((dest/"files"/self.a/"draft.tex").read_text(), "same")
        self.assertEqual((dest/"files"/self.notebook).read_bytes(), self.notebook.read_bytes())
        self.assertEqual((dest/"files/local work.py").read_text(), "private")
        self.assertEqual((dest/"parked/module.py").read_bytes(), (self.previous/"module.py").read_bytes())
        self.assertEqual(json.loads((dest/"inventory.json").read_text())["comparison"]["module.py"], "different")
        self.assertIn("refs/heads/development", h.git("bundle", "list-heads", dest/"history.bundle"))
        self.assertEqual(h.git("diff", "--cached", "--name-only"), "")
        self.assertEqual(h.git("check-ignore", h.NOTEBOOK).strip(), h.NOTEBOOK)
        self.assertEqual(Path("module.py").read_text(), "current")
        h.run(self.previous, True, True)
        self.assertTrue(self.b.is_dir())

    def test_different_bytes_same_length_or_hidden_files_prevent_removal(self):
        (self.a/"draft.tex").write_text("diff")
        self.set_dates()
        h.run(self.previous, True, True)
        self.assertEqual((self.a/"draft.tex").read_text(), "diff")
        (self.a/"draft.tex").write_text("same")
        (self.a/".old").write_text("unique")
        self.set_dates()
        os.utime(self.a/".old", (1, 1))
        h.run(self.previous, True, True)
        self.assertEqual((self.a/".old").read_text(), "unique")

    def test_tied_conflicting_dates_empty_newer_and_reverse_order(self):
        def compare():
            return h.redundant({name: h.inventory(Path(name)) for name in h.FOLDERS})[0]
        os.utime(self.a, (111, 111))
        self.assertIsNone(compare())
        self.set_dates()
        os.utime(self.a/"draft.tex", (222, 222))
        self.assertIsNone(compare())
        (self.b/"draft.tex").unlink()
        self.assertIsNone(compare())
        (self.b/"draft.tex").write_text("same")
        self.set_dates()
        snapshots = [h.inventory(folder) for folder in (self.a, self.b)]
        self.assertEqual(h.redundant(dict(zip(h.FOLDERS, reversed(snapshots))))[0], str(self.b))

    def test_links_tracked_private_paths_and_incomplete_backup_block_move(self):
        (self.a/"link").symlink_to(self.notebook.resolve())
        with self.assertRaises(ValueError):
            h.run(self.previous, True, True)
        (self.a/"link").unlink()
        self.set_dates()
        with patch.object(h, "copy_checked", side_effect=OSError("full disk")), self.assertRaises(OSError):
            h.run(self.previous, True, True)
        h.git("add", "--", self.notebook)
        self.commit()
        with self.assertRaises(ValueError):
            h.run(self.previous, True, True)
        self.assertTrue(self.a.exists())
        self.assertTrue(self.b.exists())

    def test_preview_and_no_retirement(self):
        h.run(self.previous, False, True)
        self.assertFalse(list(self.base.glob("pictoglyph-private-*")))
        h.run(self.previous, True, False)
        self.assertTrue(self.a.exists())
        self.assertTrue(self.b.exists())
        self.assertEqual(h.git("ls-files", "--", h.NOTEBOOK), "")


if __name__ == "__main__":
    unittest.main()
