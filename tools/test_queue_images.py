import argparse
from contextlib import redirect_stdout, redirect_stderr
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools import queue_images as batch


class Queue:
    def __init__(self, root):
        self.home = root / "queue"
        self.active = []

    def jobs(self, history):
        return self.active


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(redirect_stderr(io.StringIO()))
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.base = self.root / "post-submission"
        self.control = self.base / batch.CONTROL
        self.control.mkdir(parents=True)
        data = self.root / "data"
        data.mkdir()
        library = self.base / "library-preparation-20261223-191658"
        library.mkdir()
        (library / "configuration.json").write_text(json.dumps(dict(data_root=str(data))))
        self.queue = Queue(self.root)
        self.args = argparse.Namespace(action="prepare", with_p115=False)
        self.state = self.control / "launcher.json"

    def record(self):
        return batch.get_record(self.base, self.queue, self.args)

    def test_prepare_uses_existing_decisions_and_pins_direct_children(self):
        review = self.base / "decisions.csv"
        review.write_text("path,action,evidence\nexample,HOLD,\n")
        os.environ["SCOPE131"] = str(review)
        config = self.record()
        os.environ.clear()
        self.assertEqual(config, self.record())
        self.assertEqual(config["scope"], str(review))
        self.assertIn("example,HOLD", review.read_text())
        for key in ("out123", "out131", "audit"):
            self.assertEqual(Path(config[key]).parent, self.base)
            self.assertFalse(Path(config[key]).exists())
        os.environ["OUT131"] = str(self.base / "different")
        self.assertEqual(config, self.record())
        (self.base / "different").mkdir()
        with self.assertRaisesRegex(ValueError, "OUT131"):
            self.record()

    def test_active_ticket_and_scope_are_reused(self):
        self.args.with_p115 = True
        target = self.base / "previous"
        target.mkdir()
        (target / "plan.json").write_text(json.dumps(dict(root=str(self.root), output=str(target), reserved_test_evaluated=False, device="cuda")))
        (target / "plan.sha256").write_text(batch.sha(target / "plan.json"))
        command = ["python", "-m", batch.PREFIX + batch.MODULES["131"], "worker", "--output", str(target)]
        self.queue.active = [dict(project="pictoglyph", command=command)]
        config = self.record()
        self.assertEqual(config["out131"], str(target))
        self.assertEqual(config["previous"], str(self.base / "p107-p114-20261228-163257"))
        self.assertIsNone(config["scope"])
        with patch.object(batch, "submit_full") as full:
            batch.submit(config, self.queue, "131")
            full.assert_called_once_with(config, self.queue, target)
            self.queue.active.append(dict(project="pictoglyph", command=command[:-1]+["/another"]))
            with self.assertRaises(ValueError):
                batch.submit(config, self.queue, "131")

    def test_complete_flags_and_optional_joint_study(self):
        self.args.with_p115 = True
        config = self.record()
        with patch.object(batch, "cli") as cli, patch.object(batch, "submit_full") as full:
            self.assertEqual(batch.process(config, self.queue, self.state), 0)
            full.assert_called_once_with(config, self.queue, Path(config["out131"]))
        commands = [call.args for call in cli.call_args_list]
        self.assertEqual([c[0] for c in commands], ["tests", "115", "tests", "123", "tests", "123"])
        self.assertIn("--previous", commands[1])
        self.assertIn("--graph", commands[3])
        self.assertIn("--sequences", commands[3])
        self.assertIn("--resnet18", commands[3])
        self.assertIn("--panel", commands[3])
        self.assertNotIn("--resume", commands[3])
        self.assertEqual(commands[-1][1], "audit")

    def test_failed_stage_is_visible_and_independent_work_continues(self):
        config = self.record()
        def run(*args, **kwargs):
            if args[:2] == ("tests", "123"):
                raise RuntimeError("early suite test")
        with patch.object(batch, "cli", side_effect=run) as cli:
            self.assertEqual(batch.process(config, self.queue, self.state), 1)
        commands = [c.args[:2] for c in cli.call_args_list]
        self.assertNotIn(("123","submit"), commands)
        self.assertNotIn(("tests","131"), commands)
        self.assertIn(("123","audit"), commands)
        self.assertIn("early suite test", self.state.read_text())

    def test_monitor_follows_only_recorded_tickets(self):
        config = self.record()
        out = Path(config["out123"])
        out.mkdir()
        (out / "jobs.json").write_text(json.dumps({"P123": dict(id=20, key="test")}))
        with patch.object(batch.gpuq, "_state", side_effect=["RUNNING", "RUNNING", "SUCCEEDED", "FAILED"]), \
                patch.object(batch.image_catalogue, "refresh") as refresh:
            self.assertEqual(batch.follow(config, self.queue, self.control, 0), 0)
            self.assertEqual(refresh.call_count, 2)
            self.assertEqual(batch.follow(config, self.queue, self.control, 0), 1)

    def test_matching_run_beats_uncreated_timestamp_and_worker_is_recognised(self):
        earlier = self.base / "manual"
        earlier.mkdir()
        (earlier / "plan.sha256").touch()
        os.environ["OUT123"] = str(self.base / "fresh")
        with patch.object(batch.image_plans, "find_saved", side_effect=[earlier, None]):
            self.assertEqual(self.record()["out123"], str(earlier))
        cmd = ["python", "-m", "tools.image_worker", "worker", "--output", str(earlier)]
        self.queue.active = [dict(project="pictoglyph", command=cmd)]
        self.assertEqual(batch.candidates(self.queue, "131"), {earlier})

    def test_status_before_plans_does_not_submit(self):
        config = self.record()
        with patch.object(batch, "cli") as cli:
            self.assertEqual(batch.status(config, self.queue, self.state), 0)
            cli.assert_not_called()

    def test_incompatible_paths_refused(self):
        for key, value in [("OUT123", self.root / "outside"), ("OUT131", self.control)]:
            with patch.dict(os.environ, {key: str(value)}), self.assertRaises(ValueError):
                self.record()
        with patch.dict(os.environ, {"OUT123": str(self.base/"same"), "OUT131": str(self.base/"same")}), self.assertRaises(ValueError):
            self.record()

    def test_no_scope_confirmation_means_no_job(self):
        with patch("sys.argv", ["queue_images", "run"]), self.assertRaises(SystemExit), patch.object(batch.gpuq, "connect") as connect:
            batch.main()
        connect.assert_not_called()
