import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tools import queue_through_p151 as pipeline


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.output = self.root / "post-submission/original"
        self.output.mkdir(parents=True)
        self.queue = Mock(home=self.root / "queue")
        self.queue.settings.return_value = dict(paused=False)
        self.queue.jobs.return_value = []
        self.directory = self.root / "gpuq"
        self.enterContext(patch.object(pipeline.study.gpuq, "check_lock"))
        self.command = self.enterContext(patch.object(pipeline.subprocess, "run", return_value=SimpleNamespace(returncode=0)))
        self.query = self.enterContext(patch.object(pipeline.subprocess, "check_output"))
        self.sample = dict(free_mib=11154, host_available_mib=49386, host_commit_free_mib=51991, at=time.time())
        self.health = dict(hold=None, host_unavailable=False, samples=[self.sample], cooldown_seconds=0)
        self.probe = dict(health=self.health, policy=dict(hold=None, host_unavailable=False), probe_error=None)
        self.query.return_value = json.dumps(self.probe)

    def test_offline_worker_and_cuda_check(self):
        pipeline.ready(self.root, self.directory, self.queue, self.output)
        ensure, verify = [arg.args[0] for arg in self.command.call_args_list]
        self.assertEqual(ensure[-3:], ["ensure", "--mount", "/srv/research"])
        self.assertEqual(verify[-5:], ["verify", "--target", "0", "--timeout", "120"])

    def test_host_retries_and_holds_prevent_worker_start(self):
        self.sample["host_available_mib"] = None
        self.query.return_value = json.dumps(self.probe)
        with patch.object(pipeline.time, "sleep"), self.assertRaisesRegex(RuntimeError, "readings"):
            pipeline.ready(self.root, self.directory, self.queue, self.output)
        self.assertEqual(self.query.call_count, 2)
        self.health["hold"] = "reset"
        self.query.return_value = json.dumps(self.probe)
        with self.assertRaisesRegex(RuntimeError, "safety hold"):
            pipeline.ready(self.root, self.directory, self.queue, self.output)
        self.command.assert_not_called()

    def test_only_reconnect_to_recorded_tickets(self):
        self.queue.jobs.return_value = [dict(project="pictoglyph", id=289, request_key="pg139-eval-abc-2")]
        with self.assertRaisesRegex(RuntimeError, "other work"):
            pipeline.ready(self.root, self.directory, self.queue, self.output)
        self.command.assert_not_called()
        (self.output / "jobs.json").write_text(json.dumps({"full-matched-s17": dict(id=289, key="pg139-eval-abc-2")}))
        pipeline.ready(self.root, self.directory, self.queue, self.output)
        self.command.assert_called_once()
        self.assertIn("ensure", self.command.call_args.args[0])

    def test_wait_for_replacement_and_require_all_development_results(self):
        jobs = pipeline.resume.fit.matrix(1)
        plan = dict(root=str(self.root), source="source", previous="previous", jobs=jobs)
        ticket = dict(id=289, key="pg139-eval-abc-2", log="recovery.log")
        self.queue.get.return_value = dict(project="pictoglyph", request_key=ticket["key"], state="FAILED")
        self.enterContext(patch.object(pipeline.study, "locations", return_value=(self.output, "previous", "source", str(self.queue.home))))
        self.enterContext(patch.object(pipeline.study.gpuq, "connect", return_value=self.queue))
        self.enterContext(patch.object(pipeline.resume, "check_plan", return_value=plan))
        self.enterContext(patch.object(pipeline.resume, "checkpoint", return_value=("path", "state")))
        self.enterContext(patch.object(pipeline.resume, "submit", return_value=ticket))
        self.enterContext(patch.object(pipeline.study, "binding", return_value="binding"))
        self.enterContext(patch.object(pipeline, "ready"))
        stages = self.enterContext(patch.object(pipeline.p151_stages, "run_stages"))
        results = dict.fromkeys(jobs)
        del results[pipeline.resume.NAME]
        self.enterContext(patch.object(pipeline.study, "refresh", return_value=results))
        with self.assertRaisesRegex(RuntimeError, "recovery.log"):
            pipeline.run(self.root, self.directory, 116)
        self.assertEqual(self.command.call_args.args[0][-2:], ["wait", "289"])
        self.queue.get.return_value["state"] = "SUCCEEDED"
        with self.assertRaisesRegex(RuntimeError, "22 ResNet"):
            pipeline.run(self.root, self.directory, 116)
        proof = dict(original_job=116, validation_batch=16, epoch=24, binding="binding", checkpoint_sha256="state", backbone_updates=1)
        results[pipeline.resume.NAME] = dict(recovery=proof)
        with self.assertRaisesRegex(RuntimeError, "receipt"):
            pipeline.run(self.root, self.directory, 116)
        stages.assert_not_called()
        proof["backbone_updates"] = 0
        pipeline.run(self.root, self.directory, 116)
        stages.assert_called_once_with(self.root, self.queue)
