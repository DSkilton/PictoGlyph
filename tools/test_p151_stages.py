import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import p151_stages as stages


def write(path, value):
    path.write_text(json.dumps(value))


class StageTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.dict(os.environ, PICTOGLYPH_RESEARCH_ROOT=str(self.root),
                                    PG_EXPERT_SCOPE="core", GPUQ="/path/to/gpu-queue"))
        (self.root / "post-submission").mkdir()
        self.jobs = {}
        self.queue = SimpleNamespace(home=self.root / "queue", logs=self.root / "logs", get=self.jobs.__getitem__)
        self.early = stages.experts.location(self.root, "core")
        self.late = stages.scaling.location(self.root, "core")
        self.progress = dict(status="COMPLETED_DEVELOPMENT", planned=6, completed=6, pending=[],
                             reserved_test_evaluated=False)
        self.prepare(self.early, "pg147")
        self.prepare(self.late, "pg150")
        self.db = self.late / "evidence.sqlite3"
        with stages.ledger.connect(self.db, write=True) as db:
            for output in (self.early, self.late):
                digest = stages.sha(output / "plan.json")
                db.execute("INSERT INTO studies(study,kind,origin) VALUES(?,?,?)", (digest, "verified", str(output)))
                for job, (arm, seed) in stages.experts.JOBS.items():
                    path = output / job / "metrics.json"
                    path.parent.mkdir()
                    write(path, [job, digest])
                    control = dict(method="counts", corpus="A", phase="P140", parents=1, n=2,
                                   top1=.5, top3=.5, gain_pp=0)
                    stages.ledger.record(db, digest, job, arm, seed, 1, path, stages.sha(path), [control])
        (self.late / "memory.html").write_text("P151")

    def prepare(self, output, prefix):
        output.mkdir()
        plan = dict(queue=str(self.queue.home), root=str(self.root), scope="core", output=str(output),
                    jobs=stages.experts.JOBS, epochs=8, reserved_test_evaluated=False, study=stages.experts.STUDY)
        if output == self.late:
            plan.update(study=stages.scaling.STUDY, anchor=stages.sha(self.early / "plan.json"),
                        cache=str(self.root), models=stages.scaling.fitting.GRID)
        write(output / "plan.json", plan)
        digest = stages.sha(output / "plan.json")
        (output / "plan.sha256").write_text(digest)
        tickets = {}
        for job in stages.experts.JOBS:
            key = f"{prefix}-{digest[:32]}-{job}-1"
            job_id = len(self.jobs) + 181
            tickets[job] = dict(key=key, id=job_id, attempt=1)
            self.jobs[job_id] = dict(project="pictoglyph", request_key=key, state="SUCCEEDED")
        write(output / "jobs.json", tickets)
        write(output / "progress.json", self.progress)

    def test_serial_execution_waits_only_for_current_tickets(self):
        self.jobs[181]["state"] = "RUNNING"
        self.jobs[188]["state"] = "QUEUED"
        commands = []
        def execute(command, *, cwd, **kwargs):
            self.assertEqual(cwd, stages.study.ROOT)
            if command[0] == "bash":
                commands.append(" ".join(command[1:]))
            else:
                self.assertEqual(command[-4:-1], ["--home", str(self.queue.home), "wait"])
                self.jobs[int(command[-1])]["state"] = "SUCCEEDED"
                commands.append(command[-1])
            return SimpleNamespace(returncode=0)
        with patch.object(stages.subprocess, "run", side_effect=execute):
            stages.run_stages(self.root, self.queue)
            self.assertEqual(commands, ["tools/queue_experts.sh run", "181", "tools/queue_experts.sh status --verify",
                                        "tools/queue_experts.sh images", "tools/queue_scaling.sh run", "188",
                                        "tools/queue_scaling.sh status --verify"])
            commands.clear()
            stages.run_stages(self.root, self.queue)
            self.assertEqual(len(commands), 5)

    def test_no_retry_loop_or_later_submission_on_failure(self):
        self.jobs[181]["state"] = "FAILED"
        with patch.object(stages, "_launch") as launch, self.assertRaisesRegex(RuntimeError, "181.log"):
            stages.run_stages(self.root, self.queue)
        launch.assert_called_once_with("experts", "run")

    def test_wrong_ticket_and_incomplete_progress(self):
        self.jobs[181]["request_key"] = "different"
        with patch.object(stages, "_launch"), self.assertRaisesRegex(ValueError, "identity"):
            stages.run_stages(self.root, self.queue)
        write(self.late / "progress.json", dict(self.progress, pending_anchor=["selected-s17"]))
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            stages.assert_finished(self.root)

    def test_evidence_requires_both_plans_and_matching_digests(self):
        path = self.early / "full-s17/metrics.json"
        original = path.read_bytes()
        path.write_text("changed")
        with self.assertRaisesRegex(RuntimeError, "P151 evidence"):
            stages.assert_finished(self.root)
        path.write_bytes(original)
        with stages.ledger.connect(self.db, write=True) as db:
            db.execute("DELETE FROM observations WHERE study=?", (stages.sha(self.late / "plan.json"),))
        with self.assertRaisesRegex(RuntimeError, "P151 evidence"):
            stages.assert_finished(self.root)
