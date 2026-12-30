"""Run the paired core studies in order, verifying their actual queue tickets and receipts."""
import json
import os
import subprocess
import sys
from pathlib import Path

from pictoglyphml.experiments.pg_context_learning import queueing, study
from pictoglyphml.experiments.pg_expert_memory import ledger
from pictoglyphml.experiments.pg_experts import study as experts
from pictoglyphml.experiments.pg_extended_research.common import sha
from pictoglyphml.experiments.pg_scaling import study as scaling


def _launch(group, *args):
    subprocess.run(["bash", f"tools/queue_{group}.sh", *args], cwd=study.ROOT, check=True)


def _wait(output, queue, prefix):
    plan = study.read_plan(output)
    digest = sha(output / "plan.json")
    tickets = json.loads((output / "jobs.json").read_bytes())
    if plan["queue"] != str(queue.home) or plan["jobs"] != experts.JOBS or set(tickets) != set(experts.JOBS):
        raise ValueError(f"Expected all six tickets from the original queue in {output}")
    for name in experts.JOBS:
        ticket = tickets[name]
        job = ticket["id"]
        if type(job) is not int or job <= 0 or ticket["key"] != f"{prefix}-{digest[:32]}-{name}-{ticket['attempt']}":
            raise ValueError(f"Unexpected ticket for {name} in {output}")
        state = queueing._state(queue, ticket)
        log = queue.logs / f"{job}.log"
        if state in ("QUEUED", "RUNNING"):
            print(f"Waiting for {name} · job {job} · {log}", flush=True)
            command = [sys.executable, "-B", os.environ["GPUQ"], "--home", str(queue.home), "wait", str(job)]
            if subprocess.run(command, cwd=study.ROOT).returncode:
                raise RuntimeError(f"Wait failed for {name} · job {job} · check {log}")
            state = queueing._state(queue, ticket)
        if state != "SUCCEEDED":
            raise RuntimeError(f"{name} · job {job} · {state} · check {log}")


def _complete(output):
    progress = json.loads((output / "progress.json").read_bytes())
    if (progress["status"] != "COMPLETED_DEVELOPMENT" or progress["pending"] or progress.get("pending_anchor")
            or progress["planned"] != len(experts.JOBS) or progress["completed"] != len(experts.JOBS)
            or progress["reserved_test_evaluated"] is not False):
        raise RuntimeError(f"Study incomplete or missing controls in {output}")


def assert_finished(root):
    early, late = experts.location(root, "core"), scaling.location(root, "core")
    if scaling.load(late)["anchor"] != sha(early / "plan.json"):
        raise ValueError("Scaling results do not use the original P141 comparison")
    with ledger.connect(late / "evidence.sqlite3") as db:
        for output in (early, late):
            _complete(output)
            digest = sha(output / "plan.json")
            rows = db.execute("SELECT DISTINCT job, result_sha256 FROM evidence WHERE study=?", (digest,))
            expected = {job: sha(output / job / "metrics.json") for job in experts.JOBS}
            if dict(rows) != expected:
                raise RuntimeError(f"Missing or mismatched P151 evidence for {output}")
    if not (late / "memory.html").is_file():
        raise RuntimeError(f"Missing memory report in {late}")
    print(f"Verified both studies and 12 run checksums in P151 · {late / 'memory.html'}", flush=True)


def run_stages(root, queue):
    if os.environ.get("PG_EXPERT_SCOPE", "core") != "core" or Path(os.environ["PICTOGLYPH_RESEARCH_ROOT"]) != root:
        raise ValueError("Expected the core scope and original research root")
    early, late = experts.location(root, "core"), scaling.location(root, "core")
    if late.exists() and scaling.load(late)["anchor"] != sha(early / "plan.json"):
        raise ValueError("Preserve the existing scaling run. Its P141 source differs.")
    _launch("experts", "run")
    _wait(early, queue, "pg147")
    _launch("experts", "status", "--verify")
    _complete(early)
    _launch("experts", "images")
    _launch("scaling", "run")
    _wait(late, queue, "pg150")
    _launch("scaling", "status", "--verify")
    assert_finished(root)
