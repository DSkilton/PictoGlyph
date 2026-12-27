"""Use the existing gpuq database, session and shared lock for every CUDA fit."""
import json
import sys
from pathlib import Path

from ..pg_extended_research.common import json_write, sha
from ..pg_context_learning.queueing import _state, FAILED, check_lock, connect, cuda_worker, online, status
from . import study

MODULE = __package__


def enqueue(queue, output, plan, resume):
    check_lock(queue, Path(plan["root"]))
    path = output / "jobs.json"
    with study.lock(output / ".submit.lock"):
        done = study.refresh(output, plan)
        digest = sha(output / "plan.json")
        receipts = json.loads(path.read_text()) if path.is_file() else {}
        for phase in plan["phases"]:
            if all(f"{phase}-{arm}" in done for arm in plan["arms"]):
                continue
            previous = receipts.get(phase)
            attempt = 1
            if previous:
                state = _state(queue, previous)
                if state in ("QUEUED", "RUNNING"):
                    continue
                if state == "SUCCEEDED":
                    if not all(f"{phase}-{arm}" in study.saved(output, plan) for arm in plan["arms"]):
                        raise ValueError(f"{phase} succeeded but its outputs are missing")
                    continue
                if state not in FAILED or not resume:
                    raise ValueError(f"Check {phase} before retrying")
                attempt = previous["attempt"] + 1
            key = f"{phase.lower()}-{digest[:32]}-{attempt}"
            command = [sys.executable, "-B", "-u", "-m", MODULE, "worker", "--output", str(output),
                       "--phase", phase, "--plan-sha256", digest]
            job = queue.submit("pictoglyph", command, cwd=study.ROOT, key=key, name=f"{phase} {study.PHASES[phase]}",
                               priority=50, min_free_mib=4096 if phase in ("P53", "P54", "P56") else 2048, target="0")
            receipts[phase] = dict(id=job, key=key, attempt=attempt, log=str(queue.logs / f"{job}.log"),
                                   earlier=previous["earlier"] + [previous["id"]] if previous else [])
            json_write(path, receipts)
        status(queue, output)
        if queue.settings()["paused"]:
            print("The queue is paused. Your jobs will wait for you to resume it.")
