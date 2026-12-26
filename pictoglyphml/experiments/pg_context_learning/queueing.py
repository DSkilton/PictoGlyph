"""Use the existing gpuq database, session and shared lock for every CUDA fit."""
import json
import os
import subprocess
import sys
from pathlib import Path

from ..pg_extended_research.common import json_write, sha
from . import study

MODULE = "pictoglyphml.experiments.pg_context_learning"
FAILED = {"FAILED", "CANCELLED", "INTERRUPTED"}


def connect(directory):
    if not (directory / "gpuq/session.py").is_file():
        raise FileNotFoundError(f"Set GPUQ to the existing gpu-queue checkout. Missing {directory}/gpuq/session.py")
    sys.path.insert(0, str(directory))
    from gpuq.queue import Queue, default_home
    home = default_home().expanduser().resolve()
    if not (home / "queue.sqlite3").is_file():
        raise FileNotFoundError(f"No configured GPU queue in {home}. Check GPUQ_HOME and WSL account")
    return Queue(home)


def check_lock(queue, root):
    lock = root / "experiments/eligible-embeddings.lock"
    paths = [Path(p) for p in queue.settings()["locks"]]
    if not lock.is_file() or not any(p.is_file() and p.samefile(lock) for p in paths):
        raise RuntimeError(f"The PictoGlyph GPU lock must be registered with gpuq at {lock}")


def online(queue, directory, root):
    from gpuq.session import _status
    check_lock(queue, root)
    current = _status(queue.home)
    if not current and root.is_relative_to("/srv/research"):
        subprocess.run([sys.executable, "-B", "-m", "gpuq.session", "--home", str(queue.home), "ensure", "--mount", "/srv/research"],
                       cwd=directory, check=True)
        current = _status(queue.home)
    if current.get("state") != "ONLINE":
        raise RuntimeError("Check gpuq.session status. No healthy worker available")


def _state(queue, record):
    job = queue.get(record["id"])
    if job["project"] != "pictoglyph" or job["request_key"] != record["key"]:
        raise ValueError("Job identity mismatch. Check GPUQ_HOME")
    return job["state"]


def status(queue, output):
    path = output / "jobs.json"
    if not path.exists():
        print("No job receipts recorded")
        return {}
    records = json.loads(path.read_text())
    for phase, record in records.items():
        print(f"{phase}  job {record['id']}  {_state(queue, record)}  {record['log']}")
    return records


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
                               priority=50, min_free_mib=4096 if phase == "P33" else 2048, target="0")
            receipts[phase] = dict(id=job, key=key, attempt=attempt, log=str(queue.logs / f"{job}.log"),
                                   earlier=previous["earlier"] + [previous["id"]] if previous else [])
            json_write(path, receipts)
        status(queue, output)
        if queue.settings()["paused"]:
            print("The queue is paused. Your jobs will wait for you to resume it.")


def cuda_worker():
    import torch
    uuid = os.environ.get("GPUQ_GPU_UUID")
    job = os.environ.get("GPUQ_JOB_ID")
    if not job or not uuid or os.environ.get("CUDA_VISIBLE_DEVICES") != uuid or os.environ.get("GPUQ_PROJECT") != "pictoglyph":
        raise RuntimeError("Each CUDA phase must be assigned by the PictoGlyph gpuq worker")
    if torch.cuda.device_count() != 1 or (torch.tensor(6, device="cuda") * 7).item() != 42:
        raise RuntimeError("Worker CUDA check failed")
    props = torch.cuda.get_device_properties(0)
    actual = getattr(props, "uuid", None)
    if actual is not None and str(actual).lower().removeprefix("gpu-") != uuid.lower().removeprefix("gpu-"):
        raise RuntimeError("GPU UUID differs from the queue assignment")
    print(f"CUDA check passed on {props.name} for job {job}", flush=True)
    return dict(device="cuda", job=job, uuid=uuid, name=props.name, torch=str(torch.__version__), cuda=torch.version.cuda)
