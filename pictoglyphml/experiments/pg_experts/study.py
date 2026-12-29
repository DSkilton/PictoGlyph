"""Six independent jobs. Verify inputs, queue identities and training receipts on reuse."""
import json
from pathlib import Path
import platform
import sys
import tempfile

import numpy as np
import torch

from ..pg_context_learning import queueing as gpuq
from ..pg_context_learning.study import ROOT, check_mount, lock, read_plan
from ..pg_extended_research.common import json_write, sha
from ..pg_image_library import workflow
from ..pg_unified import sources
from . import experiment, panels, report, training

STUDY = "experts-140-147-v1"
JOBS = {f"{arm}-s{seed}": [arm, seed] for seed in (17, 29, 43) for arm in ("selected", "full")}
REQUIRED = {"metrics.json", "reader.pt"}
HERE = Path(__file__).resolve().parent


def environment():
    files = [p for p in HERE.glob("*.py") if p.name != "visual.py"]
    files += [HERE.parent / path for path in ("pg_image_library/sequence.py", "pg_image_library/workflow.py",
              "pg_resnet_research/sequence.py", "pg_unified/features.py", "pg_unified/sources.py",
              "pg_unified/ranking.py", "pg_context_learning/queueing.py", "pg_context_learning/study.py",
              "pg_extended_research/common.py")]
    return dict(python=platform.python_version(), torch=str(torch.__version__), numpy=np.__version__,
                code={str(p.relative_to(ROOT)): sha(p) for p in files})


def location(root, scope):
    check_mount(root)
    base = root / "post-submission"
    if scope not in {"pilot", "core", "extended"} or not base.is_dir() or base.is_relative_to(ROOT) or base.resolve() != base:
        raise ValueError("Choose a private research root with an existing post-submission directory")
    output = base / f"p140-p147-{scope}"
    if output.is_symlink() or (output / "fits").is_symlink():
        raise ValueError("Cannot use a linked study directory")
    return output


def records(root, scope, fetch=False):
    if scope == "pilot":
        rows, source = panels.pilot(root / "post-submission/discovery-cache-v1", offline=not fetch)
    else:
        rows, source = sources.from_cache(root, extended=scope == "extended")
    if source["reserved_test_evaluated"] is not False or panels.fingerprint(rows) != source["rows_sha256"]:
        raise ValueError("Unverified development input")
    return rows, source


def load(output, expected=None):
    for path in ("plan.json", "plan.sha256"):
        if not (output / path).is_file() or (output / path).is_symlink():
            raise ValueError(f"Missing plan in {output}. Launch the study first.")
    plan = read_plan(output, expected)
    if (plan["study"] != STUDY or plan["jobs"] != JOBS or plan["epochs"] != 8
            or location(Path(plan["root"]), plan["scope"]) != output):
        raise ValueError("Expected the original P140–147 plan")
    return plan


def prepare(root, scope, queue_home, fetch=False):
    output = location(root, scope)
    with lock(output.parent / f".{output.name}.lock"):
        rows, source = records(root, scope, fetch)
        for arm in ("selected", "full"):
            for part in panels.split(rows, arm):
                panels.prepare(part)
        plan = dict(study=STUDY, root=str(root), output=str(output), queue=str(queue_home), scope=scope,
                    environment=environment(), jobs=JOBS, epochs=8, models=training.matrix(),
                    source=source, reserved_test_evaluated=False)
        plan = json.loads(json.dumps(plan))
        if output.exists():
            if load(output) != plan:
                raise ValueError("Data, environment, queue or plan changed. Preserve the earlier run.")
        else:
            with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
                stage = Path(tmp)
                json_write(stage / "plan.json", plan)
                (stage / "plan.sha256").write_text(sha(stage / "plan.json") + "\n")
                (stage / "fits").mkdir(mode=0o700)
                stage.rename(output)
        print(f'{len(rows):,} parent records · {len(source["corpora"])} streams · {output}', flush=True)
        return output, plan, rows


def result(output, job, deep=False):
    folder = output / job
    digest = panels.fingerprint([sha(output / "plan.json"), job])
    if not workflow._verified(folder, REQUIRED, digest):
        return None
    metrics = json.loads((folder / "metrics.json").read_bytes())
    if [metrics["arm"], metrics["seed"]] != JOBS[job] or metrics["reserved_test_evaluated"] is not False:
        raise ValueError("Incorrect study result")
    if deep:
        cache = output / "fits"
        for phase in ("calibration", "final"):
            for info in metrics[phase].values():
                path = cache / info["path"]
                if path.parent != cache or training.check(path, info["recipe"]) != {k: v for k, v in info.items() if k != "path"}:
                    raise ValueError("Unexpected training receipt")
    return metrics


def refresh(output, deep=False):
    with lock(output / ".report.lock"):
        plan = load(output)
        done = {job: metrics for job in JOBS if (metrics := result(output, job, deep)) is not None}
        report.render(output, plan, done)
        print(f"{len(done)}/{len(JOBS)} runs verified · {output / 'index.html'}", flush=True)
        return done


def execute(output, job, expected, local=None):
    plan = load(output, expected)
    if job not in JOBS or environment() != plan["environment"]:
        raise ValueError("Wrong job or code. Use the original checkout and environment.")
    if plan["scope"] == "pilot":
        worker = dict(device="cpu", torch=str(torch.__version__))
    else:
        worker = gpuq.cuda_worker()
        if local is not None:
            raise ValueError("The GPU worker must verify the original inputs")
    torch.set_num_threads(1)
    with lock(output / f".{job}.lock"):
        if result(output, job, deep=True) is None:
            rows, source = records(Path(plan["root"]), plan["scope"]) if local is None else local
            if source != plan["source"] or panels.fingerprint(rows) != source["rows_sha256"]:
                raise ValueError("Input records changed")
            arm, seed = JOBS[job]
            with tempfile.TemporaryDirectory(dir=output) as tmp:
                stage = Path(tmp)
                metrics = experiment.run(rows, arm, seed, plan["epochs"], worker["device"], output / "fits", stage)
                json_write(stage / "metrics.json", metrics)
                if load(output, expected) != plan or plan["environment"] != environment():
                    raise ValueError("Experiment version changed during fitting")
                workflow._publish(stage, output / job, REQUIRED, panels.fingerprint([expected, job]), worker)
    refresh(output)


def enqueue(queue, output):
    with lock(output / ".submit.lock"):
        plan = load(output)
        if plan["scope"] == "pilot" or str(queue.home) != plan["queue"] or plan["environment"] != environment():
            raise ValueError("Use the original queue and code for this study")
        gpuq.check_lock(queue, Path(plan["root"]))
        expected = sha(output / "plan.json")
        done = refresh(output, deep=True)
        path = output / "jobs.json"
        tickets = json.loads(path.read_bytes()) if path.exists() else {}
        for name in JOBS:
            if name in done:
                continue
            prior = tickets.get(name)
            if prior:
                state = gpuq._state(queue, prior)
                if state in {"QUEUED", "RUNNING"}:
                    continue
                if state not in gpuq.FAILED:
                    if result(output, name, deep=True) is not None:
                        continue
                    raise ValueError(f"Check {name} queue state {state} and missing results")
            attempt = prior["attempt"] + 1 if prior else 1
            key = f"pg147-{expected[:32]}-{name}-{attempt}"
            command = [sys.executable, "-B", "-u", "-m", __package__, "worker", "--output", str(output),
                       "--job", name, "--digest", expected]
            job = queue.submit("pictoglyph", command, cwd=ROOT, key=key, name=f"P140–147 experts {name}",
                               target="0", priority=50, min_free_mib=3072)
            tickets[name] = dict(id=job, key=key, log=str(queue.logs / f"{job}.log"), attempt=attempt,
                                 earlier=prior["earlier"] + [prior["id"]] if prior else [])
            json_write(path, tickets)
        gpuq.status(queue, output)
        if queue.settings()["paused"]:
            print("Queue paused. The new jobs will wait.")
