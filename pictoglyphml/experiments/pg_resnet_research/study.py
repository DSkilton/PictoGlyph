"""One immutable plan per parent batch and review scope. Each GPU ticket is independent."""
from pathlib import Path
import sys
import tempfile

from tools import image_worker
from ..pg_context_learning import queueing as gpuq
from ..pg_context_learning.study import ROOT, check_mount, lock, read_plan
from ..pg_extended_research.common import json_write, sha, verify
from ..pg_full_library import workflow as library
from ..pg_image_library import workflow as original
from . import fit, intake, panels, report, sequence

STUDY = "resnet-context-p132-p139-v1"
VISION = {"metrics.json", "vision.pt", "decisions.csv", "alphabets.csv"}
GAPS = {"metrics.json", "sequence.pt", "scores.csv"}


def environment():
    env = library.environment()
    env["tools"] = image_worker.implementation()
    env["code"].update({str(p.relative_to(ROOT)): sha(p) for p in Path(__file__).resolve().parent.glob("*.py")})
    return env


def locations(root, scope=None):
    check_mount(root)
    base = root / "post-submission"
    saved = panels.read(base / "image-queue-p116-p131/batch.json")
    if saved["root"] != str(root) or saved["study"] != "image-batch-v1":
        raise ValueError("Expected the original P116–P131 batch")
    previous, source = Path(saved["out123"]), Path(saved["out131"])
    original._check_paths(root, source, previous)
    suffix = source.name.removeprefix("p124-p131-")
    if scope:
        if scope.resolve() != scope or scope.is_relative_to(ROOT) or scope.suffix != ".csv":
            raise ValueError("Select a separate private review CSV outside the checkout")
        suffix += "-" + sha(original._file(scope))[:16]
    output = base / ("p132-p139-" + suffix)
    original._check_paths(root, output, source)
    if previous == output:
        raise ValueError("Choose distinct input and output locations")
    return output, previous, source, saved["queue"]


def load(output, expected=None):
    original._file(output / "plan.json")
    original._file(output / "plan.sha256")
    plan = read_plan(output, expected)
    root = Path(plan["root"])
    original._check_paths(root, output, Path(plan["source"]))
    if plan.get("study") != STUDY or plan["jobs"] != fit.matrix(plan["original_passes"]):
        raise ValueError("Wrong study or changed experiment list")
    return plan


def _intake(output, plan, expected):
    if original._verified(output / "pool", intake.REQUIRED, expected):
        return
    temp = output / ".intake"
    if temp.is_symlink():
        raise ValueError("Invalid P132 stage")
    temp.mkdir(mode=0o700, exist_ok=True)
    if not (temp / "plan.json").exists():
        json_write(temp / "plan.json", plan)
    verify(original._file(temp / "plan.json"), expected)
    stage = temp / "pool"
    if stage.exists() or stage.is_symlink():
        raise ValueError("Unpublished P132 stage. Keep it for inspection and move .intake aside before retrying")
    intake.build(Path(plan["source"]), temp, plan)
    original._publish(stage, output / "pool", intake.REQUIRED, expected, dict(device="cpu"))


def prepare(root, output, previous, source, scope):
    inputs = panels.verify_inputs(previous, source, root)
    plan = dict(study=STUDY, root=str(root), output=str(output), previous=str(previous), source=str(source),
                scope=str(scope) if scope else None, scope_sha256=sha(scope) if scope else None,
                jobs=fit.matrix(inputs["original_passes"]), environment=environment(),
                reserved_test_evaluated=False, **inputs)
    if output.exists():
        if load(output) != plan:
            raise ValueError("Prior inputs, code, scope or schedule changed. Keep this plan intact")
    else:
        with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
            stage = Path(tmp)
            json_write(stage / "plan.json", plan)
            (stage / "plan.sha256").write_text(sha(stage / "plan.json") + "\n")
            stage.rename(output)
    expected = sha(output / "plan.json")
    if not original._verified(output / "panels", panels.FILES, expected):
        with tempfile.TemporaryDirectory(dir=output) as tmp:
            stage = Path(tmp)
            panels.prepare(stage, previous, source, root)
            original._publish(stage, output / "panels", panels.FILES, expected, dict(device="cpu"))
    _intake(output, plan, expected)
    return plan


def binding(output, *, deep=False):
    expected = sha(output / "plan.json")
    receipts = []
    for name, required in (("panels", panels.FILES), ("pool", intake.REQUIRED)):
        folder = output / name
        if deep:
            receipts.append(panels.check(folder, required, expected))
        else:
            receipt = original._file(folder / "receipt.json")
            verify(receipt, original._file(folder / "receipt.sha256").read_text().strip())
            if panels.read(receipt)["plan_sha256"] != expected:
                raise ValueError("P132 inputs belong to a different study")
            receipts.append(sha(receipt))
    return fit.key(expected, receipts)


def result(output, name, digest, *, deep):
    folder = output / name
    if folder.is_symlink():
        raise ValueError("Invalid result link")
    if not folder.exists():
        return None
    required = GAPS if name == "P138" else VISION
    expected = fit.key(digest, name)
    if deep:
        panels.check(folder, required, expected)
    receipt = original._file(folder / "receipt.json")
    verify(receipt, original._file(folder / "receipt.sha256").read_text().strip())
    record = panels.read(receipt)
    if record["plan_sha256"] != expected or not required <= record["files"].keys():
        raise ValueError(f"Invalid ticket receipt for {name}")
    verify(original._file(folder / "metrics.json"), record["files"]["metrics.json"])
    data = panels.read(folder / "metrics.json")
    if data["reserved_test_evaluated"] is not False or data["job"] != name:
        raise ValueError("Wrong development result")
    if deep and name != "P138":
        verify(original._file(Path(data["fit"]["path"]) / "model.pt"), data["fit"]["sha256"])
    return data


def refresh(output, plan, digest, *, deep=False):
    with lock(output / ".report.lock"):
        if binding(output) != digest:
            raise ValueError("P132 inputs changed")
        results = {}
        for name in plan["jobs"]:
            data = result(output, name, digest, deep=deep)
            if data is not None:
                results[name] = data
        audit = panels.read(output / "pool/audit.json")
        verify(output / "pool/audit.json", panels.read(output / "pool/receipt.json")["files"]["audit.json"])
        report.render(output, plan, results, audit)
        print(f"{len(results)}/{len(plan['jobs'])} results · {output / 'index.html'}", flush=True)
        return results


def enqueue(queue, output, plan):
    gpuq.check_lock(queue, Path(plan["root"]))
    with lock(output / ".submit.lock"):
        if load(output) != plan or environment() != plan["environment"]:
            raise ValueError("Reopen the planned research branch and environment")
        expected = sha(output / "plan.json")
        digest = binding(output, deep=True)
        done = refresh(output, plan, digest, deep=True)
        path = output / "jobs.json"
        records = panels.read(path) if path.exists() else {}
        for name in plan["jobs"]:
            if name in done:
                continue
            previous = records.get(name)
            attempt = 1
            if previous:
                state = gpuq._state(queue, previous)
                if state in {"QUEUED", "RUNNING"}:
                    continue
                if state not in gpuq.FAILED:
                    if result(output, name, digest, deep=True) is not None:
                        continue
                    raise ValueError(f"Check {name} job state {state} and existing results")
                attempt = previous["attempt"] + 1
            key = f"pg139-{digest[:32]}-{name}-{attempt}"
            command = [sys.executable, "-B", "-u", "-m", __package__, "worker", "--output", str(output),
                       "--job", name, "--plan-sha256", expected, "--binding", digest]
            title = "P138 ten-stream gap comparison" if name == "P138" else f"P133–139 ResNet18 {name}"
            job = queue.submit("pictoglyph", command, cwd=ROOT, key=key, name=title, priority=50,
                               min_free_mib=3072 if name == "P138" else 6144, target="0")
            records[name] = dict(id=job, attempt=attempt, key=key, log=str(queue.logs / f"{job}.log"),
                                 earlier=previous["earlier"] + [previous["id"]] if previous else [])
            json_write(path, records)
            print(f"{name} · job {job} · {records[name]['log']}", flush=True)
        if queue.settings()["paused"]:
            print("Your queue is paused. These jobs will wait until it resumes.")
        return records


def run(root, queue_path, scope=None):
    output, previous, source, home = locations(root, scope)
    print(f"Study directory {output}", flush=True)
    queue = gpuq.connect(queue_path)
    if str(queue.home) != home:
        raise ValueError("Use the same GPUQ_HOME as the original batch")
    with lock(output.parent / f".{output.name}.lock"):
        gpuq.online(queue, queue_path, root)
        plan = prepare(root, output, previous, source, scope)
        enqueue(queue, output, plan)
        gpuq.status(queue, output)


def execute(output, name, expected, digest):
    import torch
    plan = load(output, expected)
    if name not in plan["jobs"] or plan["environment"] != environment():
        raise ValueError("Wrong job, code or environment")
    worker = gpuq.cuda_worker()
    torch.set_num_threads(1)
    with lock(output / f".{name}.lock"):
        if binding(output, deep=True) != digest:
            raise ValueError("P132 inputs differ from queue ticket")
        if result(output, name, digest, deep=True) is None:
            with tempfile.TemporaryDirectory(dir=output) as tmp:
                stage = Path(tmp)
                if name == "P138":
                    previous = Path(plan["previous"])
                    panels.pinned(previous / "sequence", plan["receipts"]["sequence"], "model.pt", "summary.json")
                    data = sequence.run(Path(plan["root"]), previous, stage, "cuda")
                    required, filename = GAPS, "sequence.pt"
                else:
                    audit = panels.read(output / "pool/audit.json")
                    data = fit.evaluate(output, plan, plan["jobs"][name], audit, stage, worker, "cuda")
                    required, filename = VISION, "vision.pt"
                if load(output, expected) != plan or binding(output) != digest or environment() != plan["environment"]:
                    raise ValueError("Worker inputs changed")
                worker["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
                json_write(stage / "metrics.json", dict(data, job=name, reader_sha256=sha(stage / filename), worker=worker))
                original._publish(stage, output / name, required, fit.key(digest, name), worker)
    refresh(output, plan, digest)
