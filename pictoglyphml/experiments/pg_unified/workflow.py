"""Bind a single multilingual model to verified development data and one GPU queue job."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile

from ..pg_context_learning import queueing as gpuq
from ..pg_context_learning.study import ROOT, check_mount, lock, read_plan
from ..pg_extended_research.common import json_write, sha, verify
from ..pg_graph_research import study as graph

STUDY = "unified-p115-v1"
HERE = Path(__file__).resolve().parent
REQUIRED = {"model.pt", "summary.json", "summary.csv", "index.html", "explorer.html", "sources.json", "gates.json"}
PROTECTED = graph.previous.PROTECTED | {"catalogues-v1", "submission", "submission-merged"}


def environment():
    record = graph.environment()
    record["code"].update({str(p.relative_to(ROOT)): sha(p) for p in HERE.iterdir() if p.suffix in {".py", ".js", ".html"}})
    return record


def inputs(root, previous, extended):
    from . import sources

    if previous is None:
        return sources.from_cache(root)
    return sources.load(previous, extended=extended)


def _identity(rows, manifest):
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    if manifest.get("rows_sha256") != digest or manifest.get("reserved_test_evaluated") is not False:
        raise ValueError("Expected verified development records")
    return json.loads(json.dumps(manifest, allow_nan=False))


def _check_paths(root, output, previous):
    check_mount(root)
    base = root / "post-submission"
    if (not base.is_dir() or output.parent != base or output.name in PROTECTED or output.resolve() != output
            or output.is_symlink() or output.is_relative_to(ROOT)):
        raise ValueError("Choose a private run directory directly under post-submission")
    if previous is not None and (previous.parent != base or previous.resolve() != previous
                                 or previous.is_symlink() or previous == output):
        raise ValueError("Use the original P107–P114 directory under post-submission for --previous")


def _file(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or linked file {path}")
    return path


def load_plan(output, expected=None):
    check_mount(output)
    _file(output / "plan.json")
    _file(output / "plan.sha256")
    plan = read_plan(output, expected)
    if plan.get("study") != STUDY or plan.get("device") not in {"cpu", "cuda"}:
        raise ValueError("Expected a P115 development plan")
    previous = Path(plan["previous"]) if plan["previous"] else None
    _check_paths(Path(plan["root"]), output, previous)
    if (previous is None) != (plan["device"] == "cpu") or (plan["extended"] and not previous):
        raise ValueError("Invalid P115 data scope")
    return plan


def prepare(root, output, *, previous=None, extended=None, resume=False, device="cuda"):
    _check_paths(root, output, previous)
    if output.exists() != resume:
        if resume:
            raise ValueError("Restore the original output path before using --resume")
        raise ValueError("This run exists. Use status or --resume with the same output")
    prior = load_plan(output) if resume else None
    if prior:
        if previous is None and prior["previous"]:
            previous = Path(prior["previous"])
        if extended is None:
            extended = prior["extended"]
    if device == "cuda" and (previous is None or not previous.is_dir()):
        raise ValueError("Pass --previous with the original P107–P114 output")
    if device not in {"cpu", "cuda"} or device == "cpu" and (previous or extended):
        raise ValueError("Use submit for the previous run or private data")
    rows, manifest = inputs(root, previous, bool(extended))
    plan = dict(study=STUDY, root=str(root), output=str(output), previous=str(previous) if previous else None,
                extended=bool(extended), device=device, environment=environment(), sources=_identity(rows, manifest),
                reserved_test_evaluated=False, scope="local noncommercial development")
    if resume:
        if plan != prior:
            raise ValueError("Inputs, code, environment or scope changed. Use a fresh output")
        completed(output)
    else:
        with tempfile.TemporaryDirectory(dir=output.parent) as directory:
            stage = Path(directory)
            json_write(stage / "plan.json", plan)
            (stage / "plan.sha256").write_text(sha(stage / "plan.json") + "\n")
            stage.rename(output)
    return plan


def _checksums(folder):
    files = {p.name: sha(_file(p)) for p in folder.iterdir() if p.name not in {"receipt.json", "receipt.sha256"}}
    if not REQUIRED <= files.keys() or any(not (folder / name).stat().st_size for name in REQUIRED):
        raise ValueError("Incomplete P115 checkpoint or report")
    return files


def completed(output):
    folder = output / "result"
    if folder.is_symlink():
        raise ValueError("Linked result directory")
    if not folder.exists():
        return False
    path = _file(folder / "receipt.json")
    verify(path, _file(folder / "receipt.sha256").read_text().strip())
    receipt = json.loads(path.read_bytes())
    if receipt.get("plan_sha256") != sha(output / "plan.json") or receipt.get("files") != _checksums(folder):
        raise ValueError("Model, report or plan differs from the verified run")
    return True


def _fit(rows, manifest, device, stage):
    from .engine import run
    run(rows, manifest, device, stage)


def execute(output, expected, device):
    import torch

    plan = load_plan(output, expected)
    if plan["device"] != device or plan["environment"] != environment():
        raise ValueError("Wrong device or changed environment")
    worker = gpuq.cuda_worker() if device == "cuda" else dict(device="cpu")
    torch.set_num_threads(1)
    with lock(output / ".fit.lock"):
        if not completed(output):
            previous = Path(plan["previous"]) if plan["previous"] else None
            rows, manifest = inputs(Path(plan["root"]), previous, plan["extended"])
            if _identity(rows, manifest) != plan["sources"]:
                raise ValueError("Source records changed since preflight")
            with tempfile.TemporaryDirectory(dir=output) as directory:
                stage = Path(directory)
                if device == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                _fit(rows, manifest, device, stage)
                if device == "cuda":
                    worker["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
                if plan != load_plan(output, expected) or environment() != plan["environment"]:
                    raise ValueError("Plan or environment changed during fit")
                receipt = dict(worker=worker, plan_sha256=expected, files=_checksums(stage))
                json_write(stage / "receipt.json", receipt)
                (stage / "receipt.sha256").write_text(sha(stage / "receipt.json") + "\n")
                stage.rename(output / "result")
    status(output)


def status(output, queue=None):
    if queue is not None:
        gpuq.status(queue, output)
    if completed(output):
        print(f"P115 · verified · {output / 'result/model.pt'}")
        print(f"Try the model · {output / 'result/explorer.html'}")
        print(f"Report · {output / 'result/index.html'}")
    else:
        print("P115 · waiting for the completed checkpoint")


def enqueue(queue, output, plan, resume):
    gpuq.check_lock(queue, Path(plan["root"]))
    path = output / "jobs.json"
    with lock(output / ".submit.lock"):
        if plan != load_plan(output) or plan["device"] != "cuda":
            raise ValueError("Expected the pinned CUDA plan")
        if completed(output):
            return status(output, queue)
        digest = sha(output / "plan.json")
        previous = json.loads(_file(path).read_bytes())["P115"] if path.exists() else None
        attempt = 1
        if previous:
            state = gpuq._state(queue, previous)
            if state in {"QUEUED", "RUNNING"}:
                return status(output, queue)
            if state == "SUCCEEDED":
                if not completed(output):
                    raise ValueError("Queue reported success without a verified model")
                return status(output, queue)
            if state not in gpuq.FAILED or not resume:
                raise ValueError("Check the job before retrying with --resume")
            attempt = previous["attempt"] + 1
        key = f"p115-{digest[:32]}-{attempt}"
        command = [sys.executable, "-B", "-u", "-m", __package__, "worker", "--output", str(output), "--plan-sha256", digest]
        job = queue.submit("pictoglyph", command, cwd=ROOT, key=key, name="P115 Unified sign and word model",
                           priority=50, min_free_mib=4096, target="0")
        record = dict(id=job, key=key, attempt=attempt, log=str(queue.logs / f"{job}.log"),
                      earlier=previous["earlier"] + [previous["id"]] if previous else [])
        json_write(path, {"P115": record})
        status(output, queue)
        if queue.settings()["paused"]:
            print("The GPU queue is paused.")
