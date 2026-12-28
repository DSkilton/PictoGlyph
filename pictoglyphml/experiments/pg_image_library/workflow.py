"""A single queue ticket for two paired visual fits, with independently verifiable results."""
from importlib.metadata import version, PackageNotFoundError
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
import urllib.request
from zipfile import BadZipFile

from ..pg_context_learning import queueing as gpuq
from ..pg_context_learning.study import ROOT, check_mount, lock, read_plan
from ..pg_extended_research.common import json_write, sha, verify
from ..pg_unified import handwriting
from ..pg_unified.workflow import _file, _check_paths
from . import cohort, context

HERE = Path(__file__).resolve().parent
STUDY = "image-library-p116-p123-v1"
ARMS = ("selected", "full")
REQUIRED = {"model.pt", "model.json", "metrics.json", "gallery.npy", "gallery_labels.npy", "gallery.jsonl", "residual.pt", "residual.json",
            "graph.json", "examples.json", "context.json", "decisions.csv", "samples.json", "sources.json"}
REPORT = {"index.html", "summary.csv", "alphabets.csv", "summary.json"}
SEQUENCE = {"model.pt", "summary.json", "summary.csv"}
AUDIT = {"inventory.csv", "eligibility.csv", "recovery.csv", "intake.json", "vector-audit.json"}


def environment():
    files = list(HERE.glob("*")) + [Path(handwriting.__file__), Path(gpuq.__file__), HERE.parent / "pg_context_learning/study.py",
                                    HERE.parent / "pg_extended_research/common.py", HERE.parent / "pg_unified/workflow.py",
                                    HERE.parent / "pg_contextual_research/hiragana.py", HERE.parents[1] / "datasets/leakage_audit.py"]
    for lab in ("pg_unified", "pg_discovery_research", "pg_cumulative", "pg_rosetta_research", "pg_contextual_research"):
        files.extend((HERE.parent / lab).glob("*.py"))
    code = {str(p.relative_to(ROOT)): sha(p) for p in files if p.suffix in (".py", ".js", ".html", ".css")}
    packages = {k: version(k) for k in ("torch", "Pillow", "numpy")}
    try:
        packages["PyYAML"] = version("PyYAML")
    except PackageNotFoundError:
        packages["PyYAML"] = None
    return dict(python=platform.python_version(), code=code, packages=packages)


def background(path, offline):
    if not offline and not path.exists() and not path.is_symlink():
        print("Fetching Omniglot background archive · 9 MiB", flush=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as d:
            tmp = Path(d) / "download"
            with urllib.request.urlopen(handwriting.URL, timeout=90) as r:
                tmp.write_bytes(r.read(handwriting.SIZE + 1))
            cohort.verify_background(tmp)
            os.link(tmp, path)
    return cohort.verify_background(path)


def _library(root, path):
    if path is None:
        return None
    if path.parent != root / "post-submission" or path.resolve() != path or path.is_symlink():
        raise ValueError("Expected the original local library directory")
    target = Path(json.loads(_file(path / "configuration.json").read_bytes())["data_root"])
    if not target.is_absolute() or not target.is_dir():
        raise ValueError("Check data_root in the library configuration")
    return target


def sources(root, archive, library, graph, requested, offline=True):
    from . import additional
    data_root = _library(root, library)
    pins = {"omniglot": background(archive, offline)}
    if graph:
        if graph.parent != root / "post-submission":
            raise ValueError("Expected the P99 folder under post-submission")
        context.links(graph, [])
        pins["registry"] = sha(graph / "registry.sqlite3")
    if library:
        pins["configuration"] = sha(library / "configuration.json")
    auto = requested == ["auto"]
    selected, skipped = [], {}
    for name in (list(additional.KEY) if auto else requested):
        if name not in additional.KEY or name in selected:
            raise ValueError("Choose distinct sources or use auto alone")
        try:
            if name == "litterarum" and not data_root:
                raise ValueError("Supply --library to locate the Latin archives")
            pins.update(additional.preflight(root, data_root, [name]))
            selected.append(name)
        except (OSError, ValueError, KeyError, ImportError, BadZipFile) as exc:
            if not auto:
                raise
            skipped[name] = str(exc)
            print(f"Unavailable · {name} · {exc}", flush=True)
    return dict(selected=selected, skipped=skipped, pins=pins)


def load_plan(output, expected=None):
    check_mount(output)
    _file(output / "plan.json")
    _file(output / "plan.sha256")
    plan = read_plan(output, expected)
    if plan.get("study") != STUDY or plan.get("device") not in ("cpu", "cuda"):
        raise ValueError("Expected a P116–P123 plan")
    _check_paths(Path(plan["root"]), output, None)
    if plan["device"] == "cpu" and (plan["sources"]["selected"] or plan["library"]):
        raise ValueError("The public CPU check only accepts Omniglot")
    return plan


def _files(folder, required):
    files = {p.name: sha(_file(p)) for p in folder.iterdir() if p.name not in {"receipt.json", "receipt.sha256"}}
    if not required <= files.keys() or any(not (folder / p).stat().st_size for p in required):
        raise ValueError("Incomplete model, audit or report")
    return files


def _publish(stage, folder, required, digest, worker):
    json_write(stage / "receipt.json", dict(worker=worker, plan_sha256=digest, files=_files(stage, required)))
    (stage / "receipt.sha256").write_text(sha(stage / "receipt.json") + "\n")
    if folder.exists() or folder.is_symlink():
        raise ValueError("Output exists")
    stage.rename(folder)


def _verified(folder, required, digest):
    if folder.is_symlink():
        raise ValueError("Linked result folder")
    if not folder.exists():
        return False
    receipt = _file(folder / "receipt.json")
    verify(receipt, _file(folder / "receipt.sha256").read_text().strip())
    data = json.loads(receipt.read_bytes())
    if data["plan_sha256"] != digest or data["files"] != _files(folder, required):
        raise ValueError(f"Plan or files changed in {folder.name}")
    return True


def requirements(plan):
    return REQUIRED | ({"resnet18.pt", "resnet18.json"} if plan["resnet18"] else set())


def completed(output):
    digest = sha(output / "plan.json")
    plan = load_plan(output)
    arms = [_verified(output / a, requirements(plan), digest) for a in ARMS]
    if plan["sequence"]:
        arms.append(_verified(output / "sequence", SEQUENCE, digest))
    report = _verified(output / "result", REPORT, digest)
    if report and not all(arms):
        raise ValueError("Model missing from completed run")
    return report


def audit(root, output, library, recover):
    from . import intake
    _check_paths(root, output, None)
    if not library or output.exists():
        raise ValueError("Choose a fresh output and supply --library")
    _library(root, library)
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        stage = Path(directory)
        counts = intake.audit(library, stage, recover=recover)
        intake.inspect_vectors(library, stage)
        _publish(stage, output, AUDIT, counts["configuration_sha256"], dict(device="cpu", library=str(library)))
    print(f"{counts['qa_pass']:,} passed QA · {output / 'inventory.csv'}")


def prepare(root, output, *, archive=None, library=None, graph=None, requested=None, panel=None, epochs=None,
            resume=False, offline=False, device="cuda", sequences=None, resnet18=None):
    _check_paths(root, output, None)
    if output.exists() != resume:
        raise ValueError("Choose a fresh output, or pass --resume for the existing study")
    old = load_plan(output) if resume else {}
    def path(value, key):
        return value or (Path(old[key]) if old.get(key) else None)
    library, graph = path(library, "library"), path(graph, "graph")
    archive = path(archive, "archive") or output.parent / "images_background.zip"
    requested = old.get("requested", [] if device == "cpu" else ["auto"]) if requested is None else requested
    panel = panel or old.get("panel", "all")
    epochs = old.get("epochs", 24) if epochs is None else epochs
    if device == "cpu" and (requested or library) or device not in ("cpu", "cuda"):
        raise ValueError("Use the GPU queue for local datasets")
    if panel not in {"all", "four"} or not 1 <= epochs <= 200:
        raise ValueError("Check panel and epochs")
    if not archive.is_absolute() or archive == output or archive.resolve() != archive or archive.is_relative_to(ROOT):
        raise ValueError("Choose an absolute archive path outside the repository")
    manifest = sources(root, archive, library, graph, requested, offline or resume)
    if sequences is None:
        sequences = bool(old.get("sequence"))
    sequence_digest = None
    if sequences:
        from . import sequence
        print("Verifying the ten ordered streams for GRU and BiGRU", flush=True)
        sequence_digest = sequence.identity(root)
    plan = dict(study=STUDY, sequence=sequence_digest, resnet18=old.get("resnet18", False) if resnet18 is None else resnet18, device=device, root=str(root), output=str(output), archive=str(archive), requested=requested,
                library=str(library) if library else None, graph=str(graph) if graph else None, sources=manifest,
                panel=panel, epochs=epochs, environment=environment(), reserved_test_evaluated=False)
    print("Study inputs · " + " · ".join(["Omniglot " + panel, *manifest["selected"]]), flush=True)
    if resume:
        if plan != old:
            raise ValueError("Sources, environment or options changed. Use a fresh study")
        completed(output)
    else:
        with tempfile.TemporaryDirectory(dir=output.parent) as directory:
            stage = Path(directory)
            json_write(stage / "plan.json", plan)
            (stage / "plan.sha256").write_text(sha(stage / "plan.json") + "\n")
            stage.rename(output)
    return plan


def execute(output, expected, device):
    import torch
    from . import model, report, residual
    plan = load_plan(output, expected)
    if device != plan["device"] or environment() != plan["environment"]:
        raise ValueError("Wrong device or changed code or environment")
    worker = gpuq.cuda_worker() if device == "cuda" else dict(device="cpu")
    torch.set_num_threads(1 if device == "cuda" else min(3, os.cpu_count() or 1))
    root = Path(plan["root"])
    library = Path(plan["library"]) if plan["library"] else None
    graph = Path(plan["graph"]) if plan["graph"] else None
    archive = Path(plan["archive"])
    def verify_inputs():
        if sources(root, archive, library, graph, plan["requested"]) != plan["sources"]:
            raise ValueError("Source identity changed since preflight")
        if plan != load_plan(output, expected) or environment() != plan["environment"]:
            raise ValueError("Plan or environment changed")
    with lock(output / ".fit.lock"):
        if not completed(output):
            verify_inputs()
            data = cohort.load(root, _library(root, library), plan["sources"]["selected"], archive, plan["panel"])
            for arm in ARMS:
                if _verified(output / arm, requirements(plan), expected):
                    continue
                with tempfile.TemporaryDirectory(dir=output) as directory:
                    stage = Path(directory)
                    splits, info = cohort.subset(*data, arm)
                    print(f"{arm} · {sum(info['counts']['train'].values()):,} training images", flush=True)
                    if device == "cuda":
                        torch.cuda.reset_peak_memory_stats()
                    metrics = model.fit(splits, info, device, stage, epochs=plan["epochs"])
                    residual.fit(splits, info, device, stage, epochs=plan["epochs"])
                    if plan["resnet18"]:
                        residual.fit(splits, info, device, stage, epochs=plan["epochs"], resnet18=True)
                    context.run(splits, info, stage, metrics, device, graph)
                    report.provenance(splits, info, stage)
                    if device == "cuda":
                        worker["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
                    verify_inputs()
                    del splits, info, metrics
                    _publish(stage, output / arm, requirements(plan), expected, worker)
            del data
            if plan["sequence"] and not _verified(output / "sequence", SEQUENCE, expected):
                from . import sequence
                with tempfile.TemporaryDirectory(dir=output) as directory:
                    stage = Path(directory)
                    if device == "cuda":
                        torch.cuda.reset_peak_memory_stats()
                    sequence.run(root, stage, device, expected=plan["sequence"])
                    if device == "cuda":
                        worker["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
                    verify_inputs()
                    _publish(stage, output / "sequence", SEQUENCE, expected, worker)
            with tempfile.TemporaryDirectory(dir=output) as directory:
                stage = Path(directory)
                report.build(output, stage, plan)
                verify_inputs()
                _publish(stage, output / "result", REPORT, expected, worker)
    status(output)


def status(output, queue=None):
    if queue:
        gpuq.status(queue, output)
    if completed(output):
        print(f"P116–P123 · both model fits verified · {output / 'result/index.html'}")
        print(f"Reusable weights · {output / 'full/model.pt'}")
    else:
        ready = [a for a in ARMS if (output / a).exists()]
        print(f"{len(ready)}/2 fits verified · awaiting final report")


def enqueue(queue, output, plan, resume):
    gpuq.check_lock(queue, Path(plan["root"]))
    path = output / "jobs.json"
    with lock(output / ".submit.lock"):
        if plan != load_plan(output) or plan["device"] != "cuda":
            raise ValueError("Expected the pinned CUDA plan")
        if completed(output):
            return status(output, queue)
        digest = sha(output / "plan.json")
        previous = json.loads(_file(path).read_bytes())["P123"] if path.exists() else None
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
        key = f"p123-{digest[:32]}-{attempt}"
        command = [sys.executable, "-B", "-u", "-m", __package__, "worker", "--output", str(output), "--plan-sha256", digest]
        job = queue.submit("pictoglyph", command, cwd=ROOT, key=key, name="P123 Image Lab selected and full",
                           priority=50, min_free_mib=6144, target="0")
        record = dict(id=job, key=key, attempt=attempt, log=str(queue.logs / f"{job}.log"),
                      earlier=previous["earlier"] + [previous["id"]] if previous else [])
        json_write(path, {"P123": record})
        status(output, queue)
        if queue.settings()["paused"]:
            print("The GPU queue is paused.")
