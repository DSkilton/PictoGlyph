"""Stage the library on CPU, use a single shared queue and publish each completed comparison."""
from hashlib import sha256
from importlib.metadata import version, PackageNotFoundError
import json
from pathlib import Path
import sys
import tempfile

from ..pg_context_learning import queueing as gpuq
from ..pg_context_learning.study import ROOT, check_mount, lock, read_plan
from ..pg_extended_research.common import json_write, sha, verify
from ..pg_image_library import workflow as base
from . import pool, scope, transfer, scores

STUDY = "full-library-p124-p131-v1"
JOBS = dict(zip(transfer.ARCHES, ("P126", "P127", "P128", "P129", "P130"), strict=True))
MODEL = {"model.pt", "metrics.json"}


def environment():
    env = base.environment()
    here = Path(__file__).resolve().parent
    deps = [*here.glob("*.py"), here / "parquet.sha256", here.parent / "pg_spatial_research/library.py",
            here.parents[1] / "embeddings/validation.py", here.parents[1] / "configuration/ingestion.py"]
    env["code"].update({str(p.relative_to(ROOT)): sha(p) for p in deps})
    try:
        env["packages"]["pyarrow"] = version("pyarrow")
    except PackageNotFoundError:
        env["packages"]["pyarrow"] = None
    return env


def load(output, expected=None):
    check_mount(output)
    for name in ("plan.json", "plan.sha256"):
        base._file(output / name)
    plan = read_plan(output, expected)
    if plan.get("study") != STUDY or plan.get("device") not in {"cpu", "cuda"}:
        raise ValueError("Expected a full-library study")
    base._check_paths(Path(plan["root"]), output, None)
    if plan["device"] == "cpu" and (plan["sources"]["selected"] or plan["library"]):
        raise ValueError("The CPU check is limited to public Omniglot")
    if plan["device"] == "cuda" and (not plan["library"] or not plan["local_academic"] or plan["panel"] != "all"):
        raise ValueError("Missing local study scope or library")
    return plan


def prepare(root, output, *, library=None, archive=None, decisions=None, epochs=None, passes=None,
            resume=False, offline=False, device="cuda", local_academic=False):
    base._check_paths(root, output, None)
    if output.exists() != resume:
        raise ValueError("Use a fresh output or --resume the original directory")
    old = load(output) if resume else {}
    if old and old["device"] != device:
        raise ValueError("Wrong run type")
    def option(value, key):
        return value.absolute() if value else (Path(old[key]) if old.get(key) else None)
    library, decisions = option(library, "library"), option(decisions, "decisions")
    archive = option(archive, "archive") or output.parent / "images_background.zip"
    if archive.resolve() != archive or archive == output or archive.is_relative_to(ROOT):
        raise ValueError("Choose a private Omniglot archive outside the repository")
    epochs = old.get("epochs", 24 if device == "cuda" else 1) if epochs is None else epochs
    passes = old.get("passes", 1) if passes is None else passes
    if not 1 <= epochs <= 200 or not 1 <= passes <= 50:
        raise ValueError("Use 1–200 supervised epochs and 1–50 pretraining passes")
    local_academic = local_academic or old.get("local_academic", False)
    if device == "cuda" and (not library or not local_academic):
        raise ValueError("Supply --library and --local-academic only for authorised private research")
    if device == "cpu" and (library or decisions or local_academic):
        raise ValueError("Use the GPU queue for local data")
    if decisions and (decisions.is_relative_to(ROOT) or decisions.resolve() != decisions):
        raise ValueError("Keep your local scope outside the repository")
    panel = "all" if device == "cuda" else "four"
    manifest = base.sources(root, archive, library, None, ["auto"] if library else [], offline or resume)
    print(f"Labelled sources · Omniglot {panel} · {', '.join(manifest['selected'])}", flush=True)
    extras = dict(index={}, parquet={"issues": [], "rows": 0}, scope={}, bullinger={})
    gate = None
    if library:
        from . import bullinger, parquet
        print("P124 · checking the historical index, local scope and additional sources", flush=True)
        extras["scope"] = scope.review(library, decisions)
        gate = bullinger.prepare(library)
        extras["bullinger"] = gate.summary
        extras["index"] = pool.summarise(library)
        extras["parquet"] = parquet.preflight(base._library(root, library), research_root=root)
        print(f"{extras['index']['candidates']:,} indexed candidates · {extras['parquet']['rows']:,} extra rows to check", flush=True)
        for name, reason in scope.Gate(extras["scope"], gate).skip.items():
            print(f"{reason} · {name}", flush=True)
        print(f"Bullinger split check · {gate.summary['status']} · Parquet issues · {len(extras['parquet']['issues'])}", flush=True)
    plan = dict(study=STUDY, root=str(root), output=str(output), device=device, panel=panel, epochs=epochs, passes=passes, seed=119,
                archive=str(archive), library=str(library) if library else None, decisions=str(decisions) if decisions else None,
                sources=manifest, environment=environment(), local_academic=local_academic, reserved_test_evaluated=False, **extras)
    plan = json.loads(json.dumps(plan, default=str))
    if resume:
        if plan != old:
            raise ValueError("Plan, scope, sources or code changed. Use a fresh output")
    else:
        with tempfile.TemporaryDirectory(dir=output.parent) as directory:
            stage = Path(directory)
            json_write(stage / "plan.json", plan)
            (stage / "plan.sha256").write_text(sha(stage / "plan.json") + "\n")
            stage.rename(output)
    with lock(output / ".build.lock"):
        print("P125 · building or verifying the image pool", flush=True)
        pool.build(output, plan, gate)
    counts = json.loads((output / "pool/counts.json").read_bytes())
    print(f"{counts['total']:,} tiles per pass · {counts['kept']} · {output / 'pool/coverage.csv'}", flush=True)
    return plan


def binding(output):
    receipt = base._file(output / "pool/receipt.json")
    verify(receipt, base._file(output / "pool/receipt.sha256").read_text().strip())
    record = json.loads(receipt.read_bytes())
    plan_sha = sha(output / "plan.json")
    if record["plan_sha256"] != plan_sha:
        raise ValueError("Pool belongs to a different run")
    for name in ("counts.json", "coverage.csv"):
        verify(base._file(output / "pool" / name), record["files"][name])
    return sha256((plan_sha + sha(receipt)).encode()).hexdigest()


def names(arch):
    return [arch] if arch == "cnn" else [arch, arch + "-control"]


def requirements(key):
    return MODEL | ({"gallery.npy", "gallery_labels.npy"} if key == "cnn" else set())


def finished(output, arch, digest):
    for key in names(arch):
        model = output / key
        if not base._verified(model, requirements(key), digest):
            return False
        bound = sha256((digest + sha(model / "receipt.json")).encode()).hexdigest()
        if not base._verified(output / (key + "-scores"), scores.REQUIRED, bound):
            return False
    return True


def refresh(output, plan, queue=None):
    from . import report
    if queue:
        gpuq.status(queue, output)
    if not (output / "pool").exists():
        print("P125 · preparing the image pool. Check the intake log for counts")
        return []
    with lock(output / ".report.lock"):
        digest = binding(output)
        ready = [arch for arch in JOBS if finished(output, arch, digest)]
        report.refresh(output, plan, ready)
        print(f"{len(ready)}/5 comparisons verified · {output / 'index.html'}", flush=True)
        return ready


def execute(output, arch, expected, digest, device="cuda"):
    import torch
    plan = load(output, expected)
    if device != plan["device"] or arch not in JOBS or environment() != plan["environment"]:
        raise ValueError("Code, environment, device or model differs from the saved plan")
    worker = gpuq.cuda_worker() if device == "cuda" else dict(device="cpu")
    torch.set_num_threads(1 if device == "cuda" else 2)
    with lock(output / f".{arch}.lock"):
        folder = output / "pool"
        if binding(output) != digest or not base._verified(folder, pool.REQUIRED, expected):
            raise ValueError("Unverified image pool")
        images = pool.mmap(folder)
        splits, info = pool.load_labels(folder)
        for key in names(arch):
            model = output / key
            passes = plan["passes"] if arch == key else 0
            if not base._verified(model, requirements(key), digest):
                if device == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                print(f"{JOBS[arch]} · {key} · {len(images):,} images · {passes} denoising passes", flush=True)
                with tempfile.TemporaryDirectory(dir=output) as directory:
                    stage = Path(directory)
                    result = transfer.run(arch, images, splits, info, stage, device, passes=passes,
                                          epochs=plan["epochs"], seed=plan["seed"], resume_dir=output / f".resume-{digest}-{key}")
                    if (result["exposures"] != len(images)*passes or result["n_train"] != sum(info["counts"]["train"].values())
                            or result["n"] != sum(info["counts"]["validation"].values()) or result["reserved_test_evaluated"]):
                        raise ValueError("Incomplete or mismatched training or evaluation counts")
                    if device == "cuda":
                        worker["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
                    if load(output, expected) != plan or environment() != plan["environment"] or binding(output) != digest:
                        raise ValueError("Plan changed during training")
                    base._publish(stage, model, requirements(key), digest, worker)
            scores.save(output, model, images, device, digest, worker)
    if arch not in refresh(output, plan):
        raise ValueError("Missing comparison after fit")


def enqueue(queue, output, plan, resume):
    gpuq.check_lock(queue, Path(plan["root"]))
    with lock(output / ".submit.lock"):
        if plan != load(output) or plan["device"] != "cuda" or environment() != plan["environment"]:
            raise ValueError("Expected unchanged CUDA plan")
        expected = sha(output / "plan.json")
        digest = binding(output)
        path = output / "jobs.json"
        records = json.loads(base._file(path).read_bytes()) if path.exists() else {}
        ready = refresh(output, plan)
        for arch, phase in JOBS.items():
            if arch in ready:
                continue
            previous = records.get(phase)
            attempt = 1
            if previous:
                state = gpuq._state(queue, previous)
                if state in {"QUEUED", "RUNNING"}:
                    continue
                if not resume or state not in gpuq.FAILED:
                    raise ValueError(f"Check {phase} job state {state} and existing results")
                attempt = previous["attempt"] + 1
            key = f"{phase.lower()}-{digest[:32]}-{attempt}"
            command = [sys.executable, "-B", "-u", "-m", __package__, "worker", "--output", str(output),
                       "--arch", arch, "--plan-sha256", expected, "--binding", digest]
            job = queue.submit("pictoglyph", command, cwd=ROOT, key=key, name=f"{phase} {arch} all eligible images",
                               priority=50, min_free_mib=6144, target="0")
            records[phase] = dict(id=job, attempt=attempt, key=key, log=str(queue.logs / f"{job}.log"),
                                  earlier=previous["earlier"] + [previous["id"]] if previous else [])
            json_write(path, records)
        gpuq.status(queue, output)
        if queue.settings()["paused"]:
            print("The queue is paused. Your jobs will wait for you to resume it.")
