"""Pin approved inputs and compare nested training arms on fixed development cohorts."""
from __future__ import annotations

import fcntl
import json
import platform
import tempfile
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

from ..pg_canopus_transfer import sources
from ..pg_contextual_research import isicily
from ..pg_contextual_research.__main__ import _source
from ..pg_extended_research.common import json_write, sha, verify
from ..pg_integrated_research import design, visual
from ..pg_rosetta_research.align import ARMS

PHASES = {"P31": "Cross-language retrieval", "P32": "Word links and editorial roles",
          "P33": "Images and context", "P34": "Time and place"}
DEPENDENCIES = {"P31": ("rosetta", "canopus"), "P32": ("rosetta", "canopus", "sicily"),
                "P33": ("sicily", "hiragana"), "P34": ("sicily", "lire")}
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FRACTION = .25


def environment():
    files = {}
    for lab in (HERE.name, "pg_rosetta_research", "pg_canopus_transfer", "pg_contextual_research",
                "pg_integrated_research", "pg_extended_research"):
        for path in sorted((HERE.parent / lab).iterdir()):
            if path.suffix in (".py", ".csv", ".json") and path.is_file():
                files[str(path.relative_to(ROOT))] = sha(path)
    packages = {k: version(k) for k in ("torch", "numpy", "scipy", "scikit-learn", "pyarrow", "Pillow", "matplotlib")}
    return dict(python=platform.python_version(), packages=packages, code=files)


def _needs(phases, public_only):
    needed = {name for p in phases for name in DEPENDENCIES[p]}
    if public_only:
        needed -= {"lire", "hiragana"}
    return sorted(needed)


def inputs(root, rosetta, phases, public_only, offline):
    base = root / "post-submission"
    cache = base / "contextual-cache"
    data, evidence = {}, {}
    for name in _needs(phases, public_only):
        print(f"Checking {name}", flush=True)
        if name == "rosetta":
            data[name], data["berlin"] = sources.rosetta(rosetta)
            data["archive"] = (rosetta / "ugarit.zip").read_bytes()
            evidence[name] = {k: sha(rosetta / k) for k in ("summary.json", "ugarit.zip", "berlin.xml")}
        elif name == "canopus":
            data[name], _ = sources.load(base / "canopus-source-v1", offline)
            evidence[name] = {k: dict(url=url, sha256=digest) for k, (url, _, digest) in sources.FILES.items()}
        else:
            if name == "hiragana" and not (root / "releases/hiragana-v1-candidate").is_dir():
                raise FileNotFoundError("Missing Hiragana image root under releases/hiragana-v1-candidate")
            if name == "sicily":
                if not offline:
                    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
                data["snapshot"] = cache / f"isicily-{isicily.REVISION}.zip"
            corpora, metadata = _source(name, root, cache, offline)
            key = "sicily-greek" if name == "sicily" else name
            data[key] = corpora[key]
            groups, val = design.arms(data[key], 17, FRACTION)
            evidence[name] = dict(metadata, train=design.describe(groups["full"]), validation=design.describe(val))
            if name == "sicily":
                evidence[name]["fonts"] = {k: visual._font(k)[2] for k in ("GREEK", "LATIN")}
    return data, evidence


def cohort(data, name, arm):
    seed = 17 if arm == "full" else int(arm.split("-")[-1])
    grouped, val = design.arms(data[name], seed, FRACTION)
    return grouped["full" if arm == "full" else "selected"], val


def evaluate(root, phase, arm, data, device, stage):
    from . import alignment, attribution, multimodal, roles, sign_windows

    if phase == "P31":
        return alignment.run(data["rosetta"], data["canopus"], arm, device, stage)
    train, val = cohort(data, "sicily-greek", arm)
    if phase == "P32":
        rows = roles.run(data["rosetta"], data["canopus"], train, val, arm, device, stage, data["snapshot"])
        return rows + sign_windows.run(data["rosetta"], data["berlin"], data["archive"], arm, device, stage)
    if phase == "P33":
        if "hiragana" in data:
            return multimodal.run(root, *cohort(data, "hiragana", arm), arm, device, stage, train, val)
        return multimodal.simulation(train, val, device, stage)
    if phase == "P34":
        rows = attribution.run("sicily-greek", train, val, device, stage)
        if "lire" in data:
            rows += attribution.run("lire", *cohort(data, "lire", arm), device, stage)
        return rows
    raise ValueError(phase)


@contextmanager
def lock(path):
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def check_mount(root):
    if root.is_relative_to("/srv/research") and not Path("/srv/research").is_mount():
        raise RuntimeError("Research drive is not mounted")


def prepare(root, rosetta, output, *, resume, offline, public_only):
    check_mount(root)
    if not (root / "post-submission").is_dir():
        raise ValueError("Check PICTOGLYPH_RESEARCH_ROOT")
    protected = [ROOT, rosetta, root / "annotations", root / "releases",
                 root / "post-submission/canopus-source-v1", root / "post-submission/contextual-cache"]
    if output.parent != root / "post-submission" or any(output.is_relative_to(p) or p.is_relative_to(output) for p in protected):
        raise ValueError("Use a separate run directory directly under post-submission")
    if resume != output.exists():
        raise ValueError("Choose a new output, or use --resume with an existing run")
    _, evidence = inputs(root, rosetta, PHASES, public_only, offline or resume)
    plan = dict(schema=1, root=str(root), rosetta=str(rosetta), output=str(output), phases=list(PHASES),
                arms=list(ARMS), public_only=public_only, device="cpu" if public_only else "cuda",
                selected_group_fraction=FRACTION, rosetta_selected_fraction=.5, sources=evidence,
                environment=environment(), reserved_test_evaluated=False, scope="local noncommercial development")
    path = output / "plan.json"
    if resume:
        if plan != read_plan(output):
            raise ValueError("Inputs, code, environment or scope changed. Use a fresh run directory")
    else:
        output.mkdir(mode=0o700)
        json_write(path, plan)
        (output / "plan.sha256").write_text(sha(path) + "\n")
    return plan


def read_plan(output, expected=None):
    path = output / "plan.json"
    digest = (output / "plan.sha256").read_text().strip()
    if expected is not None and digest != expected:
        raise ValueError("Queue ticket differs from saved plan")
    verify(path, digest)
    plan = json.loads(path.read_text())
    if plan["output"] != str(output) or plan["reserved_test_evaluated"] is not False:
        raise ValueError("Invalid development plan")
    return plan


def saved(output, plan):
    digest = sha(output / "plan.json")
    results = {}
    for phase in plan["phases"]:
        for arm in plan["arms"]:
            name = f"{phase}-{arm}"
            folder = output / name
            if not folder.exists():
                continue
            verify(folder / "results.json", (folder / "results.sha256").read_text().strip())
            item = json.loads((folder / "results.json").read_text())
            if (item["plan_sha256"] != digest or item["reserved_test_evaluated"] is not False
                    or item["arm"] != arm or item["phase"] != phase or not item["rows"]):
                raise ValueError(f"Incorrect saved arm {name}")
            for file, checksum in item["checksums"].items():
                if Path(file).name != file:
                    raise ValueError("Invalid saved output path")
                verify(folder / file, checksum)
            results[name] = item
    return results


def refresh(output, plan):
    from . import report
    with lock(output / ".report.lock"):
        results = saved(output, plan)
        report.write(output, plan, results)
    print(f"{len(results)}/{len(plan['arms']) * len(plan['phases'])} arms verified · {output / 'index.html'}", flush=True)
    return set(results)


def run_phase(output, phase, expected, worker):
    import torch
    from . import explain

    plan = read_plan(output, expected)
    root = Path(plan["root"])
    check_mount(root)
    if (phase not in plan["phases"] or environment() != plan["environment"]
            or plan["device"] != worker["device"] or plan["public_only"] != (worker["device"] == "cpu")):
        raise ValueError("Phase, checkout, interpreter or device changed since planning")
    torch.set_num_threads(1)
    if worker["device"] == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    with lock(output / f".{phase}.lock"):
        completed = refresh(output, plan)
        data, evidence = inputs(root, Path(plan["rosetta"]), [phase], plan["public_only"], True)
        if any(v != plan["sources"][k] for k, v in evidence.items()):
            raise ValueError("Source identity changed since preflight")
        for arm in plan["arms"]:
            name = f"{phase}-{arm}"
            if name in completed:
                continue
            print(f"{name} · {PHASES[phase]} · {worker['device']}", flush=True)
            with tempfile.TemporaryDirectory(dir=output) as tmp:
                stage = Path(tmp)
                if worker["device"] == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                rows = evaluate(root, phase, arm, data, worker["device"], stage)
                if worker["device"] == "cuda":
                    worker["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
                if not rows or environment() != plan["environment"] or read_plan(output, expected) != plan:
                    raise ValueError("Empty arm or configuration changed during evaluation")
                explain.write(stage, phase, arm)
                checksums = {p.name: sha(p) for p in stage.iterdir()}
                result = dict(phase=phase, arm=arm, worker=worker, rows=rows, checksums=checksums,
                              reserved_test_evaluated=False, plan_sha256=expected)
                json_write(stage / "results.json", result)
                (stage / "results.sha256").write_text(sha(stage / "results.json") + "\n")
                stage.rename(output / name)
            completed = refresh(output, plan)
