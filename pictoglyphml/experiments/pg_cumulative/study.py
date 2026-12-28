"""Run paired P100–P106 studies with verified development sources."""
import tempfile
from pathlib import Path

from ..pg_context_learning.study import ROOT, ARMS, FRACTION, check_mount, lock, read_plan, saved, cohort
from ..pg_extended_research.common import json_write, sha
from ..pg_pattern_research import study as parent
from ..pg_sign_investigation.study import PROTECTED

HERE = Path(__file__).resolve().parent
PHASES = {
    "P100": "Retrieve similar training examples",
    "P101": "Route by recorded site",
    "P102": "Resolve disagreements",
    "P103": "Replay earlier examples",
    "P104": "Test cross-site transfer",
    "P105": "Challenge recommendations",
    "P106": "Check retention across domains",
}


def environment():
    record = parent.environment()
    for name in ("study.py","learning.py","report.py","results_view.py","queueing.py","__main__.py"):
        path = HERE / name
        record["code"][str(path.relative_to(ROOT))] = sha(path)
    return record


def inputs(root, previous):
    if previous.parent != root / "post-submission" or previous.is_symlink() or not previous.is_dir():
        raise ValueError("Select a completed P91–P98 study under post-submission")
    plan = read_plan(previous)
    parent.check_plan(plan)
    if plan["phases"] != list(parent.PHASES) or plan["root"] != str(root):
        raise ValueError("P97 is required. Use a P91–P98 --scope all study with this research root.")
    if parent.environment() != plan["environment"]:
        raise ValueError("Restore the P97 code and environment")
    runs = saved(previous, plan)
    if len(runs) != len(plan["phases"])*len(ARMS):
        raise ValueError("The linked study is incomplete")
    data, sources = parent.inputs(root, ["P97"], plan["public_only"], True)
    if any(plan["sources"].get(k)!=v for k,v in sources.items()):
        raise ValueError("P97 source changed")
    files = {}
    for arm in ARMS:
        name = "P97-"+arm
        files[arm] = sha(previous/name/"results.json")
        if "p97-parent.npz" not in runs[name]["checksums"]:
            raise ValueError("Missing P97 weights for "+arm)
    sources["memory"] = dict(credit="Verified P97 training memory", plan=sha(previous/"plan.json"), results=files)
    return dict(data, previous=previous), sources


def evaluate(phase, arm, data, device, stage):
    from .learning import run
    return run(phase,data,arm,device,stage)


def check_plan(plan):
    if (plan.get("phases") != list(PHASES) or plan.get("arms") != list(ARMS)
            or plan.get("reserved_test_evaluated") is not False or not plan.get("previous")):
        raise ValueError("Expected a P100–P106 development plan")


def prepare(root, output, *, previous, resume, public_only):
    check_mount(root)
    base = root / "post-submission"
    if not base.is_dir() or base.is_symlink():
        raise ValueError("Check PICTOGLYPH_RESEARCH_ROOT and its post-submission folder")
    if (output.parent != base or output.name in PROTECTED or
            output.is_relative_to(ROOT) or output.is_symlink() or output.resolve() != output):
        raise ValueError("Use a separate run directory directly under post-submission")
    if resume != output.exists() or (resume and not output.is_dir()):
        raise ValueError("Choose a fresh output, or use --resume with an existing run")
    prior = read_plan(output) if resume else None
    if prior:
        check_plan(prior)
    if previous is None:
        if not prior:
            raise ValueError("Use --previous with the full pattern study")
        previous = Path(prior["previous"])
    _, evidence = inputs(root, previous)
    plan = dict(schema=1, root=str(root), output=str(output), phases=list(PHASES), arms=list(ARMS), previous=str(previous),
                public_only=public_only, device="cpu" if public_only else "cuda", selected_group_fraction=FRACTION,
                sources=evidence, environment=environment(), reserved_test_evaluated=False,
                scope="local noncommercial development")
    if resume:
        if plan != prior:
            raise ValueError("Inputs, sources, environment or code changed. Use a fresh output")
    else:
        output.mkdir(mode=0o700)
        json_write(output / "plan.json", plan)
        (output / "plan.sha256").write_text(sha(output / "plan.json") + "\n")
    return plan


def refresh(output, plan):
    from . import report
    check_plan(plan)
    with lock(output / ".report.lock"):
        results = saved(output, plan)
        report.write(output, plan, results)
    print(f"{len(results)}/{len(plan['phases']) * len(ARMS)} arms verified · {output / 'index.html'}", flush=True)
    return set(results)


def run_phase(output, phase, expected, worker):
    import torch

    plan = read_plan(output, expected)
    root = Path(plan["root"])
    check_mount(root)
    check_plan(plan)
    if (phase not in plan["phases"] or plan["device"] != worker["device"] or environment() != plan["environment"]
            or plan["public_only"] != (worker["device"] == "cpu")):
        raise ValueError("Phase, checkout, interpreter or device changed since planning")
    torch.set_num_threads(1)
    cuda = worker["device"] == "cuda"
    if cuda:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    with lock(output / f".{phase}.lock"):
        completed = refresh(output, plan)
        outstanding = [arm for arm in ARMS if f"{phase}-{arm}" not in completed]
        if not outstanding:
            return
        data, evidence = inputs(root, Path(plan["previous"]))
        if any(v != plan["sources"][k] for k, v in evidence.items()):
            raise ValueError("Source identity changed since preflight")
        for arm in outstanding:
            name = f"{phase}-{arm}"
            print(f"{name} · {PHASES[phase]} · {worker['device']}", flush=True)
            with tempfile.TemporaryDirectory(dir=output) as tmp:
                stage = Path(tmp)
                if cuda:
                    torch.cuda.reset_peak_memory_stats()
                rows = evaluate(phase, arm, data, worker["device"], stage)
                if cuda:
                    worker["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
                if not rows or environment() != plan["environment"] or read_plan(output, expected) != plan:
                    raise ValueError("Empty arm or configuration changed during evaluation")
                checksums = {p.name: sha(p) for p in stage.iterdir()}
                result = dict(phase=phase, arm=arm, worker=worker, rows=rows, checksums=checksums,
                              reserved_test_evaluated=False, plan_sha256=expected)
                json_write(stage / "results.json", result)
                (stage / "results.sha256").write_text(sha(stage / "results.json") + "\n")
                stage.rename(output / name)
            refresh(output, plan)
