"""P43–P50. One protected plan and one gpuq ticket per phase."""
import tempfile
from pathlib import Path

from ..pg_context_learning import study as context
from ..pg_context_learning.study import ROOT, ARMS, FRACTION, check_mount, lock, read_plan, saved
from ..pg_extended_research.common import json_write, sha
from ..pg_integrated_research import routes


HERE = Path(__file__).resolve().parent
PHASES = {
    "P43": "Changes in sign use over time",
    "P44": "Geographic patterns in sign use",
    "P45": "Coastal connections and cultural contact",
    "P46": "Visual families and possible variants",
    "P47": "Word boundaries and endings",
    "P48": "Editorial categories from context",
    "P49": "Blind recovery on known scripts",
    "P50": "Images, neighbours and historical context",
}


def environment():
    record = context.environment()
    record["code"].update({str(p.relative_to(ROOT)): sha(p) for p in HERE.glob("*.py")})
    return record


def inputs(root, phases, public_only, offline):
    if not phases or not set(phases) <= PHASES.keys():
        raise ValueError("Unknown symbol study")
    dependencies = ["P33"] if "P46" in phases else []
    if "P49" in phases:
        dependencies.append("P34")
    data, evidence = context.inputs(root, None, dependencies or ["P33"], public_only or not dependencies, offline)
    data["root"] = root
    if "P45" in phases:
        print("Checking ORBIS coastal links", flush=True)
        data["orbis"] = routes.prefetch(root / "post-submission/contextual-cache", offline)
        evidence["orbis"] = dict(source=routes.SOURCE, files=routes.FILES)
    return data, evidence


def evaluate(phase, arm, data, device, stage):
    from . import appearance, blind, history, language, visual_review

    methods = dict(P43=history.p43, P44=history.p44, P45=history.p45, P46=appearance.p46,
                   P47=language.p47, P48=language.p48, P49=blind.p49, P50=appearance.p50)
    rows = methods[phase](data, arm, device, stage)
    if phase in ("P46", "P50"):
        visual_review.write(phase, stage)
    return rows


def prepare(root, output, *, resume, offline, public_only):
    check_mount(root)
    base = root / "post-submission"
    if not base.is_dir() or base.is_symlink():
        raise ValueError("Check PICTOGLYPH_RESEARCH_ROOT and its post-submission folder")
    if (output.parent != base or output.name in {"contextual-cache", "canopus-source-v1"} or
            output.is_relative_to(ROOT) or output.is_symlink() or output.resolve() != output):
        raise ValueError("Use a separate run directory directly under post-submission")
    if resume != output.exists() or (resume and not output.is_dir()):
        raise ValueError("Choose a fresh output, or use --resume with an existing run")
    if resume:
        previous = read_plan(output)
    _, evidence = inputs(root, PHASES, public_only, offline or resume)
    plan = dict(schema=1, root=str(root), output=str(output), phases=list(PHASES), arms=list(ARMS),
                public_only=public_only, device="cpu" if public_only else "cuda", selected_group_fraction=FRACTION,
                sources=evidence, environment=environment(), reserved_test_evaluated=False,
                scope="local noncommercial development")
    if resume:
        if plan != previous:
            raise ValueError("Inputs, sources, environment or code changed. Use a fresh output")
    else:
        output.mkdir(mode=0o700)
        json_write(output / "plan.json", plan)
        (output / "plan.sha256").write_text(sha(output / "plan.json") + "\n")
    return plan


def refresh(output, plan):
    from . import report
    if plan["phases"] != list(PHASES) or plan["arms"] != list(ARMS):
        raise ValueError("Expected a P43–P50 plan")
    with lock(output / ".report.lock"):
        results = saved(output, plan)
        report.write(output, plan, results)
    print(f"{len(results)}/{len(PHASES) * len(ARMS)} arms verified · {output / 'index.html'}", flush=True)
    return set(results)


def run_phase(output, phase, expected, worker):
    import torch

    plan = read_plan(output, expected)
    root = Path(plan["root"])
    check_mount(root)
    if (phase not in PHASES or plan["device"] != worker["device"] or environment() != plan["environment"]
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
        data, evidence = inputs(root, [phase], plan["public_only"], True)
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
