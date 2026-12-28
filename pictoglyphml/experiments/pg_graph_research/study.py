"""Plan paired graph runs. Publish each arm only when all its files are complete."""
from importlib import import_module
from pathlib import Path
import tempfile

from ..pg_context_learning.study import ROOT, ARMS, FRACTION, check_mount, lock, read_plan, saved
from ..pg_extended_research.common import json_write, sha
from ..pg_sign_investigation import study as previous
from . import audit, panels

HERE = Path(__file__).resolve().parent
PHASES = {
    "P107": "Recurring sign relationships",
    "P108": "Structural roles across scripts",
    "P109": "Local and shared sign use",
    "P110": "Period comparisons within sites",
    "P111": "Hidden Rosetta word links",
    "P112": "Predicting graph neighbours",
    "P113": "Challenges to candidate relationships",
    "P114": "Learning and retaining earlier relationships",
}
MODULES = dict(zip(PHASES, ("discovery", "profiles", "discovery", "discovery", "profiles", "models", "discovery", "models"), strict=True))


def environment():
    record = previous.environment()
    for folder in (HERE, HERE.parent / "pg_cumulative", HERE.parent / "pg_pattern_research",
                   HERE.parent / "pg_hypothesis_research", HERE.parent / "pg_semantic_discovery",
                   HERE.parent / "pg_translation_keys"):
        record["code"].update({str(p.relative_to(ROOT)): sha(p) for p in folder.glob("*.py")})
    return record


def evaluate(phase, arm, data, device, stage):
    return import_module("." + MODULES[phase], __package__).run(phase, data, arm, device, stage)


def check_plan(plan):
    if (plan.get("study") != "graph-discovery-v1" or plan.get("phases") != list(PHASES)
            or plan.get("arms") != list(ARMS) or not plan.get("graph")
            or plan.get("reserved_test_evaluated") is not False):
        raise ValueError("Expected a P107–P114 development plan")


def prepare(root, output, *, graph, resume, public_only):
    check_mount(root)
    base = root / "post-submission"
    if not base.is_dir() or base.is_symlink():
        raise ValueError("Check PICTOGLYPH_RESEARCH_ROOT and its post-submission folder")
    if (output.parent != base or output.name in previous.PROTECTED | {"catalogues-v1"}
            or output.is_relative_to(ROOT) or output.is_symlink() or output.resolve() != output):
        raise ValueError("Use a separate run directory directly under post-submission")
    if resume != output.exists() or (resume and not output.is_dir()):
        raise ValueError("Choose a fresh output, or use --resume with an existing run")
    prior = read_plan(output) if resume else None
    if prior:
        check_plan(prior)
        if graph is None:
            graph = Path(prior["graph"])
    if not graph or graph == output or graph.is_symlink() or graph.resolve().is_relative_to(ROOT):
        raise ValueError("Pass --graph with the existing P99 directory outside the checkout")
    graph = graph.absolute()
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        stage = Path(tmp)
        _, sources = audit.inputs(root, graph, output if resume else stage, build=not resume)
        plan = dict(study="graph-discovery-v1", schema=1, root=str(root), output=str(output), graph=str(graph),
                    phases=list(PHASES), arms=list(ARMS), public_only=public_only, device="cpu" if public_only else "cuda",
                    selected_group_fraction=FRACTION, rosetta_selected_fraction=.5, sources=sources,
                    environment=environment(), reserved_test_evaluated=False, scope="local noncommercial development")
        if resume:
            if prior != plan:
                raise ValueError("Graph, index, environment or code changed. Use a fresh output")
        else:
            json_write(stage / "plan.json", plan)
            (stage / "plan.sha256").write_text(sha(stage / "plan.json") + "\n")
            if output.exists() or output.is_symlink():
                raise FileExistsError(output)
            stage.rename(output)
    return plan


def refresh(output, plan):
    from . import report
    check_plan(plan)
    with lock(output / ".report.lock"):
        audit.verify_outputs(output, plan)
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
        archive, evidence = audit.inputs(root, Path(plan["graph"]), output)
        if evidence != plan["sources"]:
            raise ValueError("Source identity changed since preflight")
        data = panels.load(output / audit.INDEX, evidence["graph"]["occurrences"])
        data["rosetta"] = archive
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
