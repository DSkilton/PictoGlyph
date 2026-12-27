"""P51–P58. One protected plan and one gpuq ticket per phase."""
import tempfile
from pathlib import Path

from ..pg_context_learning import study as context
from ..pg_context_learning.study import ROOT, ARMS, FRACTION, check_mount, lock, read_plan, saved
from ..pg_extended_research.common import json_write, sha
from ..pg_symbol_research import study as symbols

HERE = Path(__file__).resolve().parent
PHASES = {
    "P51": "Blind recovery with equal windows",
    "P52": "How many sign groups does the evidence support?",
    "P53": "Visual families and sign behaviour",
    "P54": "Candidate alternative forms",
    "P55": "Sign use across places and periods",
    "P56": "Learning when to trust each clue",
    "P57": "Replication on known scripts",
    "P58": "Exploratory Linear A and Indus patterns",
}


def environment():
    record = context.environment()
    for folder in (symbols.HERE, HERE):
        record["code"].update({str(p.relative_to(ROOT)): sha(p) for p in folder.glob("*.py")})
    return record


def p46_source(root, previous, release):
    if not previous or previous.parent != root / "post-submission":
        raise ValueError("Pass --previous with the original P43–P50 run under post-submission")
    prior = read_plan(previous)
    if (prior["phases"] != list(symbols.PHASES) or prior["arms"] != list(ARMS) or prior["public_only"]
            or prior["root"] != str(root) or prior["device"] != "cuda" or prior["sources"]["hiragana"] != release):
        raise ValueError("Expected the P43–P50 GPU study with the same approved Hiragana release")
    archives = saved(previous, dict(prior, phases=["P46"]))
    expected = {"hiragana-clusters.json", "hiragana-clusters.npz"}
    if len(archives) != len(ARMS) or any(not expected <= a["checksums"].keys() for a in archives.values()):
        raise ValueError("Missing original P46 Hiragana archives. Keep the original directory name, including any #")
    return dict(plan=sha(previous / "plan.json"), arms={k: sha(previous / k / "results.json") for k in archives})


def inputs(root, phases, public_only, offline, previous=None):
    if not phases or not set(phases) <= PHASES.keys():
        raise ValueError("Unknown discovery study")
    data, evidence = {}, {}
    if set(phases) - {"P57", "P58"}:
        dependencies = ["P33"] if "P54" in phases else []
        if set(phases) & {"P51", "P52", "P55"}:
            dependencies.append("P34")
        data, evidence = context.inputs(root, None, dependencies or ["P33"], public_only or not dependencies, offline)
        data["root"] = root
        if "hiragana" in data:
            print("Verifying all four original P46 arms", flush=True)
            evidence["p46"] = p46_source(root, previous, evidence["hiragana"])
            data["p46"] = previous
    if set(phases) & {"P57", "P58"}:
        from . import sources
        for phase in ("P57", "P58"):
            if phase in phases:
                data[phase], evidence[phase] = sources.load(root, phase, public_only, offline)
    return data, evidence


def evaluate(phase, arm, data, device, stage):
    from . import families, gate, history, order
    if phase in {"P57", "P58"}:
        from . import sources
        return sources.evaluate(data[phase], arm, device, stage)
    methods = dict(P51=order.p51, P52=order.p52, P53=families.p53, P54=families.p54,
                   P55=history.p55, P56=gate.p56)
    return methods[phase](data, arm, device, stage)


def prepare(root, output, *, resume, offline, public_only, previous=None):
    check_mount(root)
    base = root / "post-submission"
    if not base.is_dir() or base.is_symlink():
        raise ValueError("Check PICTOGLYPH_RESEARCH_ROOT and its post-submission folder")
    if (output.parent != base or output.name in {"contextual-cache", "canopus-source-v1", "discovery-cache-v1", "discovery-inputs-v1"} or
            output.is_relative_to(ROOT) or output.is_symlink() or output.resolve() != output):
        raise ValueError("Use a separate run directory directly under post-submission")
    if resume != output.exists() or (resume and not output.is_dir()):
        raise ValueError("Choose a fresh output, or use --resume with an existing run")
    if resume:
        prior = read_plan(output)
        if previous is None and prior.get("previous"):
            previous = Path(prior["previous"])
    if previous:
        if previous.is_symlink() or public_only:
            raise ValueError("Use the original P46 output directory for a local study")
        previous = previous.resolve()
    _, evidence = inputs(root, PHASES, public_only, offline or resume, previous)
    plan = dict(schema=1, root=str(root), output=str(output), phases=list(PHASES), arms=list(ARMS),
                public_only=public_only, device="cpu" if public_only else "cuda", selected_group_fraction=FRACTION,
                sources=evidence, previous=str(previous) if previous else None, environment=environment(), reserved_test_evaluated=False,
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
    if plan["phases"] != list(PHASES) or plan["arms"] != list(ARMS):
        raise ValueError("Expected a P51–P58 plan")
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
        data, evidence = inputs(root, [phase], plan["public_only"], True, Path(plan["previous"]) if plan["previous"] else None)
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
