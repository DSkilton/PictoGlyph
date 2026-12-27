"""P67–P74. Matched semantic discovery experiments on development objects."""
import tempfile
from pathlib import Path

from ..pg_context_learning.study import ROOT, ARMS, FRACTION, check_mount, lock, read_plan, saved, cohort
from ..pg_discovery_research import sources
from ..pg_extended_research.common import json_write, sha
from ..pg_integrated_research.design import describe
from ..pg_sign_investigation import numbers, provenance, study as previous

HERE = Path(__file__).resolve().parent
PHASES = {
    "P67": "Totals, subtotals and grand totals",
    "P68": "Differences and possible balances",
    "P69": "Fractions and measurement patterns",
    "P70": "Possible commodity labels",
    "P71": "Recurring prefixes and suffixes",
    "P72": "Headings and closing formulas",
    "P73": "Arithmetic, text and archaeological context",
    "P74": "Blind checks on known scripts",
}
READERS = {
    "linear-a": ("P58", sources.catalogues.linear_a),
    "linear-b": ("P57", sources.catalogues.linear_b),
    "indus": ("P58", sources.catalogues.indus),
    "cuneiform": ("P57", sources.cuneiform.load),
}


def environment():
    record = previous.environment()
    record["code"].update({str(p.relative_to(ROOT)): sha(p) for p in HERE.glob("*.py")})
    return record


def inputs(root, phases, public_only, offline):
    phases = set(phases)
    if not phases or not phases <= PHASES.keys():
        raise ValueError("Unknown semantic discovery experiment")
    cache = root / "post-submission/discovery-cache-v1"
    data, evidence = {"cache": cache}, {}
    for name, (catalogue, reader) in READERS.items():
        if (name == "cuneiform" and "P74" not in phases) or (name == "indus" and not phases & {"P71","P72","P73"}):
            continue
        print(f"Checking {name}", flush=True)
        keys, credit = sources.PANELS[catalogue][name]
        paths = [sources.cached(cache, key, offline) for key in keys]
        data[name], counts = sources.rows_for(name, reader(*paths))
        training = {arm: describe(cohort(data, name, arm)[0]) for arm in ARMS}
        held = describe(cohort(data, name, "full")[1])
        files = {k: dict(url=sources.FILES[k][0], sha256=sources.FILES[k][2]) for k in keys}
        evidence[name] = dict(**counts, credit=credit, training=training, validation=held, files=files)
        print(f"  {training['full']['groups']:,} full training and {held['groups']:,} validation groups", flush=True)
    if phases - {"P71","P74"}:
        evidence.update(numbers.prepare(cache, offline))
    if "P73" in phases:
        provenance.attach(data)
    return data, evidence


def evaluate(phase, arm, data, device, stage):
    if phase in ("P67", "P68"):
        from . import arithmetic
        return arithmetic.run(phase, data, arm, device, stage)
    if phase in ("P69", "P70"):
        from . import measures
        return measures.run(phase, data, arm, device, stage)
    if phase in ("P71", "P72"):
        from . import structure
        return structure.run(phase, data, arm, device, stage)
    if phase == "P73":
        from . import evidence
        return evidence.run(data, arm, device, stage)
    if phase == "P74":
        from . import known
        return known.run(data, arm, device, stage)
    raise ValueError(phase)


def prepare(root, output, *, resume, offline, public_only):
    check_mount(root)
    base = root / "post-submission"
    if not base.is_dir() or base.is_symlink():
        raise ValueError("Check PICTOGLYPH_RESEARCH_ROOT and its post-submission folder")
    if (output.parent != base or output.name in previous.PROTECTED or
            output.is_relative_to(ROOT) or output.is_symlink() or output.resolve() != output):
        raise ValueError("Use a separate run directory directly under post-submission")
    if resume != output.exists() or (resume and not output.is_dir()):
        raise ValueError("Choose a fresh output, or use --resume with an existing run")
    prior = read_plan(output) if resume else None
    _, evidence = inputs(root, PHASES, public_only, offline or resume)
    plan = dict(schema=1, root=str(root), output=str(output), phases=list(PHASES), arms=list(ARMS),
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
    if plan["phases"] != list(PHASES) or plan["arms"] != list(ARMS):
        raise ValueError("Expected a P67–P74 plan")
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
    if (plan["phases"] != list(PHASES) or phase not in PHASES or plan["device"] != worker["device"] or environment() != plan["environment"]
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
