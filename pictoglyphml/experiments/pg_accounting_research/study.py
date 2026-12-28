"""Run matched P83–P90 studies with verified development sources."""
import tempfile
from pathlib import Path

from ..pg_context_learning.study import ROOT, ARMS, FRACTION, check_mount, lock, read_plan, saved, cohort
from ..pg_discovery_research import sources
from ..pg_extended_research.common import json_write, sha
from ..pg_integrated_research.design import describe
from ..pg_hypothesis_research import study as previous
from ..pg_sign_investigation import aegean, numbers, provenance
from ..pg_sign_investigation.study import PROTECTED

HERE = Path(__file__).resolve().parent
PHASES = {
    "P83": "Where the account starts",
    "P84": "Interleaved quantities",
    "P85": "Fraction constraints",
    "P86": "Recovering missing quantities",
    "P87": "Subtotals and adjustments",
    "P88": "Variation between attributed hands",
    "P89": "Item markers and quantity rules",
    "P90": "Blind discovery of accounting markers",
}


def environment():
    record = previous.environment()
    record["code"].update({str(p.relative_to(ROOT)): sha(p) for p in HERE.glob("*.py")})
    return record


def _identity(data, name):
    training = {arm: describe(cohort(data, name, arm)[0]) for arm in ARMS}
    return dict(training=training, validation=describe(cohort(data, name, "full")[1]))


def inputs(root, phases, public_only, offline):
    if not phases or not set(phases) <= PHASES.keys():
        raise ValueError("Unknown accounting study")
    cache = root / "post-submission/discovery-cache-v1"
    if cache.is_symlink():
        raise ValueError("Use a real discovery cache")
    data = {"cache": cache}
    name = "linear-a"
    print("Checking SigLA parents and normalised GORILA tablet entries", flush=True)
    keys, credit = sources.PANELS["P58"][name]
    paths = [sources.cached(cache, key, offline) for key in keys]
    data[name], counts = sources.rows_for(name, sources.catalogues.linear_a(*paths))
    evidence = numbers.prepare(cache, offline)
    docs = aegean.sigla_docs(cache)
    for row in data[name]:
        row["meta"] = provenance._aegean(docs[row["group"]], True)
    files = {key: dict(url=sources.FILES[key][0], sha256=sources.FILES[key][2]) for key in keys}
    evidence[name] = dict(**counts, files=files, credit=credit, **_identity(data, name))
    return data, evidence


def evaluate(phase, arm, data, device, stage):
    if phase in ("P83", "P84"):
        from . import boundaries as module
    elif phase in ("P85", "P86"):
        from . import amounts as module
    elif phase in ("P87", "P90"):
        from . import blind as module
    elif phase in ("P88", "P89"):
        from . import context as module
    else:
        raise ValueError("Unknown study")
    return module.run(phase, data, arm, device, stage)


def prepare(root, output, *, resume, offline, public_only):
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
        raise ValueError("Expected a P83–P90 plan")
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
                from .graph import bind
                bind(stage, data, arm)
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
