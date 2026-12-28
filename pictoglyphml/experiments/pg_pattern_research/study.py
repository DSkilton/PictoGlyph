"""Run matched P91–P98 studies with verified development sources."""
import tempfile
from importlib import import_module
from pathlib import Path

from ..pg_context_learning.study import ROOT, ARMS, FRACTION, check_mount, lock, read_plan, saved, cohort
from ..pg_discovery_research import sources
from ..pg_extended_research.common import json_write, sha
from ..pg_accounting_research import study as previous
from . import motifs
from ..pg_sign_investigation.study import PROTECTED

HERE = Path(__file__).resolve().parent
PHASES = {
    "P91": "Recurring sign sequences",
    "P92": "Position and boundaries",
    "P93": "Substitutions in shared frames",
    "P94": "Metadata and prediction",
    "P95": "Amounts and markers",
    "P96": "Transfer and formula controls",
    "P97": "Learning and forgetting",
    "P98": "Replication and opportunities",
}
PAIR = ["P91", "P98"]
MODULES = dict(zip(PHASES, ("motifs", "context", "substitution", "context", "quantity", "challenge", "memory", "replication"), strict=True))


def environment():
    record = previous.environment()
    record["code"].update({str(p.relative_to(ROOT)): sha(p) for p in HERE.glob("*.py")})
    return record


def inputs(root, phases, public_only, offline):
    if not phases or not set(phases) <= PHASES.keys():
        raise ValueError("Unknown study")
    data, evidence = previous.inputs(root, ["P90"], public_only, offline)
    if "P96" in phases:
        for name, phase, parse in (("linear-b","P57",sources.catalogues.linear_b), ("indus","P58",sources.catalogues.indus)):
            print(f"Checking {name}", flush=True)
            keys, credit = sources.PANELS[phase][name]
            paths = [sources.cached(data["cache"], key, offline) for key in keys]
            data[name], counts = sources.rows_for(name, parse(*paths))
            files = {key: dict(url=sources.FILES[key][0], sha256=sources.FILES[key][2]) for key in keys}
            evidence[name] = dict(**counts, files=files, credit=credit, **previous._identity(data,name))
    return data, evidence


def evaluate(phase, arm, data, device, stage):
    module = import_module("."+MODULES[phase], __package__)
    return module.run(phase, data, arm, device, stage)


def _freeze(data):
    locks = {}
    for arm in ARMS:
        train, _ = cohort(data, "linear-a", arm)
        locks[arm] = motifs.freeze(train, arm)
        print(f"{arm} · {len(locks[arm]['patterns'])} candidates frozen on {len(train)} training parents", flush=True)
    return locks


def check_plan(plan):
    locks = plan.get("shortlists", {})
    if (plan.get("phases") not in (PAIR, list(PHASES)) or plan.get("arms") != list(ARMS)
            or set(locks) != set(ARMS) or any(locks[a]["arm"] != a for a in ARMS)
            or plan.get("reserved_test_evaluated") is not False):
        raise ValueError("Expected a locked P91 and P98 plan or a complete P91–P98 plan")


def frozen_data(output, arm):
    plan = read_plan(output)
    check_plan(plan)
    if environment() != plan["environment"]:
        raise ValueError("Restore the original code and environment to replay this study")
    check_mount(Path(plan["root"]))
    data, evidence = inputs(Path(plan["root"]), ["P98"], plan["public_only"], True)
    if any(v != plan["sources"][k] for k,v in evidence.items()):
        raise ValueError("Source changed after nomination")
    return dict(data, shortlist=plan["shortlists"][arm])


def prepare(root, output, *, resume, offline, public_only, scope=None):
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
    if scope not in (None, "pair", "all"):
        raise ValueError("Invalid scope")
    if resume:
        check_plan(prior)
    phases = prior["phases"] if resume and scope is None else (list(PHASES) if scope=="all" else PAIR)
    data, evidence = inputs(root, phases, public_only, offline or resume)
    locks = prior["shortlists"] if resume else _freeze(data)
    plan = dict(schema=1, root=str(root), output=str(output), phases=phases, arms=list(ARMS), shortlists=locks,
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
                rows = evaluate(phase, arm, dict(data, shortlist=plan["shortlists"][arm]), worker["device"], stage)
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
