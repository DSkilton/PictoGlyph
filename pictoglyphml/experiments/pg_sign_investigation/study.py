"""Sign investigation across fixed development cohorts."""
import tempfile
from pathlib import Path

from ..pg_context_learning import study as context
from ..pg_context_learning.study import ROOT, ARMS, FRACTION, check_mount, lock, read_plan, saved, cohort
from ..pg_extended_research.common import json_write, sha
from ..pg_discovery_research import study as discovery, sources, order
from . import assets

HERE = Path(__file__).resolve().parent
PHASES = {
    "P59": "Does order survive formula and position controls?",
    "P60": "Where do signs occur?",
    "P61": "Which units recur on other objects?",
    "P62": "Linear A and B correspondence candidates",
    "P63": "Quantities and accounting checks",
    "P64": "Predicting catalogue context on other objects",
    "P65": "Ranking signs with visual and historical evidence",
    "P66": "Blind checks on known scripts",
}
SEQUENCE = {"P59", "P60", "P61"}
HISTORY = ("linear-a", "indus", "linear-b", "sicily-greek", "lire")
PROTECTED = {"contextual-cache", "canopus-source-v1", "discovery-cache-v1", "discovery-inputs-v1"}


def environment():
    record = discovery.environment()
    record["code"].update({str(p.relative_to(ROOT)): sha(p) for p in HERE.glob("*.py")})
    return record


def inputs(root, phases, public_only, offline):
    phases = set(phases)
    if not phases or not phases <= PHASES.keys():
        raise ValueError("Unknown investigation")
    cache = root / "post-submission/discovery-cache-v1"
    data, evidence = {"cache": cache}, {}
    if phases - {"P62", "P63"}:
        values, credits = context.inputs(root, None, ["P34"], public_only or not (phases - {"P66"}), offline)
        data.update(values)
        evidence.update(credits)
    for phase in ("P57", "P58"):
        if phases & SEQUENCE:
            groups, identities = sources.load(root, phase, public_only, offline)
            evidence[phase] = identities
            data.update({name: rows for name, rows in groups.items() if rows is not None})
        else:
            # Reuse the same parent and duplicate rules without reloading the larger corpora.
            readers = {"linear-b": sources.catalogues.linear_b, "linear-a": sources.catalogues.linear_a,
                       "indus": sources.catalogues.indus, "coptic": sources.catalogues.coptic}
            for name, (keys, credit) in sources.PANELS[phase].items():
                if name not in readers or (name == "coptic" and "P66" not in phases):
                    continue
                paths = [sources.cached(cache, k, offline) for k in keys]
                groups, _ = sources.rows_for(name, readers[name](*paths))
                data[name] = groups
                evidence[name + "-inputs"] = {k: sources.FILES[k][2] for k in keys}
    if phases & SEQUENCE:
        for name in ("linear-a", "linear-b", "coptic", "indus"):
            identity = evidence["P57" if name in ("linear-b", "coptic") else "P58"][name]
            evidence[name + "-inputs"] = {k: v["sha256"] for k,v in identity["files"].items()}
    if phases & {"P62", "P65"}:
        evidence["fonts"] = assets.prepare(cache, offline)
    if "P63" in phases:
        from . import aegean
        evidence["quantities"] = aegean.prepare(cache, offline)
    if phases & {"P64", "P65"}:
        from .provenance import attach
        attach(data)
    return data, evidence


def evaluate(phase, arm, data, device, stage):
    if phase in SEQUENCE:
        from . import robust, segments
        method = dict(P59=robust.p59, P60=robust.p60, P61=segments.p61)[phase]
        rows = []
        for name in sorted(data.keys() - {"snapshot", "cache"}):
            train, val = cohort(data, name, arm)
            full, _ = cohort(data, name, "full")
            order._check(name, full, val)
            print(f"  {name} · {len(train):,} training and {len(val):,} validation groups", flush=True)
            if phase == "P61":
                rows.extend(method(name, train, val, device, stage))
            else:
                rows.extend(method(name, train, val, device, stage, full))
        return rows
    if phase == "P62":
        from . import aegean, images
        rows = aegean.p62(data, arm, device, stage)
        return rows + images.correspondences(data, device, stage)
    if phase == "P63":
        from .aegean import p63
        return p63(data, arm, device, stage)
    if phase in {"P64", "P65"}:
        from . import provenance, fusion
        method = provenance.p64 if phase == "P64" else fusion.p65
        rows = []
        for name in HISTORY:
            if name in data:
                train, val = cohort(data, name, arm)
                order._check(name, train, val)
                rows.extend(method(name, train, val, device, stage, data["cache"]))
        return rows
    if phase == "P66":
        from .blind import p66
        return p66(data, arm, device, stage)
    raise ValueError(phase)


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
        raise ValueError("Expected a P59–P66 plan")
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
