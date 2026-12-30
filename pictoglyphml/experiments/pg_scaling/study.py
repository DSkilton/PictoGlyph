"""P148–P150. Add scale comparisons without changing the live P140–P147 plan."""
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

from ..pg_context_learning import queueing as gpuq
from ..pg_context_learning.study import ROOT, lock, read_plan
from ..pg_experts import experiment, panels, study as previous, training
from ..pg_extended_research.common import json_write, sha
from ..pg_image_library import workflow
from ..pg_image_library.sequence import _controls
from ..pg_unified.ranking import credit
from . import fitting, reporting

STUDY = "pg-scaling-v1"
JOBS = previous.JOBS
REQUIRED = {"metrics.json"}


def environment():
    env = previous.environment()
    for name in ("__init__.py", "__main__.py", "fitting.py", "study.py", "reporting.py"):
        path = Path(__file__).with_name(name)
        env["code"][str(path.relative_to(ROOT))] = sha(path)
    return env


def location(root, scope):
    output = previous.location(root, scope).with_name(f"p148-p151-{scope}")
    if output.is_symlink() or (output / "fits").is_symlink():
        raise ValueError("Refusing linked study paths")
    return output


def checked_cache(cache):
    if not cache.is_absolute() or cache.is_relative_to(ROOT) or cache.resolve() != cache:
        raise ValueError("Use an absolute, unlinked model directory outside the repository")
    if cache.is_relative_to("/mnt/e") and not Path("/mnt/e").is_mount():
        raise ValueError("Mount the E drive for model storage")
    return cache


def load(output, expected=None):
    if not (output / "plan.sha256").is_file():
        raise ValueError(f"No plan in {output}. Run the scaling launcher first.")
    if any((output / name).is_symlink() for name in ("plan.sha256", "plan.json")):
        raise ValueError("Refusing linked plan")
    plan = read_plan(output, expected)
    if (plan["study"] != STUDY or plan["jobs"] != JOBS or plan["models"] != fitting.GRID
            or plan["epochs"] != fitting.EPOCHS or location(Path(plan["root"]), plan["scope"]) != output):
        raise ValueError("Expected the original scale comparison")
    if not checked_cache(Path(plan["cache"])).is_dir():
        raise ValueError("Missing original model directory")
    return plan


def prepare(root, scope, queue_home, fetch=False, model_root=None):
    output = location(root, scope)
    cache = checked_cache(model_root / output.name if model_root else output / "fits")
    if model_root and (cache.is_relative_to(output) or output.is_relative_to(cache)):
        raise ValueError("Keep the external model cache separate from reports")
    with lock(output.parent / f".{output.name}.lock"):
        rows, source = previous.records(root, scope, fetch)
        for arm in ("selected", "full"):
            panels.prepare(panels.split(rows, arm)[1])
        old = previous.location(root, scope)
        reuse = None
        if old.exists():
            anchor = previous.load(old)
            if (anchor["source"] != source or anchor["environment"] != previous.environment()
                    or anchor["scope"] != scope or anchor["epochs"] != fitting.EPOCHS):
                raise ValueError("P141 source, environment or scope mismatch")
            reuse = sha(old / "plan.json")
        plan = dict(study=STUDY, scope=scope, root=str(root), output=str(output), queue=str(queue_home), cache=str(cache),
                    environment=environment(), source=source, models=fitting.GRID, jobs=JOBS,
                    epochs=fitting.EPOCHS, anchor=reuse, reserved_test_evaluated=False)
        plan = json.loads(json.dumps(plan))
        if output.exists():
            saved = load(output)
            if saved.get("anchor") is None:
                plan["anchor"] = None
            if plan != saved:
                raise ValueError("Source, queue or code changed since launch")
        else:
            with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
                stage = Path(tmp)
                json_write(stage / "plan.json", plan)
                (stage / "plan.sha256").write_text(sha(stage / "plan.json") + "\n")
                if model_root:
                    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
                else:
                    (stage / "fits").mkdir(mode=0o700)
                stage.rename(output)
        print(f"{len(rows):,} records · {len(source['corpora'])} streams · {output}", flush=True)
        return output, plan, rows


def grid(plan):
    return [name for name in fitting.GRID if not (plan["anchor"] and name == fitting.ANCHOR)]


def evaluate(records, job, plan, cache, device):
    arm, seed = JOBS[job]
    final = panels.split(records, arm)[1]
    data = panels.prepare(final)
    rows, cohorts, baseline, fits = {}, {}, {}, {}
    for corpus, panel in data.items():
        scores = _controls(panel)["both_counts"]
        baseline[corpus] = credit(scores, panel["validation"][1].numpy())
        rows[corpus] = [experiment.summary(panel, scores, "counts", "P140", baseline[corpus])]
        groups, counts = np.unique(panel["parents"], return_counts=True)
        cohorts[corpus] = dict(questions=panels.fingerprint(final[corpus]["validation"]),
                               parent_counts=counts.tolist(), parent_hash=panels.fingerprint(groups.tolist()),
                               train_gaps=len(panel["train"][1]), train_parents=panel["groups"],
                               vocabulary=len(panel["tokens"]))
    for name in grid(plan):
        model, fits[name] = fitting.acquire(cache, name, data, seed, device)
        for corpus, panel in data.items():
            probs = training.probabilities(model, corpus, panel["validation"][0], device)
            phase = "P141" if name == fitting.ANCHOR else "P148" if fitting.GRID[name]["width"] == 128 else "P149"
            rows[corpus].append(experiment.summary(panel, probs, name, phase, baseline[corpus]))
        del model
    return dict(arm=arm, seed=seed, rows=rows, cohorts=cohorts, final=fits, calibration={},
                expected_anchor=fitting.recipe(fitting.ANCHOR, data, seed, device), usage={key: {} for key in data},
                reserved_test_evaluated=False)


def result(output, job, plan, deep=False):
    folder = output / job
    digest = panels.fingerprint([sha(output / "plan.json"), job])
    if not workflow._verified(folder, REQUIRED, digest):
        return None
    data = json.loads((folder / "metrics.json").read_bytes())
    if (data["reserved_test_evaluated"] is not False or [data["arm"], data["seed"]] != JOBS[job]
            or set(data["final"]) != set(grid(plan)) or set(data["rows"]) != set(data["cohorts"])
            or not data["rows"]):
        raise ValueError("Incorrect scale comparison")
    if deep:
        cache = Path(plan["cache"])
        for name, info in data["final"].items():
            path, spec = cache / info["path"], info["recipe"]
            if (path.parent != cache or spec["config"] != fitting.GRID[name] or spec["method"] != name
                    or spec["seed"] != data["seed"] or spec["inputs"] != data["expected_anchor"]["inputs"]
                    or training.check(path, spec) != {k: v for k, v in info.items() if k != "path"}):
                raise ValueError("Incorrect scale fit")
    return data


def attach_anchor(data, anchor, old, deep):
    name = fitting.ANCHOR
    info = anchor["final"][name]
    folder = old / "fits" / info["path"]
    if (folder.parent != old / "fits" or info["recipe"] != data["expected_anchor"]
            or anchor["arm"] != data["arm"] or anchor["seed"] != data["seed"]
            or set(anchor["cohorts"]) != set(data["cohorts"])):
        raise ValueError("P141 anchor has a different training recipe")
    if deep and training.check(folder, info["recipe"]) != {k: v for k, v in info.items() if k != "path"}:
        raise ValueError("P141 anchor weights changed")
    for key, panel in data["cohorts"].items():
        source = anchor["cohorts"][key]
        methods = {r["method"]: r for r in anchor["rows"][key]}
        if (any(source[k] != v for k, v in panel.items()) or methods["counts"] != data["rows"][key][0]
                or methods[name]["phase"] != "P141"):
            raise ValueError("P141 anchor has different questions or controls")
        data["rows"][key].insert(1, methods[name])
    data["final"][name] = dict(info, path=str(folder))


def refresh(output, deep=False):
    with lock(output / ".report.lock"):
        plan = load(output)
        done = {job: d for job in JOBS if (d := result(output, job, plan, deep))}
        pending = []
        if plan["anchor"]:
            old = previous.location(Path(plan["root"]), plan["scope"])
            previous.load(old, plan["anchor"])
            for arm in ("selected", "full"):
                anchors = {job: previous.result(old, job) for job, d in done.items() if d["arm"] == arm}
                missing = [job for job, a in anchors.items() if a is None]
                if missing:
                    pending.extend(missing)
                else:
                    for job, anchor in anchors.items():
                        attach_anchor(done[job], anchor, old, deep)
        reporting.render(output, plan, done, pending)
        print(f"{len(done)}/{len(JOBS)} runs verified · {output / 'index.html'}", flush=True)
        if pending:
            print("P141 comparison pending. Refresh status after", ", ".join(pending))
        return done


def execute(output, job, expected):
    plan = load(output, expected)
    if job not in JOBS or plan["environment"] != environment():
        raise ValueError("Unrecognised job or changed code")
    worker = dict(device="cpu", torch=str(torch.__version__)) if plan["scope"] == "pilot" else gpuq.cuda_worker()
    torch.set_num_threads(1)
    with lock(output / f".{job}.lock"):
        if result(output, job, plan, deep=True) is None:
            records, source = previous.records(Path(plan["root"]), plan["scope"])
            if source != plan["source"] or source["rows_sha256"] != panels.fingerprint(records):
                raise ValueError("Source changed during study")
            metrics = evaluate(records, job, plan, Path(plan["cache"]), worker["device"])
            if plan != load(output, expected) or plan["environment"] != environment():
                raise ValueError("Study changed during fitting")
            with tempfile.TemporaryDirectory(dir=output) as tmp:
                stage = Path(tmp)
                json_write(stage / "metrics.json", metrics)
                workflow._publish(stage, output / job, REQUIRED, panels.fingerprint([expected, job]), worker)
    refresh(output)


def enqueue(queue, output):
    with lock(output / ".submit.lock"):
        plan = load(output)
        if plan["scope"] == "pilot" or str(queue.home) != plan["queue"] or plan["environment"] != environment():
            raise ValueError("Use the original queue and study environment")
        gpuq.check_lock(queue, Path(plan["root"]))
        digest = sha(output / "plan.json")
        done = refresh(output, deep=True)
        path = output / "jobs.json"
        tickets = json.loads(path.read_bytes()) if path.exists() else {}
        for name in JOBS:
            if name in done:
                continue
            prior = tickets.get(name)
            if prior:
                state = gpuq._state(queue, prior)
                if state in {"QUEUED", "RUNNING"}:
                    continue
                if state not in gpuq.FAILED:
                    if result(output, name, plan, deep=True) is not None:
                        continue
                    raise ValueError(f"Check {name} queue state {state} and missing results")
            attempt = prior["attempt"] + 1 if prior else 1
            key = f"pg150-{digest[:32]}-{name}-{attempt}"
            command = [sys.executable, "-B", "-u", "-m", __package__, "worker", "--output", str(output),
                       "--job", name, "--digest", digest]
            job = queue.submit("pictoglyph", command, cwd=ROOT, key=key, name=f"P148–P150 scale {name}",
                               target="0", priority=50, min_free_mib=4096)
            tickets[name] = dict(id=job, key=key, log=str(queue.logs / f"{job}.log"), attempt=attempt,
                                 earlier=prior["earlier"] + [prior["id"]] if prior else [])
            json_write(path, tickets)
        gpuq.status(queue, output)
