"""Queue the original and full-library PictoGlyph comparisons from one WSL checkout."""
import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from pictoglyphml.experiments.pg_context_learning import queueing as gpuq
from pictoglyphml.experiments.pg_context_learning.study import ROOT, check_mount, read_plan
from pictoglyphml.experiments.pg_extended_research.common import json_write, sha
from pictoglyphml.experiments.pg_image_library import workflow as original
from pictoglyphml.experiments.pg_full_library import scope
from tools import image_catalogue, image_plans

MODULES = {"115": "pg_unified", "123": "pg_image_library", "131": "pg_full_library"}
PREFIX = "pictoglyphml.experiments."
CONTROL = "image-queue-p116-p131"
STUDY = "image-batch-v1"


def cli(phase, *args, cpu=False):
    env = os.environ.copy()
    if cpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    if phase == "tests":
        command = ["unittest", "discover", "-s", str(ROOT / "pictoglyphml/experiments" / MODULES[args[0]] / "tests"), "-v"]
    else:
        command = [PREFIX + MODULES[phase], *map(str, args)]
    subprocess.run([sys.executable, "-B", "-u", "-m", *command], check=True, cwd=ROOT, env=env)


def candidates(queue, phase):
    module = PREFIX + MODULES[phase]
    paths = set()
    for job in queue.jobs(history=0):
        cmd = job["command"]
        matches = module in cmd or (phase == "131" and "tools.image_worker" in cmd)
        if job["project"] == "pictoglyph" and matches and "worker" in cmd and "--output" in cmd:
            paths.add(Path(cmd[cmd.index("--output") + 1]))
    return paths


def choose(base, queue, phase, default, inputs):
    active = candidates(queue, phase)
    env = os.getenv("OUT" + phase)
    if len(active) > 1:
        raise ValueError(f"Several P{phase} runs are active. Wait for them before creating another batch")
    selected = Path(env).absolute() if env else next(iter(active), default)
    if not selected.exists() and not selected.is_symlink():
        original._check_paths(base.parent, selected, None)
        saved = next(iter(active), None) or image_plans.find_saved(base, phase, *inputs)
        if saved is not None:
            print(f"P{phase} · reusing existing plan {saved}")
            selected = saved
    if selected == base / CONTROL or (selected.exists() and not (selected / "plan.sha256").is_file()):
        raise ValueError(f"Expected an original plan or a fresh output for P{phase} at {selected}")
    if active and selected not in active:
        raise ValueError(f"An active P{phase} job uses {next(iter(active))}. Check OUT{phase}")
    original._check_paths(base.parent, selected, None)
    return selected


def paths(base, queue, include115):
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    def env(key, default):
        return Path(os.environ.get(key) or default).absolute()
    library = env("LIBRARY", base / "library-preparation-20261223-191658")
    graph = env("KNOWLEDGE", base / "knowledge-20261228-144038")
    previous = env("OUT114", base / "p107-p114-20261228-163257")
    explicit_scope = Path(os.environ["SCOPE131"]).absolute() if os.getenv("SCOPE131") else None
    inputs = (library, graph, previous, explicit_scope)
    early = choose(base, queue, "123", base / ("p116-p123-" + stamp), inputs)
    late = choose(base, queue, "131", base / ("p124-p131-" + stamp), inputs)
    review = explicit_scope or Path(str(late) + "-scope.csv")
    if late.exists() and not explicit_scope:
        decisions = read_plan(late).get("decisions")
        review = Path(decisions) if decisions else None
    record = dict(study=STUDY, root=base.parent, library=library, graph=graph, scope=review, queue=queue.home,
                  out123=early, out131=late, audit=env("AUDIT123", str(early) + "-audit"))
    if include115:
        record.update(out115=choose(base, queue, "115", base / ("p115-" + stamp), inputs), previous=previous)
    return json.loads(json.dumps(record, default=str))


def check_record(record, base, queue):
    if record["study"] != STUDY or record["root"] != str(base.parent) or record["queue"] != str(queue.home):
        raise ValueError("Unexpected saved research root or GPU queue")
    outputs = [Path(record[k]) for k in ("audit", "out115", "out123", "out131") if k in record]
    if len(outputs) != len(set(outputs)) or base / CONTROL in outputs:
        raise ValueError("Each study and audit requires its own directory")
    for output in outputs:
        original._check_paths(base.parent, output, None)
    if Path(record["library"]) in outputs or Path(record["graph"]) in outputs:
        raise ValueError("Inputs and results must use separate directories")
    original._library(base.parent, Path(record["library"]))
    if record["scope"]:
        path = Path(record["scope"])
        if path.resolve() != path or path.is_relative_to(ROOT) or path in outputs:
            raise ValueError("Choose an independent private scope file outside the repository")


def get_record(base, queue, args):
    path = base / CONTROL / "batch.json"
    if path.exists():
        record = json.loads(original._file(path).read_bytes())
        check_record(record, base, queue)
        if args.with_p115 and "out115" not in record:
            raise ValueError("This saved batch excludes P115. Run P115 separately if required")
        if args.action != "status":
            for key, variable in (("scope","SCOPE131"), ("library","LIBRARY"), ("graph","KNOWLEDGE"), ("previous","OUT114"),
                                  ("out123","OUT123"), ("out131","OUT131"), ("audit","AUDIT123"), ("out115","OUT115")):
                if key in record and os.getenv(variable) and str(Path(os.environ[variable]).absolute()) != record[key]:
                    if key.startswith("out") and not Path(os.environ[variable]).exists():
                        print(f"Ignoring new {variable} timestamp. Reusing {record[key]}")
                        continue
                    raise ValueError(f"Saved {key} differs from {variable}. Unset {variable} to reuse {record[key]}")
            if record["scope"]:
                original._file(Path(record["scope"]))
        return record
    if args.action == "status":
        raise ValueError("No saved batch. Use prepare or run first")
    record = paths(base, queue, args.with_p115)
    check_record(record, base, queue)
    if record["scope"]:
        review = Path(record["scope"])
        if not review.exists():
            if Path(record["out131"]).exists():
                raise ValueError("Restore the original scope CSV before resuming")
            scope.template(Path(record["library"]), review)
        scope.review(Path(record["library"]), review)
    json_write(path, record)
    return record


def describe(record):
    for key in ("out115", "out123", "out131", "audit", "scope"):
        if record.get(key):
            print(f"{key.upper():9} {record[key]}")


def submit_full(record, queue, out):
    from pictoglyphml.experiments.pg_full_library import workflow as full
    from tools.image_worker import BatchQueue
    prior = Path(record["out123"])
    if not (prior / "plan.sha256").is_file():
        raise ValueError("P123 has no saved plan. Fix its preparation before submitting the library comparisons")
    original.load_plan(prior)
    resume = out.exists()
    plan = full.prepare(Path(record["root"]), out, library=Path(record["library"]), local_academic=True,
                        decisions=Path(record["scope"]) if record["scope"] else None, passes=1, epochs=24, resume=resume)
    full.enqueue(BatchQueue(queue, prior), out, plan, resume)


def submit(record, queue, phase):
    out = Path(record["out" + phase])
    active = candidates(queue, phase)
    if active - {out}:
        raise ValueError(f"P{phase} already running from a different output. Check gpuq status")
    command = ["submit", "--output", out]
    if phase == "115":
        command += ["--previous", record["previous"]]
    elif phase == "123":
        command += ["--library", record["library"], "--graph", record["graph"], "--sequences",
                    "--resnet18", "--panel", "all", "--epochs", "24"]
    if out.exists():
        plan = read_plan(out)
        if plan.get("device") != "cuda" or plan["root"] != record["root"]:
            raise ValueError(f"Unexpected development plan at {out}")
        if phase == "123" and (not plan.get("sequence") or not plan.get("resnet18") or plan.get("requested") != ["auto"]):
            raise ValueError(f"P123 at {out} has different models or sources. Preserve it and use a fresh output")
        command += ["--resume"]
    elif active:
        raise ValueError(f"Restore the active P{phase} plan")
    if phase == "131":
        return submit_full(record, queue, out)
    cli(phase, *command)


def audit(record):
    directory, library = Path(record["audit"]), Path(record["library"])
    if directory.exists() or directory.is_symlink():
        if not original._verified(directory, original.AUDIT, sha(library / "configuration.json")):
            raise ValueError("Invalid inventory receipt")
        if not json.loads((directory / "intake.json").read_bytes())["recovery_enabled"]:
            raise ValueError("The saved audit did not include the recovery check")
        print("Using verified inventory and vector audit")
        return
    cli("123", "audit", "--library", library, "--output", directory, cpu=True)


def process(record, queue, state):
    failures = []
    def step(label, work):
        print(f"\n===== {label} =====", flush=True)
        json_write(state, dict(current=label, errors=failures))
        try:
            work()
        except Exception as exc:
            traceback.print_exc()
            failures.append(f"{label} · {exc}")
            return False
        return True

    original_ok = False
    for phase in ("115", "123", "131"):
        if "out" + phase not in record:
            continue
        if phase == "131" and not original_ok:
            print("P131 deferred until P123 can supply verified controls")
            continue
        if step(f"P{phase} tests", lambda: cli("tests", phase, cpu=True)):
            submitted = step(f"P{phase} preparation and submission", lambda: submit(record, queue, phase))
            if phase == "123":
                original_ok = submitted
    step("P116–P119 inventory and vector audit", lambda: audit(record))
    step("Verified models", lambda: image_catalogue.refresh(record, state.parent))
    result = "Check failed stages" if failures else "Submission and audit finished. Check GPU jobs for training progress"
    json_write(state, dict(current=result, errors=failures))
    print(result)
    return int(bool(failures))


def status(record, queue, state):
    if state.is_file():
        saved = json.loads(original._file(state).read_bytes())
        print("Last launcher step · " + saved["current"])
        for error in saved["errors"]:
            print("ERROR · " + error)
    errors = 0
    for phase in ("115", "123", "131"):
        if "out" + phase not in record:
            continue
        out = Path(record["out" + phase])
        if not (out / "plan.sha256").is_file():
            print(f"P{phase} · no plan yet")
            continue
        try:
            cli(phase, "status", "--output", out, cpu=True)
        except subprocess.CalledProcessError:
            errors += 1
        report = out / ("index.html" if phase == "131" else "result/index.html")
        if report.is_file():
            print(report)
            if Path("/usr/bin/wslpath").is_file():
                subprocess.run(["/usr/bin/wslpath", "-w", str(report)], check=False)
    print("CPU inventory report ·", Path(record["audit"]) / "inventory.csv")
    image_catalogue.refresh(record, state.parent)
    return int(bool(errors))


def follow(record, queue, control, interval=30):
    previous = None
    while True:
        active = {}
        for phase in MODULES:
            if "out" + phase in record:
                path = Path(record["out" + phase]) / "jobs.json"
                if path.is_file():
                    for name, job in json.loads(original._file(path).read_bytes()).items():
                        active[name] = gpuq._state(queue, job)
        if active != previous:
            print(" · ".join(f"{name} {state}" for name, state in active.items()), flush=True)
            image_catalogue.refresh(record, control)
            previous = active
        if not ({"RUNNING", "QUEUED"} & set(active.values())):
            return int(bool(gpuq.FAILED & set(active.values())))
        time.sleep(interval)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run", "status"])
    parser.add_argument("--with-p115", action="store_true", help="Also submit the earlier joint ten-stream model")
    parser.add_argument("--follow", action="store_true", help="Keep the model catalogue updated until queued jobs finish")
    parser.add_argument("--local-academic", action="store_true", help="Confirm permission for private training and scoring on included sources")
    args = parser.parse_args()
    if args.action == "run" and not args.local_academic:
        parser.error("Confirm the use of eligible sources with --local-academic")
    os.umask(0o077)
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    root = Path(os.environ.get("PICTOGLYPH_RESEARCH_ROOT", "/srv/research/PictoGlyph/research")).resolve()
    directory = Path(os.environ.get("GPUQ", "/mnt/e/ml/projects/gpu-queue")).resolve()
    check_mount(root)
    base = root / "post-submission"
    control = base / CONTROL
    original._check_paths(root, control, None)
    queue = gpuq.connect(directory)
    if args.action == "status":
        record = get_record(base, queue, args)
        describe(record)
        return status(record, queue, control / "launcher.json")
    control.mkdir(exist_ok=True, mode=0o700)
    if (control / ".launch.lock").is_symlink():
        raise ValueError("Refusing a linked launcher lock")
    with (control / ".launch.lock").open("a") as guard:
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Already preparing this batch. Use status to see progress.")
            return 0
        gpuq.check_lock(queue, root)
        record = get_record(base, queue, args)
        describe(record)
        if record["scope"]:
            review = Path(record["scope"])
            scope.review(Path(record["library"]), review)
            if args.action == "prepare":
                print(review.read_text(encoding="utf-8-sig"))
        if args.action == "prepare":
            print("Prepared paths only. No training submitted.")
            return 0
        import torch
        if not torch.version.cuda:
            parser.error("Activate your CUDA-enabled pictoglyph environment")
        gpuq.online(queue, directory, root)
        result = process(record, queue, control / "launcher.json")
    if args.follow:
        result |= follow(record, queue, control)
    return result


if __name__ == "__main__":
    sys.exit(main())
