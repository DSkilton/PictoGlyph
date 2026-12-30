"""Recover one existing ResNet result before starting the paired core experiments."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from pictoglyphml.experiments.pg_resnet_research import panels, study
from tools import p151_stages, resnet_resume as resume


def probe(directory, home):
    command = [sys.executable, "-B", str(directory), "--home", str(home), "guard", "--probe", "--limit", "1", "--json"]
    for attempt in range(2):
        result = json.loads(subprocess.check_output(command, timeout=60))
        policy, health = result["policy"], result["health"]
        if policy["hold"] or health["hold"] or health["cooldown_seconds"]:
            raise RuntimeError("GPU safety hold. Check the guard before retrying.")
        if result["probe_error"]:
            raise RuntimeError(result["probe_error"])
        if not health["host_unavailable"] and not policy["host_unavailable"] and health["samples"]:
            sample = health["samples"][0]
            if (sample.get("host_available_mib") is not None and sample.get("host_commit_free_mib") is not None
                    and sample.get("free_mib") is not None and abs(time.time() - sample["at"]) < 60):
                print(f"GPU free {sample['free_mib']:,} MiB · Windows free {sample['host_available_mib']:,} MiB", flush=True)
                return
        if not attempt:
            print("Waiting for a fresh Windows and GPU reading", flush=True)
            time.sleep(3)
    raise RuntimeError("Missing live Windows or GPU readings. Check GPU Queue health.")


def ready(root, directory, queue, output):
    if queue.settings()["paused"]:
        raise RuntimeError("GPU queue paused. No changes made to its policy.")
    study.gpuq.check_lock(queue, root)
    active = queue.jobs(history=0)
    if active:
        allowed = set()
        for path in (output, p151_stages.experts.location(root, "core"), p151_stages.scaling.location(root, "core")):
            if (path / "jobs.json").is_file():
                for item in panels.read(path / "jobs.json").values():
                    if item["key"].startswith(("pg139-eval-", "pg147-", "pg150-")):
                        allowed.add((item["id"], item["key"]))
        if any(j["project"] != "pictoglyph" or (j["id"], j["request_key"]) not in allowed for j in active):
            raise RuntimeError("The queue already has other work. Leave it running and retry when idle.")
    probe(directory, queue.home)
    command = [sys.executable, "-B", "-m", "gpuq.session", "--home", str(queue.home)]
    subprocess.run([*command, "ensure", "--mount", "/srv/research"], cwd=directory, check=True)
    if not active:
        subprocess.run([*command, "verify", "--target", "0", "--timeout", "120"], cwd=directory, check=True)
    else:
        print("Reconnecting to existing PictoGlyph tickets", flush=True)


def recover(queue, directory, output, failed):
    ticket = resume.submit(queue, output, failed)
    if ticket:
        print(f"Recovery job {ticket['id']} · {ticket['log']}", flush=True)
        command = [sys.executable, "-B", str(directory), "--home", str(queue.home), "wait", str(ticket["id"])]
        if subprocess.run(command).returncode or study.gpuq._state(queue, ticket) != "SUCCEEDED":
            raise RuntimeError(f"Recovery incomplete. Inspect {ticket['log']}")
    plan = resume.check_plan(output)
    binding = study.binding(output, deep=True)
    results = study.refresh(output, plan, binding, deep=True)
    if len(results) != 22 or set(results) != set(plan["jobs"]):
        raise RuntimeError("Expected all 22 ResNet results before P140")
    if ticket or "recovery" in results[resume.NAME]:
        proof = results[resume.NAME]["recovery"]
        if (proof["original_job"] != failed or proof["validation_batch"] != resume.BATCH or proof["epoch"] != 24
                or proof["backbone_updates"] != 0 or proof["binding"] != binding
                or proof["checkpoint_sha256"] != resume.checkpoint(output, plan)[1]):
            raise RuntimeError("The recovery receipt does not match the original checkpoint")
    print("22/22 results verified · ready for P140–P151", flush=True)


def run(root, directory, failed):
    output, previous, source, home = study.locations(root)
    queue = study.gpuq.connect(directory)
    if str(queue.home) != home:
        raise ValueError("Use the original GPUQ_HOME for the ResNet study")
    with (output.parent / ".through-p151.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Already running. Follow the first launcher log.") from None
        plan = resume.check_plan(output)
        if (plan["root"], plan["previous"], plan["source"]) != tuple(map(str, (root, previous, source))):
            raise ValueError("Unexpected original research paths")
        if not (output / resume.NAME).exists():
            resume.checkpoint(output, plan)
        ready(root, directory, queue, output)
        recover(queue, directory, output, failed)
        p151_stages.run_stages(root, queue)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("failed", type=int)
    args = parser.parse_args()
    os.umask(0o077)
    run(Path(os.environ["PICTOGLYPH_RESEARCH_ROOT"]), Path(os.environ["GPUQ"]), args.failed)
