"""Run independent experiment subprocesses with one queue supervisor."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from pictoglyphml.experiments.experiment_registry import AUTO_RENDER, resources
from pictoglyphml.experiments.experiment_scheduler import ResourceBudget
from pictoglyphml.experiments.experiment_monitor import ProcessMonitor
from contextlib import contextmanager
from pathlib import Path

from pictoglyphml.experiments.experiment_queue import DEFAULT_STATE, REPOSITORY, ExperimentQueue, build_command, code_hashes, input_hashes, git_revision, now


@contextmanager
def worker_lock(state):
    with (state / 'worker.lock').open('a+b') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Another worker or surviving job holds this queue lock') from exc
        yield stream.fileno()


def verify(job):
    spec = job['spec']
    if spec['version'] != 1 or Path(spec['repository']).resolve() != REPOSITORY or spec['python'] != sys.executable or spec['resource'] != 'CPU':
        raise ValueError('Job environment or specification changed')
    if spec['code_hashes'] != code_hashes(REPOSITORY, job['kind']):
        raise ValueError('Registered experiment code changed since submission')
    if spec['input_summary_hashes'] != input_hashes(spec['inputs']):
        raise ValueError('Input summary changed since submission')
    if spec['git_revision'] != git_revision(REPOSITORY):
        raise ValueError('Git revision changed since submission')


def stop_process(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def wait_process(process, stop, monitor, stage):
    """Wait for a child, sampling resources and respecting shutdown."""
    while True:
        if stop.is_set():
            raise KeyboardInterrupt
        try:
            monitor.sample(process, stage)
        except OSError:
            pass
        try:
            return process.wait(timeout=.2)
        except subprocess.TimeoutExpired:
            continue


def execute(queue, job, lock_fd, stop=None):
    """Execute a registered job and preserve logs even if it fails."""
    stop = stop or threading.Event()
    directory = Path(job['directory'])
    process = None
    try:
        directory.mkdir(mode=0o700, parents=True, exist_ok=False)
        command = build_command(job)
        monitor = ProcessMonitor(directory)
        threads = str(resources(job['kind'])[0])
        env = {**os.environ, **{name: threads for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS')}}
        with (directory / 'job.json').open('x', encoding='utf-8') as stream:
            json.dump({**job, 'command': command}, stream, indent=2)
        with (directory / 'run.log').open('x', encoding='utf-8') as log:
            log.write(f'{now()} Starting {job["kind"]}\n')
            log.flush()
            try:
                verify(job)
                process = subprocess.Popen(command, cwd=REPOSITORY, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True, pass_fds=(lock_fd,), env=env)
                code = wait_process(process, stop, monitor, "analysis")
                if code == 0 and job['kind'] in AUTO_RENDER:
                    log.write(f'\n{now()} Numerical analysis completed; generating figures\n')
                    log.flush()
                    visual_command = [job['spec']['python'], '-B', '-u', '-m', 'pictoglyphml.experiments.experiment_visualisation', '--source', str(directory / 'results'), '--output', str(directory / 'visualisations')]
                    process = subprocess.Popen(visual_command, cwd=REPOSITORY, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True, pass_fds=(lock_fd,), env=env)
                    code = wait_process(process, stop, monitor, "visualisation")
                    if code != 0:
                        log.write('Numerical results preserved; visualisation failed. Retry with visualise-results.\n')
                log.write(f'\n{now()} Exit code: {code}\n')
            except Exception as exc:
                log.write(f'\n{now()} {type(exc).__name__}: {exc}\n')
                raise
        queue.finish(job['id'], 'SUCCEEDED' if code == 0 else 'FAILED', code, None if code == 0 else 'Experiment returned non-zero exit status')
    except KeyboardInterrupt:
        if process is not None:
            stop_process(process)
        queue.finish(job['id'], 'INTERRUPTED', process.returncode if process else None, 'Worker interrupted; inspect logs before resubmitting')
    except Exception as exc:
        if process is not None and process.poll() is None:
            stop_process(process)
        queue.finish(job['id'], 'FAILED', process.returncode if process else None, f'{type(exc).__name__}: {exc}')
    return queue.get(job['id'])


def run(queue, once=False, watch=False, poll_seconds=3, workers=1, cpu_budget=None, ram_budget_gb=8):
    """Schedule independent subprocesses under a single exclusive queue lock."""
    budget = ResourceBudget(workers, cpu_budget if cpu_budget is not None else (os.cpu_count() or 1), int(ram_budget_gb * 1024))
    stop = threading.Event()
    with worker_lock(queue.state) as lock_fd:
        recovered = queue.recover_interrupted()
        if recovered:
            print(f'Marked {recovered} unfinished job(s) INTERRUPTED', flush=True)
        active = {}
        submitted = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            try:
                while True:
                    for future in list(active):
                        if future.done():
                            active.pop(future)
                            result = future.result()
                            print(f'{result["id"]} {result["status"]} {result["directory"]}', flush=True)
                    while len(active) < workers and not (once and submitted):
                        candidate = next((job for job in queue.list() if job['status'] == 'QUEUED'), None)
                        if candidate is None:
                            break
                        if not budget.fits(candidate['kind'], []):
                            raise ValueError(f'Job {candidate["id"]} exceeds resource budget; it remains queued')
                        if not budget.fits(candidate['kind'], list(active.values())):
                            break
                        job = queue.claim(candidate['id'])
                        if job is None:
                            continue
                        print(f'{job["id"]} RUNNING {job["kind"]}', flush=True)
                        active[pool.submit(execute, queue, job, lock_fd, stop)] = job['kind']
                        submitted += 1
                    if active:
                        wait(active, timeout=.2, return_when=FIRST_COMPLETED)
                    elif once or not watch:
                        return
                    else:
                        time.sleep(poll_seconds)
            except BaseException:
                stop.set()
                raise


def interrupted(signum, frame):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description='Parallel local CPU experiment worker (WSL/Linux)')
    parser.add_argument('--state', type=Path, default=DEFAULT_STATE)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--once', action='store_true')
    mode.add_argument('--watch', action='store_true')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--cpu-budget', type=int)
    parser.add_argument('--ram-budget-gb', type=float, default=8)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, interrupted)
    try:
        run(ExperimentQueue(args.state), once=args.once, watch=args.watch, workers=args.workers, cpu_budget=args.cpu_budget, ram_budget_gb=args.ram_budget_gb)
    except KeyboardInterrupt:
        print('Worker stopped', flush=True)
        return 130
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f'{exc}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
