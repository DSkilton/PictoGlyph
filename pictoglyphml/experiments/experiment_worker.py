from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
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


def execute(queue, job, lock_fd):
    directory = Path(job['directory'])
    process = None
    try:
        directory.mkdir(mode=0o700, parents=True, exist_ok=False)
        command = build_command(job)
        with (directory / 'job.json').open('x', encoding='utf-8') as stream:
            json.dump({**job, 'command': command}, stream, indent=2)
        with (directory / 'run.log').open('x', encoding='utf-8') as log:
            log.write(f'{now()} Starting {job["kind"]}\n')
            log.flush()
            try:
                verify(job)
                process = subprocess.Popen(command, cwd=REPOSITORY, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True, pass_fds=(lock_fd,))
                code = process.wait()
                if code == 0 and job['kind'] not in ('smoke', 'visualise-results'):
                    log.write(f'\n{now()} Numerical analysis completed; generating figures\n')
                    log.flush()
                    visual_command = [job['spec']['python'], '-B', '-u', '-m', 'pictoglyphml.experiments.experiment_visualisation', '--source', str(directory / 'results'), '--output', str(directory / 'visualisations')]
                    process = subprocess.Popen(visual_command, cwd=REPOSITORY, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True, pass_fds=(lock_fd,))
                    code = process.wait()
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
        raise
    except Exception as exc:
        if process is not None and process.poll() is None:
            stop_process(process)
        queue.finish(job['id'], 'FAILED', process.returncode if process else None, f'{type(exc).__name__}: {exc}')
    return queue.get(job['id'])


def run(queue, once=False, watch=False, poll_seconds=3):
    with worker_lock(queue.state) as lock_fd:
        recovered = queue.recover_interrupted()
        if recovered:
            print(f'Marked {recovered} unfinished job(s) INTERRUPTED', flush=True)
        while True:
            job = queue.claim()
            if job is None:
                if not watch:
                    return
                time.sleep(poll_seconds)
                continue
            print(f'{job["id"]} RUNNING {job["kind"]}', flush=True)
            result = execute(queue, job, lock_fd)
            print(f'{result["id"]} {result["status"]} {result["directory"]}', flush=True)
            if once:
                return


def interrupted(signum, frame):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description='Sequential local CPU experiment worker (WSL/Linux)')
    parser.add_argument('--state', type=Path, default=DEFAULT_STATE)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--once', action='store_true')
    mode.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, interrupted)
    try:
        run(ExperimentQueue(args.state), once=args.once, watch=args.watch)
    except KeyboardInterrupt:
        print('Worker stopped', flush=True)
        return 130
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f'{exc}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
