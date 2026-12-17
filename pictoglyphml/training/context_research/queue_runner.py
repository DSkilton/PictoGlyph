from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from ..queue import QueueConfiguration, SQLiteJobRepository, ReleaseValidator, GPUResourceManager, TrainingWorker, TrainingScheduler
from ..queue.models import SUCCESS
from ..queue.integrity import digest
from ..extended import queue_runner as previous
from ..extended.data import load_context, read_csv
from .encoding import ChronologyEncoder, ENCODINGS

TRAINER = 'chronology-visual'
MODULE = 'pictoglyphml.training.context_research.train'
SPECS = (
    ('hiragana-year-metadata-v1', 144, 'year', 'metadata'),
    ('hiragana-year-fusion-v1', 145, 'year', 'fusion'),
    ('hiragana-range-metadata-v1', 146, 'range', 'metadata'),
    ('hiragana-range-fusion-v1', 147, 'range', 'fusion'),
    ('hiragana-range-shuffled-v1', 148, 'range', 'shuffled'),
    ('hiragana-range-missing-v1', 149, 'range', 'missing'),
)
DEPENDENCIES = tuple(s[0] for s in (*previous.SPECS, *previous.OPTIONAL[:4]))


class ChronologyRegistry(previous.ExtendedRegistry):
    modules = dict(previous.ExtendedRegistry.modules, **{TRAINER: MODULE})

    def snapshot(self, trainer):
        if trainer != TRAINER:
            return super().snapshot(trainer)
        result = super().snapshot(previous.TRAINER)
        for path in sorted(Path(__file__).parent.glob('*.py')):
            result[str(path.relative_to(self.configuration.repository))] = digest(path)
        return result

    def validate_parameters(self, trainer, parameters):
        if trainer != TRAINER:
            return super().validate_parameters(trainer, parameters)
        if parameters.get('encoding') not in ENCODINGS or parameters.get('mode') not in {'metadata', 'fusion', 'shuffled', 'missing'}:
            raise ValueError('Invalid chronology experiment')
        super().validate_parameters(previous.TRAINER, {k:v for k,v in parameters.items() if k != 'encoding'})


def register(config, repo, registry, context):
    manifest, *_ = previous.parent_evidence(config, repo, 'hiragana')
    rows = read_csv(manifest)
    reviewed = load_context(context, rows)
    train = [r for r in rows if r['partition'] == 'train']
    val = [r for r in rows if r['partition'] == 'validation']
    fit = ChronologyEncoder(train, val, reviewed, 'range').fit
    print(json.dumps(fit, ensure_ascii=False), flush=True)
    sha = digest(context)
    for identifier, priority, encoding, mode in SPECS:
        parameters = dict(previous.COMMON, encoding=encoding, mode=mode, context=str(context), context_sha256=sha)
        registry.validate_parameters(TRAINER, parameters)
        if identifier not in {r['id'] for r in repo.list()}:
            repo.add(identifier, identifier.replace('-', ' ').title(), 'Reviewed catalogue chronology; controlled development experiment', priority, TRAINER, DEPENDENCIES, parameters)
            print('PLANNED:', identifier, flush=True)
        else:
            job = repo.get(identifier)
            if (job.parameters, job.dependencies, job.trainer, job.priority) != (parameters, DEPENDENCIES, TRAINER, priority):
                raise ValueError(f'Existing experiment differs: {identifier}')
            print('KEEP:', identifier, job.status, flush=True)
    return [(i, p, 'hiragana', m) for i, p, _, m in SPECS]


def main():
    parser = argparse.ArgumentParser(description='Chronology extensions for the existing training queue')
    parser.add_argument('action', choices=('register', 'run'))
    parser.add_argument('--context', type=Path, required=True)
    parser.add_argument('--confirm-reviewed', action='store_true')
    parser.add_argument('--wait-hours', type=int, default=48)
    args = parser.parse_args()
    if args.action == 'run' and not args.confirm_reviewed:
        parser.error('run requires explicit confirmation of reviewed release and context')
    previous.mount_guard()
    config = QueueConfiguration(previous.ROOT, QueueConfiguration.defaults().repository, (previous.OLD_LOCK,))
    if not config.database.is_file():
        raise ValueError('Existing queue missing')
    repo, registry = SQLiteJobRepository(config), ChronologyRegistry(config)
    context = args.context.resolve(strict=True)
    existing = previous.registration(config, repo, registry, context=context)
    specs = register(config, repo, registry, context)
    if args.action == 'register':
        return 0
    previous.wait_gate(repo, args.wait_hours * 3600)
    for identifier, *_ in existing + specs:
        if repo.get(identifier).status in {'FAILED', 'INTERRUPTED', 'CANCELLED'}:
            raise ValueError(f'Inspect unsuccessful experiment: {identifier}')
    previous.approve(config, repo, registry, existing + specs)
    scheduler = TrainingScheduler(repo, registry, ReleaseValidator(config, registry), GPUResourceManager(config), TrainingWorker(config))
    while True:
        previous.mount_guard()
        result = scheduler.run_next()
        print(json.dumps(result, indent=2), flush=True)
        if result['status'] == 'GPU_LOCK_BUSY':
            time.sleep(30)
            continue
        if result['status'] == 'NO_READY_JOB':
            unfinished = [i for i, *_ in specs if repo.get(i).status not in SUCCESS]
            if unfinished:
                raise ValueError(f'Chronology jobs did not finish: {unfinished}')
            return 0
        if result['status'] not in SUCCESS:
            return 1


if __name__ == '__main__':
    raise SystemExit(main())
