import argparse
import json
import sqlite3
from pathlib import Path
from .resource_manager import ResourceBusy
from . import QueueConfiguration, SQLiteJobRepository, TrainingScheduler, TrainerRegistry, ReleaseValidator, GPUResourceManager, TrainingWorker

def main():
    defaults = QueueConfiguration.defaults()
    parser = argparse.ArgumentParser(description='Persistent, explicitly approved single-GPU research training queue')
    parser.add_argument('--root', type=Path, default=defaults.root)
    parser.add_argument('--repo', type=Path, default=defaults.repository)
    parser.add_argument('--additional-lock', type=Path, action='append', default=[])
    commands = parser.add_subparsers(dest='action', required=True)
    for name in ('seed', 'list', 'run-next'):
        commands.add_parser(name)
    show = commands.add_parser('show')
    show.add_argument('id')
    add = commands.add_parser('add')
    add.add_argument('id')
    add.add_argument('--title', required=True)
    add.add_argument('--instruction', required=True)
    add.add_argument('--priority', type=int, default=100)
    add.add_argument('--trainer', choices=['visual', 'specialist'])
    add.add_argument('--depends-on', action='append', default=[])
    add.add_argument('--parameters', default='{}', help='JSON object of trainer parameters')
    for name in ('cancel', 'reset-approval'):
        action = commands.add_parser(name)
        action.add_argument('id')
        action.add_argument('--reason', required=True)
    recover = commands.add_parser('mark-interrupted')
    recover.add_argument('id')
    recover.add_argument('--reason', required=True)
    recover.add_argument('--confirm-process-stopped', action='store_true', required=True)
    approve = commands.add_parser('approve')
    approve.add_argument('id')
    for name in ('manifest', 'image-root', 'audit'):
        approve.add_argument('--' + name, required=True, type=Path)
    approve.add_argument('--sha256', required=True)
    approve.add_argument('--reviewer', required=True)
    approve.add_argument('--confirm-reviewed', action='store_true', required=True)
    args = parser.parse_args()
    try:
        config = QueueConfiguration(args.root, args.repo, tuple(args.additional_lock))
        repository = SQLiteJobRepository(config)
        registry = TrainerRegistry(config)
        validator = ReleaseValidator(config, registry)
        if args.action == 'seed':
            print(f'Added {repository.seed()} planned jobs. No training started. Queue: {repository.db}')
        elif args.action == 'list':
            for row in repository.list():
                print(f'{row["priority"]:3} {row["status"]:14} {row["id"]:28} {row["title"]}')
        elif args.action == 'show':
            print(json.dumps(repository.show(args.id), indent=2, ensure_ascii=False))
        elif args.action == 'add':
            parameters = json.loads(args.parameters)
            registry.validate_parameters(args.trainer, parameters)
            repository.add(args.id, args.title, args.instruction, args.priority, args.trainer, args.depends_on, parameters)
            print('Instruction logged; planned only.')
        elif args.action == 'cancel':
            repository.cancel(args.id, args.reason)
        elif args.action == 'reset-approval':
            repository.reset_approval(args.id, args.reason)
        elif args.action == 'mark-interrupted':
            from .models import JobStatus
            if not args.reason.strip():
                raise ValueError('Reason required')
            with GPUResourceManager(config).acquire():
                repository.finish(args.id, JobStatus.INTERRUPTED, {'reason': args.reason, 'operator_confirmed_process_stopped': True})
        elif args.action == 'approve':
            job = repository.get(args.id)
            approval = validator.approval(job, args.manifest, args.image_root, args.sha256, args.audit, args.reviewer)
            repository.approve(job, approval)
            print(json.dumps(approval, indent=2))
        else:
            result = TrainingScheduler(repository, registry, validator, GPUResourceManager(config), TrainingWorker(config)).run_next()
            print(json.dumps(result, indent=2))
            return int(result['status'] in {'FAILED', 'INTERRUPTED', 'REVIEW_REQUIRED'})
    except (ValueError, OSError, sqlite3.Error, KeyError, TypeError, ResourceBusy) as exc:
        parser.exit(1, f'Queue error: {exc}\n')
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
