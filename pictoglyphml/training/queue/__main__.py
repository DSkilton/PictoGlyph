import argparse
import json
import sqlite3
from pathlib import Path
from .resource_manager import ResourceBusy
from .embedding_workload import EmbeddingWorkload, EMBEDDING, PRIORITY
from . import QueueConfiguration, SQLiteJobRepository, TrainingScheduler, TrainerRegistry, ReleaseValidator, GPUResourceManager, TrainingWorker

def main():
    defaults = QueueConfiguration.defaults()
    parser = argparse.ArgumentParser(description='Persistent, explicitly approved single-GPU research training queue')
    parser.add_argument('--root', type=Path, default=defaults.root)
    parser.add_argument('--repo', type=Path, default=defaults.repository)
    parser.add_argument('--additional-lock', type=Path, action='append', default=[])
    commands = parser.add_subparsers(dest='action', required=True)
    for name in ('seed', 'list'):
        commands.add_parser(name)
    for name in ('run-next', 'drain'):
        run = commands.add_parser(name)
        run.add_argument('--include-p1', action='store_true')
        if name == 'drain':
            run.add_argument('--max-jobs', type=int, default=12)
    embed = commands.add_parser('queue-embeddings')
    embed.add_argument('id')
    for name in ('data-root', 'inventory', 'recovered'):
        embed.add_argument('--' + name, type=Path, required=True)
    embed.add_argument('--reviewer', required=True)
    embed.add_argument('--minutes', type=int, default=15)
    embed.add_argument('--batch-size', type=int, default=16)
    embed.add_argument('--noncommercial-research', action='store_true')
    embed.add_argument('--confirm-local-inference', action='store_true', required=True)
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
        elif args.action == 'queue-embeddings':
            parameters = {'minutes': args.minutes, 'batch_size': args.batch_size}
            if not 5 <= args.minutes <= 30 or not 1 <= args.batch_size <= 32:
                raise ValueError('Use 5–30 minutes and batch size 1–32')
            existing = {row['id'] for row in repository.list()}
            if args.id not in existing:
                repository.add(args.id, 'Optional local SigLIP2 inference', 'P1 only: audited local images, no downloads, no training approval', PRIORITY, EMBEDDING, parameters=parameters)
            job = repository.get(args.id)
            if job.parameters != parameters:
                raise ValueError('Existing job parameters differ; use a new ID')
            approval = EmbeddingWorkload(config).approval(job, args.data_root, args.inventory, args.recovered, args.reviewer, args.noncommercial_research)
            repository.approve(job, approval)
            print('P1 embedding job ready; no GPU work started.')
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
            scheduler = TrainingScheduler(repository, registry, validator, GPUResourceManager(config), TrainingWorker(config))
            limit = args.max_jobs if args.action == 'drain' else 1
            if not 1 <= limit <= 100:
                raise ValueError('max-jobs must be between 1 and 100')
            for _ in range(limit):
                result = scheduler.run_next(include_p1=args.include_p1)
                print(json.dumps(result, indent=2))
                if result['status'] not in {'COMPLETED', 'EARLY_STOPPED'}:
                    return int(result['status'] in {'FAILED', 'INTERRUPTED', 'REVIEW_REQUIRED'})
                report = result.get('embedding_report', {})
                if report and report.get('records') == 0 and not any(job.trainer != EMBEDDING for job in repository.ready_jobs()):
                    break
    except (ValueError, OSError, sqlite3.Error, KeyError, TypeError, ResourceBusy) as exc:
        parser.exit(1, f'Queue error: {exc}\n')
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
