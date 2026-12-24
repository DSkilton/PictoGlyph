"""Check historical evidence or record one development decision offline."""

import argparse
from pathlib import Path

from .decision import build_decision
from .example import create_run
from .files import encode, read, sha256, write_bundle
from .observations import load_comparison


def example_policy(run):
    return {
        'decisionId': 'synthetic-decision-17', 'experimentId': 'synthetic-observations',
        'runId': 'synthetic-run-17', 'actorId': 'example-pipeline', 'seed': 17,
        'environmentSha256': sha256(b'synthetic-environment'), 'wallTimeMillis': 12000,
        'sourceId': 'synthetic-source', 'licence': 'SYNTHETIC', 'claimKind': 'SIMULATION',
        'dataset': {'artifactId': 'observations', 'versionId': 'version:1', 'sha256': sha256(run.dataset)},
        'output': {'artifactId': 'comparison', 'versionId': 'version:2', 'sha256': sha256(run.result)},
        'criteriaDefinedAt': '2026-01-01T10:00:00Z', 'occurredAt': '2026-01-01T10:15:00Z',
        'criteria': [{'metric': 'mrr', 'direction': 'MAXIMISE', 'threshold': 0.5},
                     {'metric': 'top_1', 'direction': 'MAXIMISE', 'threshold': 0.0}],
        'review': None
    }


def prepare(run, directory):
    write_bundle(directory, {'dataset.json': run.dataset, 'result.json': run.result})


def export(run, policy, directory):
    decision = build_decision(run, policy)
    write_bundle(directory, {'decision.json': encode(decision)})
    for model in decision['candidates']:
        print(f"{model['id']:26} MRR {model['metrics']['mrr']:.5f}  {model['disposition']}")


def demo(directory):
    directory.mkdir(mode=0o700)
    (directory / '.gitignore').write_bytes(b'*\n')
    create_run(directory / 'run')
    run = load_comparison(directory / 'run', 17)
    policy = example_policy(run)
    (directory / 'policy.json').write_bytes(encode(policy))
    prepare(run, directory / 'revisions')
    export(run, policy, directory / 'export')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('demo', help='Generate a synthetic comparison and decision').add_argument('output', type=Path)
    audit = commands.add_parser('audit', help='Check saved evidence without making decisions')
    audit.add_argument('roots', nargs='+', type=Path, help='Experiment archives or individual run directories')
    audit.add_argument('--specialist', type=Path, help='Optional specialist evidence JSON')
    audit.add_argument('--output', type=Path, help='New private directory outside the archives. Default is stdout')
    for name in ('prepare', 'export'):
        sub = commands.add_parser(name)
        sub.add_argument('run', type=Path, help='Observation learning development directory')
        sub.add_argument('output', type=Path, help='New private directory')
        if name == 'prepare':
            sub.add_argument('--seed', type=int, required=True)
        else:
            sub.add_argument('--policy', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == 'audit':
            from .historical import audit_history
            report = audit_history(args.roots, args.specialist, args.output)
            print(encode(report['totals'] if args.output else report).decode('utf-8').rstrip())
        elif args.command == 'demo':
            demo(args.output)
        elif args.command == 'prepare':
            prepare(load_comparison(args.run, args.seed), args.output)
        else:
            policy, _ = read(args.policy, 1 << 20)
            if not isinstance(policy, dict) or type(policy.get('seed')) is not int:
                raise ValueError('Expected a decision policy with an integer seed')
            export(load_comparison(args.run, policy['seed']), policy, args.output)
    except FileExistsError:
        parser.error('Choose a new output directory')
    except OSError:
        parser.error('Cannot read the inputs or create the destination')
    except ValueError as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
