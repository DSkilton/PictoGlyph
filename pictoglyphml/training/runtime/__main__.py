import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description='Verified development cache, loader benchmark and resumable grouped cross-validation')
    commands = parser.add_subparsers(dest='command', required=True)
    cache = commands.add_parser('cache')
    cache.add_argument('--root', type=Path, required=True)
    cache.add_argument('--output', type=Path, required=True)
    bench = commands.add_parser('benchmark')
    bench.add_argument('--root', type=Path, required=True)
    bench.add_argument('--cache', type=Path, required=True)
    bench.add_argument('--samples', type=int, default=2048)
    bench.add_argument('--workers', type=int, nargs='+', default=[0, 2, 4, 8])
    bench.add_argument('--output', type=Path, required=True)
    commands.add_parser('devices')
    train = commands.add_parser('train')
    for name in ('root', 'plan', 'cache', 'output', 'live-repository'):
        train.add_argument('--' + name, type=Path, required=True)
    train.add_argument('--models', nargs='+', choices=['cnn', 'weighted', 'hybrid'], default=['cnn', 'weighted', 'hybrid'])
    train.add_argument('--devices', nargs='+', required=True)
    train.add_argument('--epochs', type=int, default=10)
    train.add_argument('--threads', type=int, default=2)
    train.add_argument('--workers', type=int, default=2)
    train.add_argument('--prefetch', type=int, default=2)
    mode = train.add_mutually_exclusive_group(required=True)
    mode.add_argument('--confirm-fresh-training', action='store_true')
    mode.add_argument('--resume', action='store_true')
    internal = commands.add_parser('_worker', help=argparse.SUPPRESS)
    internal.add_argument('--output', type=Path, required=True)
    internal.add_argument('--slot', type=int, required=True)
    internal.add_argument('--lock-fds', required=True)
    internal.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.command == 'devices':
        from .devices import discover
        print(json.dumps(discover(), indent=2))
    elif args.command == 'cache':
        from .cache import build_cache
        from pictoglyphml.evaluation.extension import core, folds
        path, rows = core.manifest(args.root)
        print(json.dumps(build_cache(rows, args.root / 'releases/hiragana-v1-candidate', args.output, folds.SIZE, core.digest(path)), indent=2))
    elif args.command == 'benchmark':
        from .benchmark import benchmark
        from pictoglyphml.evaluation.extension.core import write_csv
        if args.samples < 1 or min(args.workers) < 0 or args.output.exists():
            parser.error('Invalid benchmark settings or existing output')
        results = benchmark(args.root, args.cache, args.samples, args.workers)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_csv(args.output, results)
        print(json.dumps(results, indent=2))
    elif args.command == '_worker':
        from .cross_validation import worker
        for fd in args.lock_fds.split(','):
            os.fstat(int(fd))
        worker(args.output, args.slot, args.resume)
    else:
        from .cross_validation import run
        if args.epochs < 1 or args.threads < 1 or args.workers < 0 or args.prefetch < 1 or len(set(args.models)) != len(args.models):
            parser.error('Invalid training settings')
        run(args)


if __name__ == '__main__':
    main()
