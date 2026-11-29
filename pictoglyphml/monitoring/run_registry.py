import argparse
import itertools
import json
from pathlib import Path

from .experiment import canonical_hash, list_runs, rank_runs


def sweep_configurations(grid, seeds):
    keys = sorted(grid)
    seeds = tuple(seeds)
    if 'seed' in grid:
        raise ValueError('Supply seeds separately from parameter grid')
    for values in itertools.product(*(grid[key] for key in keys)):
        for seed in seeds:
            config = {**dict(zip(keys, values)), 'seed': seed}
            yield canonical_hash(config), config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--cohort')
    parser.add_argument('--metric', default='mrr')
    parser.add_argument('--top', type=int, default=10)
    args = parser.parse_args()
    if args.cohort:
        rows = rank_runs(args.root, args.metric, args.cohort)[:args.top]
    else:
        rows = [{'run_id': r['run_id'], 'state': r['state'], 'results': r['results']} for r in list_runs(args.root)]
    print(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()
