from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from pictoglyphml.evaluation.extension.core import band, digest, manifest, metrics, output_directory, read_csv, write_csv, write_json

BASELINE = 'image-max'


def paired(rows, base, other, counts):
    groups = defaultdict(list)
    for row in rows:
        key = row['id']
        a, b = base[key], other[key]
        for kind, value in [('class', row['label']), ('manuscript', row['group']), ('frequency', band(counts[row['label']])), ('all', 'all')]:
            groups[kind, value].append((row, a, b))
    result = []
    for (kind, value), items in sorted(groups.items()):
        records, a, b = zip(*items)
        ma, mb = metrics(a, records), metrics(b, records)
        corrected = sum(x != 1 and y == 1 for x, y in zip(a, b))
        regressed = sum(x == 1 and y != 1 for x, y in zip(a, b))
        result.append({'group_type': kind, 'group': value, 'queries': len(items), 'training_support': counts[value] if kind == 'class' else None, 'baseline_top_1': ma['top_1'], 'candidate_top_1': mb['top_1'], 'delta_top_1_pp': 100 * (mb['top_1'] - ma['top_1']), 'delta_mrr': mb['mrr'] - ma['mrr'], 'baseline_balanced_top_1': ma['balanced_top_1'], 'candidate_balanced_top_1': mb['balanced_top_1'], 'corrected': corrected, 'regressed': regressed, 'net': corrected-regressed})
    return result


def load_ranks(path, expected):
    rows = read_csv(path)
    result = {}
    for row in rows:
        key = row['id']
        if key not in expected or key in result or any(row[f] != expected[key][f] for f in ('label', 'group')):
            raise ValueError(f'Rank provenance mismatch: {path}')
        rank = int(row['rank'])
        if not 0 <= rank <= 93:
            raise ValueError('Invalid character rank')
        result[key] = rank
    if set(result) != set(expected):
        raise ValueError('Incomplete validation ranks')
    return result


def run(root, report, output):
    path, rows = manifest(root)
    expected = {r['id']: r for r in rows if r['partition'] == 'validation'}
    counts = Counter(r['label'] for r in rows if r['partition'] == 'train')
    conditions = read_csv(report / 'comparison.csv')
    results, hashes = [], {str(path): digest(path)}
    for item in conditions:
        model, mode = item['job_id'], item['mode']
        if mode == BASELINE:
            continue
        a, b = (report / f'{model}-{m}-ranks.csv' for m in (BASELINE, mode))
        for source in (a, b):
            hashes[str(source)] = digest(source)
        result = paired(list(expected.values()), load_ranks(a, expected), load_ranks(b, expected), counts)
        results.extend({'job_id': model, 'mode': mode, **r} for r in result)
    if not results or any(digest(p) != h for p, h in hashes.items()):
        raise ValueError('Missing or changed pooling evidence')
    output_directory(output)
    write_csv(output / 'paired.csv', results)
    write_json(output / 'report.json', {'sources': hashes, 'test_evaluated': False, 'protocol': 'Paired validation ranks, training-only frequency bands; manuscript results descriptive, not independent observations.'})
    for row in results:
        if row['group_type'] in ('frequency', 'manuscript') and row['mode'] == 'image-plus-hierarchy':
            print(row, flush=True)
    print(f'Pooling analysis: {output}', flush=True)


def main():
    parser = argparse.ArgumentParser()
    for name in ('root', 'report', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    run(args.root, args.report, args.output)


if __name__ == '__main__':
    main()
