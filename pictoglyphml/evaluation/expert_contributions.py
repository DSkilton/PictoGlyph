from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path

METHOD = 'soft_gate'
POLICY = 'image-and-availability'
METRICS = ('accuracy', 'balanced_accuracy', 'macro_f1')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def coalitions(names):
    return [frozenset(members) for size in range(len(names)+1) for members in itertools.combinations(names, size)]


def shapley(names, values):
    expected = set(coalitions(names))
    if set(values) != expected or len(set(names)) != len(names) or not names:
        raise ValueError('Complete unique coalition lattice required')
    n = len(names)
    result = {}
    for name in names:
        result[name] = math.fsum(math.factorial(len(s))*math.factorial(n-len(s)-1)/math.factorial(n)*(values[s | {name}]-values[s]) for s in expected if name not in s)
    if not math.isclose(sum(result.values()), values[frozenset(names)]-values[frozenset()], abs_tol=1e-10):
        raise ValueError('Shapley efficiency check failed')
    return result


def analyse(report_dir, output):
    report_path, comparison_path = report_dir/'report.json', report_dir/'subset-comparison.csv'
    hashes = {p.name: digest(p) for p in (report_path, comparison_path)}
    report = json.loads(report_path.read_text(encoding='utf-8'))
    names = report['names']
    fractions = tuple(map(float, report['fractions']))
    if report['status'] != 'COMPLETE' or report['strategy'] != 'all' or report['test_evaluated'] is not False or not names or len(names) != len(set(names)) or report['combinations'] != 2**len(names)-1:
        raise ValueError('Completed exhaustive development ablation required')
    if not fractions or sorted(set(fractions)) != list(fractions) or any(not 0 <= f <= 1 for f in fractions):
        raise ValueError('Invalid damage conditions')
    expected = set(coalitions(names))-{frozenset()}
    scores = {f: {} for f in fractions}
    with comparison_path.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            if row['method'] != METHOD or row['quality_policy'] != POLICY:
                continue
            members = row['subset'].split('+')
            subset, fraction = frozenset(members), float(row['fraction'])
            if fraction not in scores or subset not in expected or len(members) != len(subset) or int(row['expert_count']) != len(subset) or subset in scores[fraction]:
                raise ValueError('Unexpected or duplicate coalition')
            metrics = {key: float(row[key]) for key in METRICS}
            if any(not math.isfinite(v) or not 0 <= v <= 1 for v in metrics.values()):
                raise ValueError('Invalid score')
            scores[fraction][subset] = metrics
    if any(set(rows) != expected for rows in scores.values()):
        raise ValueError('Missing coalition scores')
    contributions, best = [], []
    full = frozenset(names)
    for fraction, rows in scores.items():
        for metric in METRICS:
            values = {subset: result[metric] for subset, result in rows.items()}
            values[frozenset()] = 0.0
            phi = shapley(names, values)
            for name in names:
                contributions.append({'fraction': fraction, 'metric': metric, 'expert': name, 'shapley_pp': 100*phi[name], 'single_expert_pp': 100*values[frozenset([name])], 'leave_one_out_removal_pp': 100*(values[full-{name}]-values[full]), 'full_ensemble_pp': 100*values[full]})
            for size in range(1, len(names)+1):
                candidates = [s for s in expected if len(s) == size]
                winner = min(candidates, key=lambda s: (-values[s], tuple(sorted(s))))
                best.append({'fraction': fraction, 'metric': metric, 'expert_count': size, 'subset': '+'.join(n for n in names if n in winner), 'score': values[winner], 'delta_full_pp': 100*(values[winner]-values[full])})
    if any(digest(p) != hashes[p.name] for p in (report_path, comparison_path)):
        raise ValueError('Source evidence changed')
    output.mkdir(parents=True, exist_ok=False)
    for filename, data in [('shapley.csv', contributions), ('best-by-size.csv', best)]:
        with (output/filename).open('x', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    (output/'report.json').write_text(json.dumps({'status': 'COMPLETE', 'source': str(report_dir), 'source_sha256': hashes, 'experts': names, 'fractions': fractions, 'method': METHOD, 'quality_policy': POLICY, 'empty_coalition_score': 0, 'empty_coalition_meaning': 'No prediction; zero task score, not a chance or class-prior baseline', 'interpretation': 'Global marginal contribution to refitted coalition scores on exploratory validation. Not individual prediction attribution or causal evidence. Best subsets selected separately for each metric and damage level are descriptive, not independently evaluated.', 'test_evaluated': False}, indent=2), encoding='utf-8')
    print(f'Expert contributions: {output}', flush=True)
    return contributions, best


def main():
    parser = argparse.ArgumentParser(description='Exact Shapley analysis of existing exhaustive expert ablations')
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    analyse(args.report, args.output)


if __name__ == '__main__':
    main()
