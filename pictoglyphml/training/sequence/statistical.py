"""Train-only count baselines with held-out manuscript metrics and deterministic ranking."""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from .intake import write_json
from .pilot import digest, load_release, vocabulary, UNK

MODES = ('unigram', 'bigram', 'trigram', 'bidirectional')


def targets(rows, vocab, task):
    if task not in ('next', 'restore'):
        raise ValueError('Invalid task')
    for row in rows:
        tokens = [vocab.get(s, UNK) for s in row['signs']]
        for i in range(1, len(tokens) - (task == 'restore')):
            yield row['group'], tuple(tokens[max(0, i-2):i]), tuple(tokens[i+1:i+3]) if task == 'restore' else (), tokens[i]


def contexts(left, right, mode):
    keys = []
    if mode == 'bidirectional' and right:
        keys.extend([('both', left[-2:], right[:2]), ('both', left[-1:], right[:1])])
    if mode in ('trigram', 'bidirectional') and len(left) >= 2:
        keys.append(('left', left[-2:]))
    if mode != 'unigram' and left:
        keys.append(('left', left[-1:]))
    return [*keys, ()]


class BackoffModel:
    def __init__(self, mode, vocab_size, alpha=0.1):
        if mode not in MODES or vocab_size < 2 or not math.isfinite(alpha) or alpha <= 0:
            raise ValueError('Invalid baseline configuration')
        self.mode, self.vocab_size, self.alpha = mode, vocab_size, alpha
        self.counts = defaultdict(Counter)
        self.totals = Counter()

    def fit(self, examples):
        for _, left, right, target in examples:
            if not 2 <= target < self.vocab_size + 2:
                raise ValueError('Training target outside vocabulary')
            for key in contexts(left, right, self.mode):
                self.counts[key][target] += 1
                self.totals[key] += 1
        if not self.totals[()]:
            raise ValueError('No training targets')
        return self

    def predict_rank(self, left, right, target):
        if target < 2:
            return None, None
        key = next(k for k in contexts(left, right, self.mode) if self.totals[k])
        c = self.counts[key]
        value = c.get(target, 0)
        higher = sum(n > value for n in c.values())
        if value:
            ties = sum(n == value and token < target for token, n in c.items())
        else:
            ties = target - 2 - sum(token < target for token in c)
        probability = (value + self.alpha) / (self.totals[key] + self.alpha * self.vocab_size)
        return 1 + higher + ties, -math.log(probability)


class Metrics:
    def __init__(self):
        self.n = self.supported = self.top1 = self.top5 = self.top10 = 0
        self.rr = self.nll = 0.0

    def add(self, rank, loss):
        self.n += 1
        if rank is None:
            return
        self.supported += 1
        self.top1 += rank <= 1
        self.top5 += rank <= 5
        self.top10 += rank <= 10
        self.rr += 1 / rank
        self.nll += loss

    def result(self):
        if not self.n:
            raise ValueError('No evaluation targets')
        nll = self.nll / self.supported if self.supported else None
        return {'targets': self.n, 'supported': self.supported, 'coverage': self.supported / self.n, 'top1_all': self.top1 / self.n, 'top5_all': self.top5 / self.n, 'top10_all': self.top10 / self.n, 'mrr_all': self.rr / self.n, 'nll_supported': nll, 'perplexity_supported': math.exp(nll) if nll is not None and nll < 709 else None}


def evaluate(rows, task):
    train = [r for r in rows if r['partition'] == 'train']
    validation = [r for r in rows if r['partition'] == 'validation']
    vocab = vocabulary(train)
    results, groups = {}, []
    for mode in MODES if task == 'restore' else MODES[:-1]:
        model = BackoffModel(mode, len(vocab)).fit(targets(train, vocab, task))
        total, by_group = Metrics(), defaultdict(Metrics)
        for group, left, right, target in targets(validation, vocab, task):
            rank, loss = model.predict_rank(left, right, target)
            total.add(rank, loss)
            by_group[group].add(rank, loss)
        group_results = [dict(group=g, **metric.result()) for g, metric in sorted(by_group.items())]
        summary = total.result()
        summary.update({f'macro_group_{k}': sum(r[k] for r in group_results) / len(group_results) for k in ('top1_all', 'top5_all', 'top10_all', 'mrr_all', 'coverage')})
        summary['validation_groups'] = len(group_results)
        results[mode] = summary
        groups.extend(dict(mode=mode, **r) for r in group_results)
    return {'vocabulary_size': len(vocab), 'results': results, 'test_evaluated': False}, groups


def run(release, approval, output, task):
    if output.exists():
        raise FileExistsError(output)
    source_hashes = {'release_sha256': digest(release), 'approval_sha256': digest(approval)}
    rows = load_release(release, approval)
    summary, groups = evaluate(rows, task)
    if source_hashes != {'release_sha256': digest(release), 'approval_sha256': digest(approval)}:
        raise ValueError('Release changed during evaluation')
    summary.update(source_hashes, task=task, implementation_sha256=digest(Path(__file__)), release_loader_sha256=digest(Path(__file__).with_name('pilot.py')), partition='validation', smoothing=0.1, tie_break='ascending training vocabulary ID', limitations=['Counts fitted on training partition only.', 'Unknown validation targets count as misses; supported-only NLL and perplexity.', 'Validation metrics are not independent test results.'])
    output.mkdir(parents=True, exist_ok=False)
    with (output / 'groups.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(groups[0]))
        writer.writeheader()
        writer.writerows(groups)
    write_json(output / 'summary.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release', type=Path, required=True)
    parser.add_argument('--approval', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--task', choices=['next', 'restore'], required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.release, args.approval, args.output, args.task), indent=2))


if __name__ == '__main__':
    main()
