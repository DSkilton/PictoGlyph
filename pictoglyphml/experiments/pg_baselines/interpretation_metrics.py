"""Evaluate ranked interpretations for one target and one model."""

from collections import defaultdict
from statistics import fmean


def _credit(row):
    if not row['supported']:
        return 0.0, 0.0
    candidates = row['candidates']
    score = next((c['score'] for c in candidates if c['value'] == row['truth']), None)
    if score is None:
        return 0.0, 0.0
    ahead = sum(c['score'] > score for c in candidates)
    tied = sum(c['score'] == score for c in candidates)
    return (1 / tied if ahead == 0 else 0.0), min(1.0, max(0, 3 - ahead) / tied)


def summarise(rows):
    """Score rankings on every known truth. Only suggestion accuracy excludes abstentions."""
    grouped = defaultdict(list)
    top1, top3, suggested, ambiguous = [], [], [], []
    unseen = 0
    for row in rows:
        if row['truth'] is None:
            continue
        first, three = _credit(row)
        top1.append(first)
        top3.append(three)
        grouped[row['group']].append(first)
        if not row['supported']:
            unseen += 1
        if row['decision'] == 'suggest':
            suggested.append(first)
        if row['ambiguous_symbol']:
            ambiguous.append(first)
    return {
        'scored': len(top1), 'groups': len(grouped), 'unseen': unseen,
        'top1': fmean(top1) if top1 else None, 'top3': fmean(top3) if top3 else None,
        'group_macro_top1': fmean(fmean(scores) for scores in grouped.values()) if grouped else None,
        'coverage': len(suggested) / len(top1) if top1 else None,
        'suggestion_accuracy': fmean(suggested) if suggested else None,
        'ambiguous_scored': len(ambiguous), 'ambiguous_top1': fmean(ambiguous) if ambiguous else None,
    }
