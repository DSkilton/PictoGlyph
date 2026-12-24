"""Compare fixed confidence gates with exploratory leave-one-manuscript-out routing."""
import json

import numpy as np


def _crossfit(groups, rules, fixes, breaks):
    """Maximise net correct on the other manuscripts, breaking ties towards fewer switches."""
    selected = np.zeros(len(groups), dtype=bool)
    choices = {}
    gains = fixes.astype(int) - breaks
    for group in sorted(set(groups)):
        held = groups == group

        def score(name):
            switches = rules[name] & ~held
            return int(gains[switches].sum()), -int(switches.sum())

        choice = max(('damaged', 'margin_20', 'margin_10', 'margin_0', 'restored'), key=score)
        choices[group] = choice
        selected[held] = rules[choice][held]
    return selected, json.dumps(choices, ensure_ascii=False, sort_keys=True)


def assess(truth, groups, damaged, restored, damaged_conf, restored_conf):
    """Route disagreements by top-1 probability gain. Every fallback uses the damaged prediction."""
    truth, damaged, restored = map(np.asarray, (truth, damaged, restored))
    groups = np.asarray(groups, dtype=object)
    old, new = map(np.asarray, (damaged_conf, restored_conf))
    if truth.ndim != 1 or not truth.size or any(a.shape != truth.shape for a in (groups, damaged, restored, old, new)):
        raise ValueError('Expected aligned, non-empty one-dimensional arrays')
    if any(a.dtype.kind not in 'iu' or (a < low).any() for a, low in ((truth, -1), (damaged, 0), (restored, 0))):
        raise ValueError('Expected class indices with -1 allowed only for unsupported truth')
    if any(not isinstance(g, str) or not g.strip() for g in groups):
        raise ValueError('Expected a manuscript name for each glyph')
    if any(a.dtype.kind not in 'iuf' or not ((a >= 0) & (a <= 1)).all() for a in (old, new)):
        raise ValueError('Expected finite probabilities in [0, 1]')

    changed = damaged != restored
    fixes = (damaged != truth) & (restored == truth)
    breaks = (damaged == truth) & (restored != truth)
    rules = {'damaged': np.zeros(len(truth), dtype=bool), 'restored': changed}
    for margin in (0, 10, 20):
        rules[f'margin_{margin}'] = changed & (new > old + margin / 100)
    choices = ''
    if len(set(groups)) > 1:
        rules['lomo_exploratory'], choices = _crossfit(groups, rules, fixes, breaks)

    rows = []
    n_changed = int(changed.sum())
    for name, use in rules.items():
        accepted = int(use.sum())
        rejected = n_changed - accepted
        fixed = int((use & fixes).sum())
        broken = int((use & breaks).sum())
        avoided = int(breaks.sum()) - broken
        rows.append(dict(policy=name, n=len(truth), changed=n_changed, accepted_changes=accepted,
                         rejected_changes=rejected, acceptance_rate=accepted / n_changed if n_changed else None,
                         accepted_top1=fixed / accepted if accepted else None,
                         fallback_top1=avoided / rejected if rejected else None,
                         fixed=fixed, broken=broken, avoided_breaks=avoided, missed_fixes=int(fixes.sum()) - fixed,
                         top1=float((np.where(use, restored, damaged) == truth).mean()),
                         delta_pp=100 * (fixed - broken) / len(truth),
                         fold_choices=choices if name == 'lomo_exploratory' else ''))
    return rows
