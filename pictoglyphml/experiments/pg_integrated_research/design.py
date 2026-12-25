"""Define the two training arms once, before fitting or scoring any study."""
from hashlib import sha256

from ..pg_contextual_research.comparisons import split


def fingerprint(keys):
    return sha256(''.join(f'{len(k)}:{k}' for k in keys).encode()).hexdigest()


def arms(rows, seed, fraction):
    if not 0 < fraction < 1:
        raise ValueError('Use a training fraction strictly between zero and one')
    train, validation = split(rows)
    if len(train) < 2 or not validation or any(not r['tokens'] or not r['group'] for r in rows):
        raise ValueError('Need two training groups, validation and nonempty sign inventories')
    ordered = sorted(train, key=lambda r: fingerprint([str(seed), r['group']]))
    n = max(1, min(len(train) - 1, round(fraction * len(train))))
    val = sorted(validation, key=lambda r: r['group'])
    return {'selected': sorted(ordered[:n], key=lambda r: r['group']),
            'full': sorted(train, key=lambda r: r['group'])}, val


def describe(rows):
    return dict(groups=len(rows), tokens=sum(len(r['tokens']) for r in rows),
                group_sha256=fingerprint(sorted(r['group'] for r in rows)))


def blocked(note):
    return dict(status='BLOCKED_DATA', metric='', value=None, baseline=None, n=0, note=note)
