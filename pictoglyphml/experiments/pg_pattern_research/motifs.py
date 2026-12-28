"""P91. Search across lengths using distinct parent votes and joint shuffle maxima."""
from collections import defaultdict

import numpy as np

from ..pg_context_learning.study import cohort
from ..pg_extended_research.common import json_write
from ..pg_integrated_research.design import fingerprint

DRAWS = 999
WIDTHS = (2, 3, 4, 5)
LIMIT = 8


def _validate(rows, side):
    seen = set()
    for row in rows:
        parent = row["group"]
        runs = row["sequences"]
        if (not isinstance(parent, str) or not parent.strip() or parent in seen or row["split"] != side
                or row["ordered"] is not True or not runs):
            raise ValueError("Expected unique ordered parents in the correct partition")
        if any(not isinstance(run, list) or not run or any(not isinstance(t, str) or not t for t in run) for run in runs):
            raise ValueError("Empty or unordered sign run")
        seen.add(parent)
    if not seen:
        raise ValueError("Empty panel")


def _encode(rows, patterns, trials):
    alphabet = {}
    if patterns is None:
        tokens = (s for row in rows for run in row["sequences"] for s in run)
    else:
        tokens = (s for p in patterns for s in p["signs"])
    for token in tokens:
        alphabet.setdefault(token, len(alphabet)+1)
    base = len(alphabet)+2
    if base**max(WIDTHS)*trials > np.iinfo(np.int64).max:
        raise ValueError("Alphabet too large for this study")
    frozen = []
    for p in patterns or []:
        code = 0
        if len(p["signs"]) not in WIDTHS:
            raise ValueError("Invalid motif length")
        for token in p["signs"]:
            code = code*base + alphabet[token]
        frozen.append(code)
    if len(set(frozen)) != len(frozen):
        raise ValueError("Duplicate motif")
    return alphabet, base, frozen


def _decode(number, names, base):
    sequence = []
    while number:
        number, digit = divmod(number, base)
        sequence.append(names[digit-1])
    return sequence[::-1]


def _parent_keys(runs, alphabet, base, trials, rng, frozen):
    offsets = np.arange(trials, dtype=np.int64)[:, None]
    blocks = []
    for run in runs:
        if len(run) < 2:
            continue
        signs = np.array([alphabet.get(s, base-1) for s in run], dtype=np.int64)
        matrix = np.tile(signs, (trials, 1))
        matrix[1:] = rng.permuted(matrix[1:], axis=1)
        words = matrix
        for size in WIDTHS:
            if size > len(run):
                break
            words = words[:, :-1] * base + matrix[:, size-1:]
            if frozen is not None:
                if size not in frozen:
                    continue
                mask = np.isin(words, frozen[size], kind="sort")
                if mask.any():
                    blocks.append((words*trials+offsets)[mask])
            else:
                blocks.append((words*trials+offsets).ravel())
    return np.unique(np.concatenate(blocks)) if blocks else np.empty(0, dtype=np.int64)


def scan(rows, *, device, patterns=None, draws=DRAWS, seed=91001):
    """No string scoring. One consistent permutation supplies all lengths for each trial."""
    import torch

    _validate(rows, "train" if patterns is None else "validation")
    if draws < 1:
        raise ValueError("Need at least one shuffle")
    if patterns == []:
        return [], np.zeros(draws+1, dtype=np.int64)
    rows = sorted(rows, key=lambda r: r["group"])
    trials = draws+1
    alphabet, base, requested = _encode(rows, patterns, trials)
    wanted = None
    if patterns is not None:
        wanted = defaultdict(list)
        for p, number in zip(patterns, requested, strict=True):
            wanted[len(p["signs"])].append(number)
    rng = np.random.default_rng(seed)
    witnesses = defaultdict(list)
    blocks = []
    union = np.zeros(trials, dtype=np.int64)
    for row in rows:
        keys = _parent_keys(row["sequences"], alphabet, base, trials, rng, wanted)
        blocks.append(keys)
        trial_ids = keys % trials
        union[np.unique(trial_ids)] += 1
        for code in keys[trial_ids == 0] // trials:
            witnesses[int(code)].append(row["group"])
    keys, count = np.unique(np.concatenate(blocks), return_counts=True)
    blocks.clear()
    code, trial = np.divmod(keys, trials)
    unique, first, index = np.unique(code, return_index=True, return_inverse=True)
    totals = np.add.reduceat(count, first)
    by_code = dict(zip(unique.tolist(),totals.tolist())) if len(unique)<50000 else None
    def total(k):
        if by_code is not None:
            return by_code.get(k, 0)
        pos = np.searchsorted(unique, k)
        return int(totals[pos]) if pos < len(unique) and unique[pos] == k else 0

    lowest = 0 if patterns is None else min(total(k) for k in requested)
    maxima = torch.full((trials,), -lowest, dtype=torch.int64, device=device)
    for start in range(0, len(count), 500000):
        region = slice(start, start+500000)
        support = torch.as_tensor(count[region], device=device, dtype=torch.int64)
        sums = torch.as_tensor(totals[index[region]], device=device, dtype=torch.int64)
        group = torch.as_tensor(trial[region], device=device, dtype=torch.int64)
        maxima.scatter_reduce_(0, group, support*trials-sums, reduce="amax", include_self=True)
    comparison = np.sort(maxima[1:].cpu().numpy())
    scores, names = [], list(alphabet)
    for key in requested if patterns is not None else witnesses:
        hits = len(witnesses[key])
        observed = hits*trials-total(key)
        exceed = draws-int(np.searchsorted(comparison, observed))
        scores.append(dict(signs=_decode(key, names, base), parents=witnesses[key], hits=hits,
                           expected=(total(key)-hits)/draws, excess_numerator=observed,
                           p_max=(exceed+1)/trials))
    return scores, union


def replay(rows, patterns, device="cpu", *, draws=DRAWS):
    return scan(rows, patterns=patterns, device=device, seed=98001, draws=draws)[0]


def freeze(train, arm, *, draws=DRAWS, device="cpu"):
    """Rank all motifs on training parents. No label, reading, word or held support enters the score."""
    scores, _ = scan(train, device=device, draws=draws)
    return _rank(train, arm, draws, scores)


def _rank(train, arm, draws, scores):
    ranked = sorted(scores, key=lambda r: -r["excess_numerator"])
    patterns, counts, prev, rank = [], defaultdict(int), {}, {}
    for i, item in enumerate(ranked, 1):
        size = len(item["signs"])
        counts[size] += 1
        gap = item["excess_numerator"]
        if prev.get(size) != gap:
            rank[size] = counts[size]
            prev[size] = gap
        if gap>0 and item["hits"]>=2 and rank[size]<=LIMIT:
            patterns.append(dict(signs=item["signs"], rank=rank[size], train=item["hits"], expected=item["expected"],
                                 p_max=item["p_max"], training_parents=item["parents"]))
    return dict(arm=arm, draws=draws, rank_scope="per length, positive excess and 2+ training parents",
                search_size=len(ranked), counts={str(k):counts[k] for k in WIDTHS}, patterns=patterns,
                training=fingerprint(sorted(r["group"] for r in train)), direction="greater")


def evaluate(rows, shortlist, device, *, draws=DRAWS):
    patterns = shortlist["patterns"]
    scores, union = scan(rows, patterns=patterns, device=device, draws=draws, seed=98001)
    checks = [dict(**p, validation=r["hits"], validation_expected=r["expected"], validation_p_max=r["p_max"],
                   validation_parents=r["parents"]) for p,r in zip(patterns,scores,strict=True)]
    return dict(patterns=checks, hit_parents=int(union[0]), expected_parents=float(union[1:].mean()),
                n=len(rows), draws=draws, observed_pairs=shortlist["counts"]["2"], searched=shortlist["search_size"])


def coverage(panel, audit, dataset, train_n):
    for method, field in [("ordered","hit_parents"),("shuffled","expected_parents")]:
        yield dict(dataset=dataset, metric="parent_coverage", method=method, n=len(panel), train_n=train_n,
                   value=audit[field]/len(panel), eval_sha256=fingerprint(sorted(r["group"] for r in panel)),
                   control="shuffled" if method=="ordered" else None)


def run(phase, data, arm, device, stage):
    train, held = cohort(data,"linear-a",arm)
    shortlist = data["shortlist"]
    if phase!="P91" or shortlist["arm"]!=arm or shortlist["training"]!=fingerprint(sorted(r["group"] for r in train)):
        raise ValueError("Wrong training arm")
    from ..pg_sign_investigation import aegean

    scores, _ = scan(train, device=device, draws=shortlist["draws"])
    if _rank(train, arm, shortlist["draws"], scores) != shortlist:
        raise ValueError("Search differs from the frozen training shortlist")
    json_write(stage/"p91-search.json", scores)
    audit = evaluate(held, shortlist, device, draws=shortlist["draws"])
    labels = defaultdict(set)
    for faces in aegean.sigla_docs(data["cache"]).values():
        for face in faces:
            for item in face["attestations"]:
                sign = aegean.sign(item)
                if sign and item.get("sign"):
                    labels[sign].add(item["sign"])
    audit["labels"] = {key:" / ".join(sorted(names)) for key,names in labels.items()}
    audit["sites"] = {r["group"]:r["meta"].get("site") for r in train+held}
    for pat in audit["patterns"]:
        pat["catalogue"] = " → ".join(audit["labels"].get(s,s) for s in pat["signs"])
    json_write(stage/"p91.json",audit)
    return list(coverage(held,audit,"linear-a-motifs",len(train)))
