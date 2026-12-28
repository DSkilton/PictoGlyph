"""P108 structural role replication and P111 masked Rosetta word retrieval."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations, permutations

import numpy as np
import torch

from ..pg_extended_research.common import json_write
from ..pg_integrated_research.design import fingerprint
from ..pg_rosetta_research import align, corpus
from .panels import split

SCRIPTS = ("linear-a", "linear-b", "indus", "coptic", "egyptian-tomb-texts", "cuneiform")
MIN_PARENTS = 3
FEATURES = ("start", "end", "repeat_in_run", "adjacent_repeat", "in_degree_ratio", "out_degree_ratio")
TOL = 1e-12


@dataclass(frozen=True)
class Roles:
    labels: tuple
    parents: list
    counts: list
    features: torch.Tensor


def _roles(rows, device):
    counts, parents = Counter(), Counter()
    starts, ends, repeats, adjacent = Counter(), Counter(), Counter(), Counter()
    incoming, outgoing = defaultdict(set), defaultdict(set)
    for row in rows:
        observed = set()
        for seq in row["sequences"]:
            counts.update(seq)
            observed.update(seq)
            starts[seq[0]] += 1
            ends[seq[-1]] += 1
            repeats.update({t: n for t, n in Counter(seq).items() if n > 1})
            for i, token in enumerate(seq):
                if i:
                    incoming[token].add(seq[i-1])
                    outgoing[seq[i-1]].add(token)
                if (i and seq[i-1] == token) or (i+1 < len(seq) and seq[i+1] == token):
                    adjacent[token] += 1
        parents.update(observed)
    labels = tuple(t for t in counts if parents[t] >= MIN_PARENTS)
    features = []
    for t in labels:
        n = counts[t]
        features.append([starts[t]/n, ends[t]/n, repeats[t]/n, adjacent[t]/n,
                         len(incoming[t])/max(1, n-starts[t]), len(outgoing[t])/max(1, n-ends[t])])
    values = torch.tensor(features, device=device, dtype=torch.float64).reshape(-1, len(FEATURES))
    return Roles(labels, [parents[t] for t in labels], [counts[t] for t in labels], values)


def _panel(data, name, arm, device):
    train, held = split(data, name, arm)
    groups = set()
    for partition, rows in (("train", train), ("validation", held)):
        for row in rows:
            if (row["split"] != partition or row["group"] in groups or not row["group"].startswith(name + ":")
                    or not row["sequences"] or not all(row["sequences"])):
                raise ValueError("Invalid or reused development parent")
            groups.add(row["group"])
    identity = fingerprint([repr((r["group"], r["sequences"])) for r in held])
    return _roles(train, device), _roles(held, device), identity, len(train)


def _similarity(a, b):
    return 1 - torch.cdist(a.features, b.features, p=1) / len(FEATURES)


def _nominations(source, target):
    """Return fractional nearest ties and their exact expectation under within-band relabelling."""
    scores = _similarity(source, target)
    best = (scores >= scores.amax(dim=1, keepdim=True) - TOL).double()
    best = best / best.sum(1, keepdim=True)
    bands = torch.tensor([c.bit_length() for c in target.counts], device=scores.device)
    same = (bands[:, None] == bands[None, :]).double()
    return scores, best, best @ (same / same.sum(1, keepdim=True))


def _percentiles(scores):
    margin = scores[:, :, None] - scores[:, None, :]
    credit = (margin > TOL).double() + .5 * (margin.abs() <= TOL).double()
    return (credit.sum(2) - .5) / (scores.shape[1] - 1)


def _direction(source, target, reverse):
    a, held_a, _, _ = source
    b, held_b, _, _ = target
    similarity, choices, shuffled = _nominations(a, b)
    validation = _similarity(held_a, held_b)
    ranks = _percentiles(validation)
    credit = torch.full_like(choices, .5)
    supported = torch.zeros_like(choices)
    left = {t: i for i, t in enumerate(held_a.labels)}
    right = {t: j for j, t in enumerate(held_b.labels)}
    aa = [(i, left[t]) for i, t in enumerate(a.labels) if t in left]
    bb = [(j, right[t]) for j, t in enumerate(b.labels) if t in right]
    if aa and bb:
        i, u = torch.tensor(aa, device=choices.device).T
        j, v = torch.tensor(bb, device=choices.device).T
        credit[i[:, None], j] = ranks[u[:, None], v]
        supported[i[:, None], j] = 1
    values = {}
    for key, weights in (("profile", choices), ("frequency_matched_shuffle", shuffled)):
        values[key] = dict(gain=float(((credit - .5) * weights).sum()), supported=float((supported * weights).sum()))
    measured = (choices > 0) & (supported > 0)
    best = None
    if measured.any():
        masked = similarity.masked_fill(~measured, -torch.inf)
        i, j = divmod(int(masked.argmax()), len(b.labels))
        u, v = left[a.labels[i]], right[b.labels[j]]
        order = -1 if reverse else 1
        labels = [a.labels[i], b.labels[j]][::order]
        best = dict(left_sign=labels[0], right_sign=labels[1], direction="right_to_left" if reverse else "left_to_right",
                    train_support=[a.parents[i], b.parents[j]][::order], held_support=[held_a.parents[u], held_b.parents[v]][::order],
                    train_similarity=float(similarity[i, j]), held_similarity=float(validation[u, v]),
                    held_percentile=float(ranks[u, v]), tied_choices=int((choices[i] > 0).sum()))
    return values, best


def _pair(left, right, panels):
    a, b = panels[left], panels[right]
    n = len(a[1].labels) + len(b[1].labels)
    stamp = fingerprint([left, a[2], right, b[2]])
    audit = dict(left=left, right=right, top=None, held_queries=n, eval_sha256=stamp)
    blocked = min(len(s.labels) for p in (a, b) for s in p[:2]) < 2
    if not blocked:
        directions = [_direction(a, b, False), _direction(b, a, True)]
        audit["top"] = max((t for _, t in directions if t), key=lambda t: t["train_similarity"], default=None)
    rows = []
    for key in ("profile", "frequency_matched_shuffle"):
        row = dict(dataset=f"{left} / {right}", metric="held_role_percentile", method=key,
                   train_n=a[3]+b[3], n=n, eval_sha256=stamp)
        if key == "profile":
            row["control"] = "frequency_matched_shuffle"
        if blocked:
            row.update(status="BLOCKED_DATA", value=None, reason="Need two supported signs per script and split")
        else:
            value = .5 + sum(d[key]["gain"] for d, _ in directions) / n
            audit[key] = dict(value=value, covered_weight=sum(d[key]["supported"] for d, _ in directions))
            row.update(status="COMPLETE", value=value)
        rows.append(row)
    return rows, audit


def _profiles(data, arm, device):
    panels = {name: _panel(data, name, arm, device) for name in SCRIPTS}
    rows, pairs = [], []
    for left, right in combinations(SCRIPTS, 2):
        values, evidence = _pair(left, right, panels)
        rows.extend(values)
        pairs.append(evidence)
    support = {k: dict(train_signs=len(a.labels), held_signs=len(b.labels), held_sha256=d)
               for k, (a, b, d, _) in panels.items()}
    return rows, dict(pairs=pairs, panels=support, min_parents=MIN_PARENTS, features=FEATURES)


def _incidence(sections, train, device):
    """Assign stream-local codes on training sections only. Row zero represents every unseen type."""
    vocab = {}
    for section in train:
        for word in sections[section]:
            vocab.setdefault(word, len(vocab) + 1)
    counts = np.zeros((len(vocab) + 1, len(train)), dtype=np.float64)
    for k, section in enumerate(train):
        for word, n in Counter(sections[section]).items():
            counts[vocab[word], k] = n
    x = torch.as_tensor(counts, device=device)
    frequency = torch.log((x.sum(1) + 1) / x.sum())
    return vocab, torch.nn.functional.normalize(x, dim=1), frequency


def _graphs(x, y, train, device):
    """Project word–section–word paths in the true pairing and every nonzero cyclic shift."""
    left, a, f = _incidence(x, train, device)
    right, b, g = _incidence(y, train, device)
    index = torch.arange(len(train), device=device)
    shifts = (index[:, None] + index[None, :]) % len(train)
    graphs = a @ b.T[shifts]
    excess = graphs - graphs.mean(0)
    frequency = torch.exp(-(f[:, None] - g[None, :]).abs())

    def predict(source, target):
        i = torch.tensor([left.get(t, 0) for t in source], device=device)
        j = torch.tensor([right.get(t, 0) for t in target], device=device)
        graph = excess[:, i[:, None], j]
        freq = frequency[i[:, None], j]
        position = torch.as_tensor(-5 * align.relative_distance(len(i), len(j)), device=device)
        combined = graph + position + .25 * freq
        return dict(position=position, frequency=freq, graph=graph[0], position_frequency=position + .25 * freq,
                    graph_position=graph[0] + position, combined=combined[0], shuffled=combined[1:])

    return predict, left, right


def _credits(scores, mask):
    winners = scores >= scores.amax(-1, keepdim=True) - TOL
    return ((winners & mask).sum(-1).double() / winners.sum(-1)).reshape(-1, len(mask)).mean(0)


def _section(predictions, links, device):
    m, n = predictions["combined"].shape
    mask = np.zeros((m, n), dtype=bool)
    for i, targets in links.items():
        if not 0 <= i < m or not targets or any(j < 0 or j >= n for j in targets):
            raise ValueError("Invalid editorial link")
        mask[i, list(targets)] = True
    gold = torch.as_tensor(mask, device=device)
    credits = {k: _credits(scores, gold) for k, scores in predictions.items()}
    credits["chance"] = gold.double().mean(1)
    values = torch.stack(list(credits.values())).sum(1).cpu().tolist()
    return dict(zip(credits, values, strict=True))


def _nomination(scores, section, source, target, counts):
    """Choose a supported graph-dependent change, before seeing any editorial links."""
    if len(target) < 2:
        return None
    values, indices = scores["combined"].topk(2, dim=1)
    gap = values[:, 0] - values[:, 1]
    winner = indices[:, :1]
    gap = gap.masked_fill(scores["graph"].gather(1, winner).squeeze(1) <= TOL, 0)
    for key in ("position", "position_frequency"):
        base = scores[key]
        gap = gap.masked_fill(base.gather(1, winner).squeeze(1) >= base.amax(1) - TOL, 0)
    i = int(gap.argmax())
    if gap[i] <= TOL:
        return None
    j = int(winner[i, 0])
    support = [counts[0][source[i]], counts[1][target[j]]]
    if not all(support):
        raise ValueError("An unsupported path cannot promote a winner")
    return dict(section=section, source_index=i, target_index=j, train_support=support, candidates=len(target),
                score=float(values[i, 0]), margin=float(gap[i]), graph=float(scores["graph"][i, j]))


def _review(top, data, direction):
    if top is None:
        return
    s, t = direction
    k, i, j = top["section"], top["source_index"], top["target_index"]
    for stream, field, idx in ((s, "source", i), (t, "target", j)):
        form = data.forms[stream][data.texts[stream][k][idx]]
        top[field+"_form"] = form
        top[field+"_uid"] = f"word:rosetta:{stream}:" + fingerprint([form])[:24]
    gold = data.gold.get((s, t, k), {}).get(i)
    position = -align.relative_distance(len(data.texts[s][k]), len(data.texts[t][k]))[i]
    top.update(credit=int(j in gold) if gold else None, position_credit=align.credit(position, gold) if gold else None)


def _links(texts, gold, direction, arm, device):
    source, target = direction
    x, y = texts[source], texts[target]
    ids = x.keys() & y.keys()
    folds, identities, tested = [], [], set()
    eligible = linked = seen_source = seen_target = training = 0
    totals = Counter()
    top = None
    for fold in range(align.FOLDS):
        train, held = align.partition(ids, fold, arm)
        if set(train).intersection(held) or tested.intersection(held) or len(set(train)) != len(train):
            raise ValueError("Section leakage in Rosetta folds")
        tested.update(held)
        training += len(train)
        predict, left, right = _graphs(x, y, train, device)
        counts = [Counter(t for k in train for t in side[k]) for side in (x, y)]
        sections = []
        for k in held:
            scores = predict(x[k], y[k])
            proposed = _nomination(scores, k, x[k], y[k], counts)
            if proposed and (top is None or proposed["margin"] > top["margin"] + TOL):
                top = proposed
            links = gold.get((source, target, k), {})
            credit = _section(scores, links, device)
            identities.append(repr((k, x[k], y[k], [(i, sorted(t)) for i, t in sorted(links.items())])))
            eligible += len(x[k])
            linked += len(links)
            seen_source += sum(x[k][i] in left for i in links)
            seen_target += sum(any(y[k][j] in right for j in positives) for positives in links.values())
            totals.update(credit)
            sections.append(dict(section=k, queries=len(links), candidates=len(y[k]), credit=credit))
        folds.append(dict(train=train, held=held, shifts=len(train)-1, sections=sections))
    if tested != ids or not linked:
        raise ValueError("Rosetta evaluation lacks section coverage or gold queries")
    stamp = fingerprint([direction, *identities])
    rows = []
    for key, hits in totals.items():
        row = dict(dataset="rosetta-" + direction, method=key, metric="top1", n=linked,
                   train_n=training, eval_sha256=stamp, value=hits / linked, status="COMPLETE")
        if key == "combined":
            row["control"] = "position"
        rows.append(row)
    rows.append(dict(rows[0], method="metadata", value=None, status="BLOCKED_DATA",
                     reason="A single decree provides no varying object, site or period cue"))
    return rows, dict(folds=folds, top=top, eligible=eligible, linked=linked, seen_source=seen_source,
                      seen_positive=seen_target, eval_sha256=stamp, top1={k: v / linked for k, v in totals.items()})


def _rosetta(path, arm, device):
    _, strict, _ = corpus.load(path)
    rows, directions = [], {}
    for s, t in permutations("HDG", 2):
        summary, directions[s+t] = _links(strict.texts, strict.gold, s+t, arm, device)
        _review(directions[s+t]["top"], strict, s+t)
        rows.extend(summary)
    return rows, dict(directions=directions, xml_sha256=corpus.XML_SHA256, bracket_filter=True, selected_fraction=.5)


def run(phase, data, arm, device, stage):
    if phase not in ("P108", "P111") or arm not in align.ARMS:
        raise ValueError("Expected a structural profile or masked alignment arm")
    with torch.inference_mode():
        rows, audit = _profiles(data, arm, device) if phase == "P108" else _rosetta(data["rosetta"], arm, device)
    json_write(stage / f"{phase.lower()}.json", dict(arm=arm, scope="development", reserved_test_evaluated=False, **audit))
    return rows
