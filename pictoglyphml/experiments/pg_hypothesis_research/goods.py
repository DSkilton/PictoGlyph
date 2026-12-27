"""Quantity profiles and a separate transcription audit of candidate signs."""
import json
import re
import unicodedata
from collections import Counter, defaultdict

import numpy as np

from ..pg_extended_research.common import json_write
from ..pg_integrated_research.design import fingerprint
from ..pg_semantic_discovery import measures, known
from ..pg_sign_investigation import aegean, numbers


FOCUS = ("A610", "A574", "A618", "AB164", "A303")
BINS = ("1", "2–4", "5–9", "10–29", "30+")
DRAWS = 99


def _rows(dataset, metric, train, held, scores, reason=None):
    common = dict(dataset=dataset, metric=metric, n=len(held), train_n=len(train),
                  eval_sha256=fingerprint([repr(x) for x in held]))
    return [dict(common, method=method, value=value, **({"control": "shuffled"} if i == 0 else {}),
                 **(dict(status="BLOCKED_DATA", reason=reason) if reason else {}))
            for i, (method, value) in enumerate(scores.items())]


def _bucket(case):
    return int(np.searchsorted([1, 4, 9, 29], int(case.amount)))


def _profiles(train, device):
    """Give each parent containing a marker equal mass. Permute amounts within each object."""
    import torch

    markers, pairs, objects = {}, {}, defaultdict(list)
    for j, case in enumerate(train):
        pairs.setdefault((case.group, case.marker), len(pairs))
        markers.setdefault(case.marker, len(markers))
        objects[case.group].append(j)
    rng = np.random.default_rng(7701)
    bins = np.tile([_bucket(r) for r in train], (1 + DRAWS, 1))
    for ids in objects.values():
        bins[1:, ids] = rng.permuted(bins[1:, ids], axis=1)
    keys = torch.tensor([pairs[x.group, x.marker] for x in train], device=device)
    ids = torch.tensor([markers[m] for _, m in pairs], device=device)
    votes = torch.nn.functional.one_hot(torch.as_tensor(bins, device=device), len(BINS)).double()
    parent = votes.new_zeros((len(bins), len(pairs), len(BINS))).index_add_(1, keys, votes)
    counts = torch.bincount(ids)
    totals = votes.new_zeros((len(bins), len(markers), len(BINS))).index_add_(1, ids, parent / parent.sum(2, keepdim=True))
    profiles = (totals / counts[:, None]).cpu().numpy().round(12)
    return {m: (profiles[:, i], int(n)) for (m, i), n in zip(markers.items(), counts.tolist())}


def _rank(profile, exclude, reference, key):
    """Compare to category means after removing the queried form from the prototypes."""
    groups = defaultdict(list)
    for name, (values, _) in reference.items():
        if name != exclude and name in key:
            groups[key[name]].append(values)
    if profile is None or len(groups) < 2:
        return [], None, None
    roles = sorted(groups)
    basis = np.stack([np.mean(groups[r], axis=0) for r in roles], axis=1)
    similarities = np.sqrt(profile[:, None] * basis).sum(-1).round(12)
    return roles, similarities, np.array([len(groups[r]) for r in roles])


def _credit(scores, index):
    top = scores == scores.max(axis=-1, keepdims=True)
    return top[..., index] / top.sum(axis=-1)


def _leaders(scores, classes):
    return [s for s, score in zip(classes, scores) if score == max(scores)]


def _roles(train, held, profiles, stage):
    names = sorted({x.marker for x in held if x.marker in known.LOGOGRAMS})
    panel = [(s, known.LOGOGRAMS[s], sorted({x.group for x in held if x.marker == s})) for s in names]
    decisions, observations = [], []
    scores = defaultdict(list)
    for marker, truth, groups in panel:
        q, support = profiles.get(marker, (None, 0))
        roles, similarity, prior = _rank(q, marker, profiles, known.LOGOGRAMS)
        leaders = _leaders(similarity[0], roles) if roles else []
        if truth in roles:
            target = roles.index(truth)
            credits = _credit(similarity, target)
            baseline = float(_credit(prior, target))
        else:
            credits = np.zeros(1 + DRAWS)
            baseline = 0.
        scores["quantities"].append(float(credits[0]))
        scores["shuffled"].append(float(credits[1:].mean()))
        scores["role_frequency"].append(baseline)
        decisions.append(dict(marker=marker, training_objects=support, prototypes=roles, reference=truth, top=leaders,
                              credit=float(credits[0]), validation_groups=groups))
        relation = "inconclusive" if len(leaders) != 1 else "supports" if truth in leaders else "challenges"
        for group in groups:
            observations.append(dict(subject=marker, claim="Quantity profiles recover the Linear B reference class",
                                     relation=relation, group=group,
                                     detail=f"Shared form-level check. Nearest {', '.join(leaders) or 'unavailable'}, reference {truth}.",
                                     alternative="Counting practices and preservation may vary by archive."))
    reason = None if len({t for _, t, _ in panel}) >= 2 and any(x["top"] for x in decisions) else "Need two held classes and a supported query"
    values = {m: None if reason else float(np.mean(scores[m])) for m in ("quantities", "shuffled", "role_frequency")}
    json_write(stage / "p77-linear-b-roles.json", dict(queries=decisions, observations=observations, reason=reason,
               bins=BINS, training={k: v[0][0].tolist() for k, v in profiles.items()}, scores=values))
    return _rows("linear-b-roles", "top1", train, panel, values, reason)


def _amounts(train, held, profiles, reference, stage):
    review, observations = [], []
    for marker, (profile, count) in profiles.items():
        if count < 2:
            continue
        roles, scores, _ = _rank(profile, marker.split("+")[0], reference, known.LOGOGRAMS)
        candidates = _leaders(scores[0], roles) if roles else []
        review.append(dict(marker=marker, training_objects=count, distribution=profile[0].tolist(),
                           parallels=candidates, similarities=dict(zip(roles, scores[0].tolist())) if roles else {}))
        for group in sorted({x.group for x in train if x.marker == marker}):
            observations.append(dict(subject=marker, claim="Linear A count pattern resembles a Linear B profile",
                                     group=group, split="train", relation="inconclusive",
                                     detail=f"Nearest class across {count} training objects: {', '.join(candidates) or 'unavailable'}.",
                                     alternative="Counts alone cannot distinguish commodities from people, units or totals."))
    predictions = []
    reason = None if min(len({x.group for x in s}) for s in (train, held)) >= 2 else "Need two tablets per partition"
    values = dict(quantities=None, shuffled=None, frequency=None)
    if not reason:
        prior = np.bincount([_bucket(x) for x in train], minlength=len(BINS)) / len(train)
        credits, baseline = [], []
        for row in held:
            profile, n = profiles.get(row.marker, (np.zeros((1+DRAWS, len(BINS))), 0))
            estimate = ((profile * n + 2 * prior) / (n + 2)).round(12)
            credits.append(_credit(estimate, _bucket(row)))
            baseline.append(_credit(prior, _bucket(row)))
            top = _leaders(estimate[0], BINS)
            predictions.append(dict(**row._asdict(), top=top, parents=n))
            if n >= 2:
                outcome = "inconclusive" if len(top) != 1 else "supports" if BINS[_bucket(row)] in top else "challenges"
                observations.append(dict(subject=row.marker, claim="Past counts predict the next amount range",
                                         group=row.group, relation=outcome,
                                         detail=f"{row.document} row {row.row} · predicted {', '.join(top)}, observed {row.amount}.",
                                         alternative="Shared units or accounting scales may create similar quantities."))
        means = np.mean(credits, axis=0)
        values.update(quantities=float(means[0]), shuffled=float(means[1:].mean()), frequency=float(np.mean(baseline)))
    json_write(stage / "p77-linear-a-counts.json", dict(bins=BINS, validation=predictions, observations=observations,
               training_analogies=review, reason=reason, scores=values))
    return _rows("linear-a-counts", "top1", train, held, values, reason)


def _sign(ch):
    match = re.fullmatch(r"LINEAR A SIGN (AB?)([0-9]+)", unicodedata.name(ch, ""))
    if match and int(match[2]) < 700:
        return match[1] + str(int(match[2]))


def _glyphs(tablets, parents):
    """Keep direct Unicode numbers. Never infer a missing alignment using transliterations."""
    for group in sorted(parents):
        for doc in tablets.get(group, []):
            for row, line in enumerate((doc.get("glyphs") or "").splitlines(), 1):
                for col, glyph in enumerate(line):
                    marker = _sign(glyph)
                    if marker is None:
                        continue
                    following = line[col+1:col+2]
                    kind = unicodedata.name(following, "unknown") if following else "end"
                    integer = kind.startswith("AEGEAN NUMBER ")
                    clear = integer or bool(following and _sign(following)) or kind.startswith("AEGEAN WORD SEPARATOR")
                    yield dict(group=group, document=doc["id"], row=row, offset=col+1, marker=marker,
                               next_kind=kind, integer=integer if clear else None)


def _external(train, held, device, stage):
    if {r.group for r in train} & {r["group"] for r in held}:
        raise ValueError("Repeated training tablet")
    checked = [x.copy() for x in held if x["integer"] is not None and x["marker"] != "AB164"]
    frozen = [repr(x) for x in checked]
    truth = np.array([r["integer"] for r in checked], dtype=float)
    scores = dict(fraction_profile=None, shuffled=None, frequency=None)
    reason = None
    if min(*measures._parents(train), *(len({x["group"] for x in checked if x["integer"] == f}) for f in (True, False))) < 2:
        reason = "Need two training and two validation objects per outcome"
    else:
        ids, model, support = measures._profiles(train, device)
        ranked = model[:, [ids.get(x["marker"], len(ids)) for x in checked]]
        draws = [numbers._ap(truth, row) for row in ranked]
        scores.update(fraction_profile=draws[0], shuffled=float(np.mean(draws[1:])), frequency=float(truth.mean()))
        for i, item in enumerate(checked):
            item.update(score=float(ranked[0, i]), train_objects=int(support[ids.get(item["marker"], -1)]))
    json_write(stage / "p78-integer-positions.json", dict(decisions=checked, scores=scores, reason=reason, observations=[]))
    return _rows("linear-a-integer-adjacency", "average_precision", train, frozen, scores, reason)


def _concordance(docs, tablets, parents):
    diagnostic = []
    for group in sorted(parents):
        for doc in docs[group]:
            occurrences = Counter(item.get("sign") for item in doc["attestations"] if aegean.sign(item) == "AB164")
            if not occurrences:
                continue
            for other in tablets.get(group, ()):
                if doc["id"].replace(" ", "") == other["id"]:
                    glyphs = other.get("glyphs") or ""
                    tally = {s: glyphs.count(unicodedata.lookup("LINEAR A SIGN " + s)) for s in ("AB164", "AB131A")}
                    diagnostic.append(dict(group=group, face=doc["id"], sigla_ab164=occurrences, gorila_counts=tally))
    return diagnostic


def _audit(docs, tablets, held, stage):
    summary, observations = [], []
    markers = set(FOCUS)
    parents = {r["group"] for r in held}
    cases = [x for x in _glyphs(tablets, parents) if x["marker"] in markers]
    aliases = defaultdict(set)
    for group in parents:
        for doc in docs[group]:
            for item in doc["attestations"]:
                if item["kind"] in ("syllable", "logogram") and aegean.sign(item) in markers:
                    aliases[aegean.sign(item)].add(item.get("sign", "unspecified"))
    for marker in FOCUS:
        rows = [r for r in cases if r["marker"] == marker]
        quarantined = marker == "AB164"
        count = Counter(x["integer"] for x in rows)
        summary.append(dict(marker=marker, quarantined=quarantined, held_sigla_labels=sorted(aliases[marker]),
                            objects=len({x["group"] for x in rows}), before_integer=count[True],
                            other_visible=count[False], unresolved=count[None]))
        for row in rows:
            ambiguous = quarantined or row["integer"] is None
            outcome = "inconclusive" if ambiguous else "supports" if row["integer"] else "challenges"
            note = "Ambiguous AB164 concordance. " if quarantined else ""
            observations.append(dict(subject=marker, claim="A visible integer follows the sign in GORILA",
                                     group=row["group"], relation=outcome,
                                     detail=f"{note}{row['document']} row {row['row']}, position {row['offset']}, next {row['next_kind']}.",
                                     alternative="Shared tablets and editorial choices can repeat the SigLA pattern."))
    other = {g for g in tablets if g not in docs}
    unmatched = [x for x in _glyphs(tablets, other) if x["marker"] in markers]
    json_write(stage / "p78-focus.json", dict(observations=observations, summary=summary, held=cases,
               ab164_unresolved=_concordance(docs, tablets, parents), unmatched_shelfmarks=unmatched,
               note="Unmatched shelfmarks require identity review. Excluded from metrics and graph."))


def run(phase, data, arm, device, stage):
    cache = data["cache"]
    a, validation = aegean.panels(data, "linear-a", arm)
    tablets = numbers._tablets(json.loads(numbers.cached(cache, numbers.FILE, True, numbers.SOURCE).read_bytes()))
    if phase == "P78":
        docs = aegean.sigla_docs(cache)
        train = [x for x in measures._signs(a, docs, True) if x.marker != "AB164"]
        _audit(docs, tablets, validation, stage)
        return _external(train, list(_glyphs(tablets, {x["group"] for x in validation})), device, stage)
    if phase != "P77":
        raise ValueError("Unexpected phase")
    b = aegean.panels(data, "linear-b", arm)
    raw = json.loads((cache / "damos-corpus.json").read_bytes())["documents"]
    documents = {"linear-b:" + str(r["trismegistos"]): r for r in raw}
    if len(raw) != len(documents):
        raise ValueError("Duplicate DĀMOS parent")
    b_train, b_held = ([r for r in measures._components(rows, documents) if r.marker in known.LOGOGRAMS] for rows in b)
    a_train, a_held = ([r for r in measures._amounts(rows, tablets) if not r.positive] for rows in (a, validation))
    reference = _profiles(b_train, device) if b_train else {}
    first = _roles(b_train, b_held, reference, stage)
    return first + _amounts(a_train, a_held, _profiles(a_train, device) if a_train else {}, reference, stage)
