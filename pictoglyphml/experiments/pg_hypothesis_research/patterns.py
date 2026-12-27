"""Object-level ending checks and predictive templates from anonymous training sequences."""
from collections import defaultdict
from math import comb

import numpy as np

from ..pg_extended_research.common import json_write
from ..pg_integrated_research.design import fingerprint
from ..pg_semantic_discovery import arithmetic, structure
from ..pg_sign_investigation import aegean

TARGET = ("P122", "P385")
DRAWS = 1999


def _panel(dataset, train, held, n):
    if {g for g, _ in train} & {g for g, _ in held}:
        raise ValueError("Shared parent")
    return dict(dataset=dataset, train_n=len(train), n=n, eval_sha256=fingerprint([repr(x) for x in held]))


def _results(common, specs, scores, reason=""):
    rows = []
    for metric, name, control in specs:
        for label in (name, control):
            row = dict(common, method=label, metric=metric, value=None if reason else scores[label])
            if label == name:
                row.update(control=control)
            if reason:
                row.update(status="BLOCKED_DATA", reason=reason)
            rows.append(row)
    return rows


def _swaps(held, draws):
    parents, blocks = defaultdict(list), defaultdict(list)
    for i, (group, _) in enumerate(held):
        parents[group].append(i)
    for indices in parents.values():
        indices.sort(key=lambda i: len(held[i][1]))
        blocks[tuple(len(held[i][1]) for i in indices)].append(indices)
    rng = np.random.default_rng(7901)
    donors = np.tile(np.arange(len(held)), (draws+1, 1))
    for block in blocks.values():
        donor = rng.permuted(np.tile(np.arange(len(block)), (draws, 1)), axis=1)
        donors[1:, np.ravel(block)] = np.asarray(block)[donor].reshape(draws, -1)
    return donors


def _counts(pairs, parents, candidates, recurrent, device):
    import torch
    ids = torch.as_tensor(parents, device=device)
    ending = torch.as_tensor(pairs, device=device)
    same = ending[:, :, None] == ending[:, None, :]
    earlier = (ids[:, None] == ids[None, :]).tril(-1)
    first = ~(same & earlier).any(2)
    peak = (same & first[:, None, :]).sum(2).amax(1)
    codes = torch.as_tensor(candidates, device=device)
    hits = ending[:, :, None] == codes
    counts = (hits & first[:, :, None]).sum(1)
    any_match = hits[:, :, :recurrent].any(2)
    pooled = (any_match & ~(earlier & any_match[:, None, :]).any(2)).sum(1)
    return counts.cpu().numpy(), peak.cpu().numpy(), pooled.cpu().numpy()


def _conditional_target(held):
    if len(set(g for g, _ in held)) < len(held):
        return None
    lengths = defaultdict(list)
    for _, word in held:
        lengths[len(word)].append(word)
    pmf = np.ones(1)
    for words in lengths.values():
        n = len(words)
        a = sum(w[-2] == TARGET[0] for w in words)
        b = sum(w[-1] == TARGET[1] for w in words)
        mass = [comb(a, i) * comb(n-a, b-i) / comb(n, b) for i in range(min(a, b) + 1)]
        pmf = np.convolve(pmf, mass)
    observed = sum(w[-2:] == TARGET for _, w in held)
    return dict(observed=observed, expected=float(pmf @ np.arange(len(pmf))),
                single_pair_tail=float(pmf[observed:].sum()), probability_by_count=pmf.tolist())


def _terminal_observations(train, held):
    for group, word in train:
        if word == TARGET:
            yield dict(subject="P122–P385", claim="The pair occurs as a complete retained run", split="train",
                       relation="supports", group=group, detail="Two signs in catalogue order",
                       alternative="Damage or editorial segmentation can shorten a sequence.")
    for index, (group, word) in enumerate(held):
        detail = f"Validation run {index+1} · {'–'.join(word)}"
        if word[-1] == TARGET[-1]:
            yield dict(subject="P122–P385", claim="Runs closing with P385 have P122 immediately before it", group=group,
                       relation="supports" if word[-2:] == TARGET else "challenges", detail=detail,
                       alternative="The signs may be frequent near the end independently.")
        if word[0] == "P324":
            yield dict(subject="P324 → P385", claim="Runs opening with P324 close with P385", group=group,
                       relation="supports" if word[-1] == "P385" else "challenges", detail=detail,
                       alternative="A recurring ending can explain this overlap without an opening rule.")


def _terminals(train, held, device, stage, draws=DRAWS):
    train = [(g, w) for g, w in train if len(w) >= 2]
    held = [(g, w) for g, w in held if len(w) >= 3]
    parents = {g: i for i, g in enumerate(dict.fromkeys(g for g, _ in held))}
    common = _panel("indus-terminals", train, held, len(parents))
    specs = [("parent_rate", "target", "block_shuffle"), ("trained_rate", "recurrent", "recurrent_shuffle")]
    path = stage / "p79-indus-terminals.json"
    observed = defaultdict(set)
    for group, word in train:
        observed[word[-2:]].add(group)
    trained = sorted(pair for pair, groups in observed.items() if len(groups) >= 2)
    candidates = trained + ([] if TARGET in trained else [TARGET])
    audit = dict(validation=held, target=TARGET, target_in_training_screen=TARGET in trained,
                 standalone_train=sorted({g for g, word in train if word == TARGET}),
                 held_ending_p385=sorted({g for g, w in held if w[-1] == "P385"}),
                 held_opening_p324=sorted({g for g, w in held if w[0] == "P324"}),
                 held_p324_p385=sorted({g for g, w in held if w[0] == "P324" and w[-1] == "P385"}),
                 training_pairs=len(trained), observations=list(_terminal_observations(train, held)),
                 note="P71 supplied the lead from these same validation objects. All tests are exploratory.")
    if len(parents) < 2 or len({g for g, _ in train}) < 2:
        json_write(path, audit)
        return _results(common, specs, {}, "Need two eligible objects in each partition")
    codes = {}

    def pair_id(pair):
        return codes.setdefault(pair, len(codes))

    candidate_ids = [pair_id(pair) for pair in candidates]
    owners = [parents[g] for g, _ in held]
    matrix = np.array([[pair_id((donor[-2], word[-1])) for _, donor in held] for _, word in held])
    donors = _swaps(held, draws)
    blocks = matrix[np.arange(len(held)), donors]
    rng = np.random.default_rng(7902)
    interior = np.stack([rng.choice([pair_id((x, w[-1])) for x in w[1:-1]], size=draws) for _, w in held], axis=1)
    counts, peak, pooled = _counts(np.vstack([blocks, interior]), owners, candidate_ids, len(trained), device)
    audit.update(exact_target_blocks=_conditional_target(held),
                 draws_per_control=draws, mobile_slots=int((donors != donors[0]).any(0).sum()),
                 eligible_objects=len(parents), candidates=[], overlap=sorted({g for g, w in held if
                     w[0] == "P324" and w[-2:] == TARGET}))
    for j, pair in enumerate(candidates):
        n = int(counts[0, j])
        item = dict(pair=pair, training_groups=sorted(observed[pair]),
                    held_groups=sorted({g for g, w in held if w[-2:] == pair}), hits=n)
        for name, section in (("blocks", slice(1, draws+1)), ("interior", slice(draws+1, None))):
            null = counts[section, j]
            item[name] = dict(expected=float(null.mean()), variable=bool(np.any(null != n)),
                              tail=float((1 + (null >= n).sum()) / (draws+1)),
                              max_tail=float((1 + (peak[section] >= n).sum()) / (draws+1)))
        audit["candidates"].append(item)
    target = audit["candidates"][candidates.index(TARGET)]
    scores = dict(target=target["hits"]/len(parents), block_shuffle=target["blocks"]["expected"]/len(parents),
                  recurrent=int(pooled[0])/len(parents), recurrent_shuffle=float(pooled[1:draws+1].mean())/len(parents))
    json_write(path, audit)
    return _results(common, specs, scores)


def _keys(stem):
    return ("first", stem[0]), ("near", stem[-1]), ("both", stem[0], stem[-1])


def _learn(train):
    evidence = defaultdict(lambda: defaultdict(set))
    for group, word in train:
        stem, answer = word[:-1], word[-1]
        for key in ((), *_keys(stem)):
            evidence[key][answer].add((group, stem))
    return evidence


def _votes(cases, omit):
    usable = [(g, stem) for g, stem in cases if stem != omit]
    return len({g for g, _ in usable}), len({stem for _, stem in usable})


def _scores(evidence, stems, device):
    import torch
    names = list(evidence[()])
    index = {x: i for i, x in enumerate(names)}
    matrix = np.zeros((len(stems), 4, len(names)), dtype=np.float64)
    for i, stem in enumerate(stems):
        for j, key in enumerate(((), *_keys(stem))):
            for answer, cases in evidence.get(key, {}).items():
                parents, bases = _votes(cases, stem)
                if j == 0 or min(parents, bases) >= 2:
                    matrix[i, j, index[answer]] = parents
    counts = torch.as_tensor(matrix, device=device)
    freq = counts[:, 0]
    prior = freq / freq.sum(1, keepdim=True).clamp(min=1)
    votes = counts[:, 1:]
    mass = votes.sum(2, keepdim=True)
    mixture = (votes + 2 * prior[:, None, :]) / (mass + 2)
    pooled = (mixture * (mass > 0)).sum(1)
    final = torch.where(mass.sum(1) > 0, pooled, prior)
    return names, dict(templates=final.cpu().numpy(), frequency=prior.cpu().numpy()), matrix[:, 1:].sum((1, 2)) > 0


def _frame_examples(evidence, held, name):
    rules = []
    for key, endings in evidence.items():
        if not key:
            continue
        for answer, cases in endings.items():
            parents, bases = _votes(cases, None)
            if min(parents, bases) >= 2:
                rules.append(dict(cue=key, ending=answer, parents=parents, bases=bases))
    rules.sort(key=lambda r: (-r["parents"], -r["bases"], r["cue"], r["ending"]))
    checks, observations = [], []
    for rule in rules[:5]:
        key, answer = rule["cue"], rule["ending"]
        description = {"first": "Opening", "near": "Penultimate", "both": "Opening and penultimate"}[key[0]]
        subject = name + " · " + description + " " + " … ".join(key[1:]) + " → " + answer
        for i, (group, word) in enumerate(held):
            stem = word[:-1]
            if key not in _keys(stem) or min(_votes(evidence[key][answer], stem)) < 2:
                continue
            checks.append(dict(rule=rule, validation_index=i, match=word[-1] == answer))
            observations.append(dict(subject=subject, claim="This recurring frame predicts the final sign or label",
                                     group=group, relation="supports" if word[-1] == answer else "challenges",
                                     detail=f"Validation run {i+1} · {'–'.join(word)}",
                                     alternative="A common last sign or a repeated formula can produce this pattern."))
    return rules, checks, observations


def _frames(name, train, held, device, stage):
    train = [(g, w) for g, w in train if len(w) >= 3]
    held = [(g, w) for g, w in held if len(w) >= 3]
    common = _panel(name, train, held, len(held))
    specs = [("top1", "templates", "frequency")]
    path = stage / f"p80-{name}.json"
    audit = dict(training=train, validation=held, observations=[])
    if min(len({g for g, _ in part}) for part in (train, held)) < 2 or len({w[-1] for _, w in train}) < 2:
        json_write(path, audit)
        return _results(common, specs, {}, "Need two objects per split and two training endings")
    evidence = _learn(train)
    names, scores, active = _scores(evidence, [w[:-1] for _, w in held], device)
    rules, checks, observations = _frame_examples(evidence, held, name)
    audit.update(rules=rules, checked_examples=checks, observations=observations, scored=[], active=int(active.sum()))
    credits = defaultdict(list)
    for i, (group, w) in enumerate(held):
        record = dict(group=group, active=bool(active[i]))
        for method, values in scores.items():
            best = values[i].max()
            leaders = [names[j] for j in np.flatnonzero(values[i] >= best - 1e-12)] if best > 0 else []
            credit = 1/len(leaders) if w[-1] in leaders else 0.
            record[method] = dict(leaders=leaders, credit=credit)
            credits[method].append(credit)
        audit["scored"].append(record)
    json_write(path, audit)
    return _results(common, specs, {method: float(np.mean(v)) for method, v in credits.items()})


def _lists(rows, docs):
    for row in rows:
        for doc in docs.get(row["group"], ()):
            codes = {}
            for run in arithmetic._runs(doc, codes):
                labels = list(codes)
                yield row["group"], tuple(labels[entry.marker] for entry in run)


def run(phase, data, arm, device, stage):
    if phase == "P79":
        pairs = [list(structure._words(rows, None)) for rows in aegean.panels(data, "indus", arm)]
        return _terminals(*pairs, device, stage)
    if phase != "P80":
        raise ValueError("Unknown pattern phase")
    rows = []
    for script in ("indus", "linear-a", "linear-b"):
        parts = aegean.panels(data, script, arm)
        docs = aegean.sigla_docs(data["cache"]) if script == "linear-a" else None
        words = [list(structure._words(part, docs)) for part in parts]
        rows.extend(_frames(script + "-frames", *words, device, stage))
        if script == "linear-a":
            tablets = structure.tablets(data["cache"])
            lists = [list(_lists(part, tablets)) for part in parts]
            rows.extend(_frames("linear-a-lists", *lists, device, stage))
    return rows
