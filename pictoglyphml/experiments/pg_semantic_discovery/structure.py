"""P71–P72. Compare reusable edge strings and opening/closing patterns."""
import json
from collections import Counter, defaultdict
from itertools import groupby

import numpy as np

from ..pg_extended_research.common import json_write
from ..pg_integrated_research.design import fingerprint
from ..pg_sign_investigation import aegean, numbers


def _words(rows, docs):
    for row in rows:
        group = row["group"]
        if docs is None:
            for run in row["sequences"]:
                yield group, tuple(run)
        else:
            for doc in docs[group]:
                for word, block in groupby(doc["attestations"], key=lambda x: x["word"]):
                    items = list(block)
                    if word is not None and all(x["kind"] == "syllable" and aegean.sign(x) for x in items):
                        yield group, tuple(aegean.sign(x) for x in items)


def _extensions(train, val, side):
    independent, examples = defaultdict(set), defaultdict(set)
    for group, run in train:
        if len(run) == 2:
            independent[run].add(group)
    for group, run in val:
        if len(run) < 3:
            continue
        edge = run[:2] if side == "prefix" else run[-2:]
        if len(independent.get(edge, ())) >= 2:
            examples[edge, run].add(group)
    return [dict(standalone=edge, longer=run, training_groups=sorted(independent[edge]), held_groups=sorted(groups))
            for (edge, run), groups in sorted(examples.items(), key=lambda pair: (-len(pair[1]), pair[0]))]


def _edges(words, side, size):
    for group, word in words:
        if len(word) < size + 2:
            continue
        if side == "prefix":
            edge, stem = word[:size], word[size:]
            cue = stem[0]
        else:
            edge, stem = word[-size:], word[:-size]
            cue = stem[-1]
        yield group, stem, (cue,), edge


def tablets(cache):
    raw = json.loads(numbers.cached(cache, numbers.FILE, True, numbers.SOURCE).read_bytes())
    return numbers._tablets([{k: doc[k] for k in ("id", "support", "lines", "scribe", "findspot")} for doc in raw])


def entry(line):
    if len(line) >= 2 and numbers.INTEGER.fullmatch(line[-1]) and all(numbers.LABEL.fullmatch(t) for t in line[:-1]):
        return line[0], int(line[-1])


def _lists(rows, docs):
    for row in rows:
        for doc in docs.get(row["group"], []):
            lines = doc["lines"]
            for pos, line in enumerate(lines):
                heading = tuple(dict.fromkeys(t for t in line if t != "𐄁"))
                if not heading or not all(numbers.LABEL.fullmatch(t) for t in heading):
                    continue
                entries = []
                for following in lines[pos+1:]:
                    parsed = entry(following)
                    if parsed is None:
                        break
                    entries.append(parsed)
                if len(entries) < 3:
                    continue
                tally = [x[1] for x in entries]
                lead = next((i for i, x in enumerate(tally) if x != 1), len(tally))
                yield dict(group=row["group"], document=doc["id"], line=pos+1, heading=heading,
                           amounts=tally, last=entries[-1][0], leading_ones=lead,
                           exact=sum(tally[:-1]) == tally[-1],
                           after_ones=entries[lead][0] if 3 <= lead < len(entries) else None,
                           unit_sum=3 <= lead < len(entries) and tally[lead] == lead)


def _list_cases(lists):
    for q in lists:
        yield q["group"], None, q["heading"], (q["last"],)


def _run_cases(words):
    for group, run in words:
        if len(run) >= 3:
            yield group, None, (run[0],), (run[-1],)


def _families(train, held):
    parents, bases, examples = defaultdict(set), defaultdict(set), defaultdict(set)
    for group, stem, cue, target in train:
        parents[target].add(group)
        bases[target].add(stem if stem is not None else cue)
    for group, stem, cue, target in held:
        if target in parents and (stem if stem is not None else cue) not in bases[target]:
            examples[target].add(group)
    return [dict(edge=t, train_groups=sorted(parents[t]), distinct_bases=len(bases[t]),
                 examples=sorted(bases[t])[:6], new_base_validation_groups=sorted(examples[t]))
            for t in sorted(parents, key=lambda t: (-len(parents[t]), t))
            if len(parents[t]) >= 2 and len(bases[t]) >= 2]


def _scores(train, held, device):
    import torch
    names = {t: i for i, t in enumerate(dict.fromkeys(row[-1] for row in train))}
    by_cue, by_base = defaultdict(Counter), defaultdict(Counter)
    prior = Counter()
    for _, stem, cue, target in train:
        code = names[target]
        prior[code] += 1
        for c in cue:
            by_cue[c][code] += 1
        if stem is not None:
            by_base[stem][code] += 1

    def dense(hist):
        result = np.zeros(len(names), dtype=np.float64)
        for code, value in hist.items():
            result[code] = value
        return result

    base = dense(prior)
    visible, baseline = [], []
    for _, stem, cue, _ in held:
        removed = dense(by_base[stem])
        baseline.append(base - removed)
        visible.append(sum(dense(by_cue[c]) for c in cue) - removed)
    counts = torch.as_tensor(np.stack(visible), device=device)
    counts0 = torch.as_tensor(np.stack(baseline), device=device)
    prior = counts0 / counts0.sum(1, keepdim=True).clamp(min=1)
    votes = counts + 2 * prior
    return list(names), {"profile": votes.cpu().numpy(), "prior": prior.cpu().numpy()}


def _panel(name, train, held, device, stage, extra=None):
    train = list(dict.fromkeys(train))
    held = list(held)
    if {x[0] for x in train} & {x[0] for x in held}:
        raise ValueError("Shared parent")
    common = dict(dataset=name, train_n=len(train), n=len(held), metric="top1",
                  eval_sha256=fingerprint([repr(q) for q in held]))
    audit = dict(families=_families(train, held), validation=[], **(extra or {}))
    if name.endswith(("-headings", "-opening")):
        audit["formulas"] = _formulas(train, held)
    path = stage / (name + ".json")
    if any(len({x[0] for x in part}) < 2 for part in (train, held)) or len({x[-1] for x in train}) < 2:
        json_write(path, audit)
        return [dict(common, method=m, value=None, status="BLOCKED_DATA", reason="Need two objects per split and two training labels")
                for m in ("profile", "prior")]
    names, scores = _scores(train, held, device)
    credits = defaultdict(list)
    for i, (group, stem, cue, answer) in enumerate(held):
        record = dict(group=group, base=stem, cues=cue, target=answer)
        for method, matrix in scores.items():
            r = matrix[i]
            leaders = [names[k] for k in np.flatnonzero(r >= r.max()-1e-12)] if r.max() > 0 else []
            credit = 1/len(leaders) if answer in leaders else 0.
            record[method] = dict(winners=leaders, credit=credit)
            credits[method].append(credit)
        audit["validation"].append(record)
    json_write(path, audit)
    return [dict(common, method=method, value=float(np.mean(values))) for method, values in credits.items()]


def _formulas(train, held):
    pairs = defaultdict(set)
    for group, _, cue, target in train:
        for marker in cue:
            pairs[marker, target].add(group)
    records = []
    for (marker, target), parents in sorted(pairs.items()):
        if len(parents) < 2:
            continue
        checks = [(g, answer == target) for g, _, cues, answer in held if marker in cues]
        records.append(dict(opening=marker, closing=target, training_groups=sorted(parents), validation_n=len(checks),
                            confirmed=[g for g, hit in checks if hit], contradicted=[g for g, hit in checks if not hit]))
    return records


def _headings(train, val):
    def records(lists, token):
        return [x for x in lists if token in x["heading"] and x["leading_ones"] >= 3]
    out = []
    for token in sorted({t for x in train for t in x["heading"]}):
        seen = records(train, token)
        if len({x["group"] for x in seen}) < 2:
            continue
        matched = [x for x in seen if x["unit_sum"]]
        closers = sorted({x["after_ones"] for x in matched if
                         len({m["group"] for m in matched if m["after_ones"] == x["after_ones"]}) >= 2})
        out.append(dict(heading=token, recurrent_closers=closers, training=seen, validation=records(val, token)))
    return out


def run(phase, data, arm, device, stage):
    rows = []
    if phase == "P71":
        for name in ("linear-a", "linear-b", "indus"):
            docs = aegean.sigla_docs(data["cache"]) if name == "linear-a" else None
            parts = [list(_words(part, docs)) for part in aegean.panels(data, name, arm)]
            for side in ("prefix", "suffix"):
                for size in (1, 2):
                    train, val = [_edges(words, side, size) for words in parts]
                    extra = dict(extensions=_extensions(*parts, side)) if size == 2 else {}
                    rows += _panel(f"{name}-{side}{size}", train, val, device, stage, extra)
        return rows
    if phase != "P72":
        raise ValueError(phase)
    docs = tablets(data["cache"])
    train, val = [list(_lists(part, docs)) for part in aegean.panels(data, "linear-a", arm)]
    extra = dict(training_lists=train, validation_lists=val, unit_headings=_headings(train, val))
    rows += _panel("linear-a-headings", _list_cases(train), _list_cases(val), device, stage, extra)
    for name in ("linear-b", "indus"):
        train, val = [_run_cases(_words(part, None)) for part in aegean.panels(data, name, arm)]
        rows += _panel(name + "-opening", train, val, device, stage)
    return rows
