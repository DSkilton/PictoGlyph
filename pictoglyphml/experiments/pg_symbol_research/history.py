"""P43–P45. Forecast a hidden inscription's sign frequencies from documented context."""
from collections import Counter, defaultdict
from html import escape
from math import log
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np

from ..pg_context_learning.attribution import _interval
from ..pg_context_learning.study import cohort
from ..pg_contextual_research import isicily
from ..pg_contextual_research.comparisons import write_records
from ..pg_integrated_research import networks, routes
from ..pg_integrated_research.design import fingerprint


def _cohorts(data, arm):
    rows = data["sicily-greek"]
    ids = [key for r in rows for key in r["ids"]]
    if len(ids) != len(set(ids)) or any(not r["ids"] or r["language"] != "grc" for r in rows):
        raise ValueError("Expected unique Greek editions")
    train, val = cohort(data, "sicily-greek", arm)
    return tuple([r for r in part if r["date_basis"] == "origDate" and _interval(r)] for part in (train, val))


def _rotate(array):
    return np.roll(array, 1)


def _temporal(q, train):
    start = _interval(q)[0]
    last = np.array([_interval(r)[1] for r in train])
    eligible = np.flatnonzero(last < start)
    lag = start - last[eligible]
    recent = np.exp2(-lag / 150.)
    weights = {"all_past": np.ones(len(lag)), "recent_past": recent, "rotated_time": _rotate(recent)}
    info = dict(earlier_groups=len(lag), closest_lag_years=int(min(lag)) if len(lag) else None)
    return eligible, weights, len(set(lag)) > 1, info


def _coordinates(rows, snapshot):
    found = {}
    with ZipFile(snapshot) as archive:
        isicily._verified(archive)
        for r in rows:
            if r["region"].casefold() in {"", "sicily", "sicilia", "malta"}:
                continue
            points = set()
            for key in r["ids"]:
                root = ET.fromstring(archive.read(f"ISicily-{isicily.REVISION}/inscriptions/{key}.xml"))
                for node in root.iter():
                    node.tag = node.tag.rsplit("}", 1)[-1]
                points.add(networks._location(root))
            if None not in points and len(points) == 1:
                found[r["group"]] = points.pop()
    return found


def _contemporary(q, train, locations):
    origin = locations[q["group"]]
    by_site = defaultdict(list)
    start, end = _interval(q)
    for i, r in enumerate(train):
        point = locations[r["group"]]
        a, b = _interval(r)
        if (point != origin and r["region"].casefold() != q["region"].casefold()
                and a <= end and start <= b):
            by_site[point].append(i)
    return by_site


def _spatial(q, train, locations, transport=None):
    refs = _contemporary(q, train, locations)
    distances = transport[0] if transport else None
    origin = locations[q["group"]]
    sites = sorted(refs)
    km = np.array([networks._distance(distances[origin], distances[p]) if transport
                   else networks._distance(origin, p) for p in sites])
    proximity = np.exp2(-km / 50.)
    info = dict(other_sites=len(sites), distances_km=km.tolist(), sites=sites)
    if transport:
        connected = np.array([frozenset((origin, p)) in transport[1] for p in sites], dtype=bool)
        info.update(coastal=connected.tolist(), origin=origin)
        weights = {"distance": proximity, "distance_route": proximity * (1 + connected),
                   "rotated_route": proximity * (1 + _rotate(connected))}
        supported = connected.any() and not connected.all()
    else:
        weights = {"all_sites": np.ones(len(sites)), "nearby": proximity, "rotated_space": _rotate(proximity)}
        supported = len(set(km)) > 1
    counts = np.array([len(refs[p]) for p in sites], dtype=int)
    indices = [idx for p in sites for idx in refs[p]]
    return indices, {k: np.repeat(v / counts, counts) for k, v in weights.items()}, bool(supported), info


def _matched(q, train, locations, transport):
    places, edges = transport
    origin = locations[q["group"]]
    refs = _contemporary(q, train, locations)
    km = {p: networks._distance(places[origin], places[p]) for p in refs}
    linked = sorted(p for p in refs if frozenset((origin, p)) in edges)
    others = sorted(set(refs) - set(linked))
    indices, sides, matches = [], [], []
    for p in linked:
        controls = [c for c in others if km[c] > 0 and 2/3 <= km[p] / km[c] <= 1.5]
        if controls:
            c = min(controls, key=lambda s: abs(log(km[p] / km[s])))
            matches.append(dict(linked=p, control=c, km_linked=km[p], km_control=km[c]))
            for point, side in [(p, 1), (c, 0)]:
                indices.extend(refs[point])
                sides.extend([(side / len(refs[point]), (1-side) / len(refs[point]))] * len(refs[point]))
    weights = dict(zip(("linked", "matched"), np.asarray(sides).reshape(-1, 2).T))
    return indices, weights, bool(matches), dict(origin=origin, pairs=matches)


def _matrix(rows, alphabet):
    matrix = np.zeros((len(rows), len(alphabet)))
    for i, r in enumerate(rows):
        for token, n in Counter(r["tokens"]).items():
            if token in alphabet:
                matrix[i, alphabet[token]] = n / len(r["tokens"])
    return matrix


def _predict(design, training, validation, device):
    if device == "cpu":
        predicted = design @ training
        return predicted, np.minimum(predicted, validation).sum(axis=-1)
    import torch
    with torch.inference_mode():
        weights, profiles, targets = [torch.as_tensor(m, device=device) for m in (design, training, validation)]
        predicted = weights @ profiles
        return predicted.cpu().numpy(), torch.minimum(predicted, targets).sum(dim=-1).cpu().numpy()


def _study(name, train, val, device, stage, context, methods):
    alphabet = {k: i for i, k in enumerate(sorted({t for r in train for t in r["tokens"]}))}
    training = _matrix(train, alphabet)
    design = np.zeros((len(methods), len(val), len(train)))
    audit = []
    for j, q in enumerate(val):
        indices, weights, supported, info = context(q, train)
        for i, key in enumerate(methods):
            values = weights[key]
            if len(values):
                np.add.at(design[i, j], indices, values / values.sum())
        audit.append(dict(group=q["group"], interval=[q["date_min"], q["date_max"]], locality=q["region"],
                          informative=supported, reference_groups=len(set(indices)), **info))
    validation = _matrix(val, alphabet)
    predictions, scores = _predict(design, training, validation, device)
    for j, row in enumerate(audit):
        row["observed"] = dict(Counter(val[j]["tokens"]))
        row["methods"] = {method: dict(overlap=float(scores[i, j]),
                                          predicted={k: float(p) for k, p in zip(alphabet, predictions[i, j]) if p})
                          for i, method in enumerate(methods)}
    write_records(stage / f"{name}.jsonl", audit)
    identity = fingerprint([repr((r["group"], r["ids"], r["tokens"], _interval(r), r["region"])) for r in val])
    supported = sum(r["informative"] for r in audit)
    abstentions = sum(not r["reference_groups"] for r in audit)
    result = []
    for i, key in enumerate(methods):
        info = dict(dataset=name, method=key, n=len(val), train_n=len(train), eval_sha256=identity,
                    supported=supported, abstentions=abstentions)
        if supported >= 2:
            result.append(dict(info, metric="profile_overlap", value=float(scores[i].mean())))
        else:
            result.append(dict(info, metric="profile_overlap", status="BLOCKED_DATA", value=None,
                               reason="Fewer than two validation groups with contrasting reference weights"))
        if val:
            result.append(dict(info, metric="contrast_coverage", value=supported / len(val)))
    return result


def _atlas(train, stage, places=None):
    groups = defaultdict(list)
    for r in train:
        if places is None:
            a, b = _interval(r)
            first, last = (a - 1) // 200, (b - 1) // 200
            if first != last:
                continue
            key = first
        else:
            key = (r["region"], places[r["group"]])
        groups[key].append(r)
    if places is None:
        title = "P43 · Greek letters by recorded period"
        note = "Only dates falling wholly within one 200-year period are shown. The prediction task uses the original intervals."
    else:
        title = "P44 · Greek letters by recorded locality"
        note = "Each row represents a catalogue locality and coordinate pair. All eligible periods are pooled for this display."
    included = sum(map(len, groups.values()))
    page = [f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{title}</title>
<style>
body{{background:#f6f6ef;color:#123b38;font:1rem/1.5 system-ui;margin:2rem auto;padding:0 1rem;max-width:75rem}}
h1{{font:2rem Georgia,serif}}div{{overflow:auto;max-height:68vh}}table{{border-spacing:0;font-variant-numeric:tabular-nums}}
th,td{{padding:.4rem;border:1px solid #fff;text-align:center;font-size:.85rem}}th{{background:#e2eae0}}
th:first-child{{position:sticky;left:0;text-align:left;max-width:9rem;overflow-wrap:anywhere}}
thead th{{position:sticky;top:0;z-index:1;font-size:1rem}}thead th:first-child{{z-index:2}}
</style><main><h1>{title}</h1>
<p>Training only · {included:,} of {len(train):,} dated input groups displayed. {note}</p>
<p>Each percentage counts groups containing the letter at least once. N gives the total groups in each row.
Darker cells show higher proportions. A dash means no attestation in that sample.
Use caution with small counts and unequal survival of texts. Scroll across to see every letter.</p>"""]
    alphabet = sorted({t for rows in groups.values() for r in rows for t in r["tokens"]})
    page.append('<div tabindex="0"><table><thead><tr><th>Context</th><th>N</th>')
    page.extend(f'<th>{escape(t)}</th>' for t in alphabet)
    page.append('</tr></thead><tbody>')
    evidence = []
    for key, rows in sorted(groups.items()):
        if places is None:
            label = f"{1+200*key}–{200*(key+1)} CE" if key >= 0 else f"{-200*key}–{1-200*(key+1)} BCE"
        else:
            label = f"{key[0]} ({key[1][0]:.3f}, {key[1][1]:.3f})"
        counts = Counter(t for r in rows for t in set(r["tokens"]))
        page.append(f'<tr><th scope="row">{escape(label)}</th><td>{len(rows)}</td>')
        for sign in alphabet:
            n = counts[sign]
            share = n / len(rows)
            evidence.append(dict(context=label, sign=sign, attesting=n, groups=len(rows), proportion=share))
            shown = f"{share:.1%}" if n else "–"
            colour = "white" if share >= .65 else "#072c27"
            page.append(f'<td title="{n}/{len(rows)}" style="background:rgba(0,85,68,{share:.4f});color:{colour}">{shown}</td>')
        page.append('</tr>')
    page.append('</tbody></table></div><p>I.Sicily · J. Prag and contributing editors, Oxford · '
                '<a href="https://doi.org/10.5281/zenodo.2556743">Greek editions</a> · '
                '<a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a> · Normalised and grouped.</p></main></html>')
    (stage / "evidence.html").write_text("".join(page), encoding="utf-8")
    write_records(stage / "training-attestations.jsonl", evidence)


def p43(data, arm, device, stage):
    train, val = _cohorts(data, arm)
    _atlas(train, stage)
    return _study("sicily-greek-time", train, val, device, stage, _temporal, ("all_past", "recent_past", "rotated_time"))


def p44(data, arm, device, stage):
    train, val = _cohorts(data, arm)
    locations = _coordinates(train + val, data["snapshot"])
    train, val = ([r for r in rows if r["group"] in locations] for rows in (train, val))
    _atlas(train, stage, locations)
    return _study("sicily-greek-space", train, val, device, stage, lambda q, t: _spatial(q, t, locations),
                  ("all_sites", "nearby", "rotated_space"))


def p45(data, arm, device, stage):
    train, val = _cohorts(data, arm)
    transport = routes._routes(data["orbis"])
    with ZipFile(data["snapshot"]) as archive:
        isicily._verified(archive)
        mapping = {r["group"]: routes._site(r, transport[0], archive) for r in train + val}
    train, val = ([r for r in part if mapping[r["group"]] is not None] for part in (train, val))
    results = _study("sicily-greek-routes", train, val, device, stage, lambda q, t: _spatial(q, t, mapping, transport),
                     ("distance", "distance_route", "rotated_route"))
    return results + _study("sicily-greek-matched", train, val, device, stage, lambda q, t: _matched(q, t, mapping, transport),
                            ("matched", "linked"))
