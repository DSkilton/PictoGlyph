"""P123 · A separate evidence graph, blind neighbour rescoring and error review."""
import base64
from collections import Counter, defaultdict
from contextlib import closing
import json
from pathlib import Path
import sqlite3

import numpy as np

from ..pg_extended_research.common import csv_write, json_write, sha, verify

ALIASES = {
    "classical-hiragana": "hiragana", "litterarum": "latin",
    "early-aramaic": "aramaic", "syriac-estrangelo": "syriac",
}
P99_KEYS = {"latin", "hiragana", "greek", "syriac", "aramaic"}
UNICODE = {"devanagari": "Deva", "hebrew": "Hebr", "cyrillic": "Cyrl", "japanese-katakana": "Kana",
           "gujarati": "Gujr", "bengali": "Beng", "tifinagh": "Tfng", "armenian": "Armn",
           "korean": "Hang", "braille": "Brai", "tagalog": "Tglg", "grantha": "Gran", "n-ko": "Nkoo",
           "balinese": "Bali", "burmese-myanmar": "Mymr", "anglo-saxon-futhorc": "Runr"}


def links(graph, order):
    if graph is None:
        return {}
    path = graph / "registry.sqlite3"
    if graph.resolve() != graph or path.is_symlink() or any(Path(str(path)+s).exists() for s in ("-wal", "-journal")):
        raise ValueError("Use a closed P99 snapshot")
    verify(path, json.loads((graph / "checksums.json").read_bytes())["registry.sqlite3"])
    result = {}
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        for key in order:
            family = ALIASES.get(key, key)
            if family not in P99_KEYS and family not in UNICODE:
                continue
            uid = "pgkeys:script:" + family if family in P99_KEYS else "unicode:script:" + UNICODE[family]
            row = db.execute("SELECT n,label FROM node WHERE uid=? AND lower(kind)='script'", (uid,)).fetchone()
            if row:
                labels = db.execute("""SELECT DISTINCT node.label FROM edge JOIN node ON node.n=edge.b
                    WHERE edge.a=? AND lower(node.kind)='language' AND relation='writes' ORDER BY 1 LIMIT 12""", (row[0],))
                result[key] = dict(uid=uid, label=row[1], languages=[v[0] for v in labels])
    return result


def previous(rows):
    locations = {}
    for i, row in enumerate(rows):
        if row.get("sequence") and row.get("position") is not None:
            unit = row["parent"], row["sequence"], int(row["position"])
            if unit in locations:
                raise ValueError("Duplicate positions")
            locations[unit] = i
    return {i: locations[p, line, n-1] for (p, line, n), i in locations.items() if (p, line, n-1) in locations}


def topology(splits, info, registry):
    names = list(info["names"])
    family = [registry[k]["uid"] if k in registry else ALIASES.get(k, k) for k in names]
    mapping = [family.index(f) for f in family]
    graph = dict(scripts=registry, owner=[], family=mapping, order=names, nodes=[], edges={},
                 reference_only=True, scope="Local training counts. No script, sign or translation inferred from graph names.")
    for i, key in enumerate(names):
        _, labels = splits["train"][key]
        offset = len(graph["nodes"])
        counts = Counter(labels.tolist())
        for j, token in enumerate(info["tokens"][key]):
            graph["nodes"].append(dict(token=token, alphabet=key, n=counts[j]))
            graph["owner"].append(i)
        after = defaultdict(Counter)
        for b, a in previous(info["records"]["train"][key]).items():
            after[int(labels[a]) + offset][str(int(labels[b]) + offset)] += 1
        for src, links in after.items():
            graph["edges"][str(src)] = dict(links)
    return graph


def pairing(script, part, info, *, seed):
    rng = np.random.default_rng(seed)
    pairs = np.full(len(script), -1, dtype=int)
    natural = np.zeros(len(script), bool)
    for i, key in enumerate(info["names"]):
        ix = np.flatnonzero(script == i)
        rows = info["records"][part][key]
        if any(r.get("sequence") for r in rows):
            for b, a in previous(rows).items():
                pairs[ix[b]], natural[ix[b]] = ix[a], True
        elif len(ix) > 1:
            shuffled = rng.permutation(ix)
            pairs[shuffled] = np.roll(shuffled, 1)
    return pairs, natural


def rescore(probs, router, pairs, natural, graph, weight):
    result = probs.copy()
    family, owner = np.array(graph["family"]), np.array(graph["owner"])
    if weight:
        membership = (family[:, None] == family[None]).astype(np.float32)
        for start in range(0, len(probs), 1024):
            idx = np.arange(start, min(start+1024, len(probs)))
            idx = idx[pairs[idx] >= 0]
            hint = router[pairs[idx]] @ membership
            result[idx] *= (0.02 + hint[:, owner]) ** weight
            if graph["edges"]:
                for i in idx[natural[idx]]:
                    a = probs[pairs[i]].argmax()
                    counts = graph["edges"].get(str(a), {})
                    if counts:
                        for b, n in counts.items():
                            result[i, int(b)] *= (1 + 8 * n / (sum(counts.values())+4)) ** weight
        result /= result.sum(1, keepdims=True)
    return result


def panel(splits, info, part):
    pixels, owners, targets = [], [], []
    offset = 0
    for i, key in enumerate(info["names"]):
        x, y = splits[part][key]
        pixels.append(x)
        owners.append(np.full(len(x), i))
        targets.append(np.where(y < 0, -1, y+offset))
        offset += len(info["tokens"][key])
    return np.concatenate(pixels), np.concatenate(owners), np.concatenate(targets)


def _score(probs, y, base, mask=None):
    ix = np.ones(len(y), bool) if mask is None else mask
    n = int(ix.sum())
    if not n:
        return dict(n=0, top1=None, top3=None, fixed=0, broken=0)
    best = probs.argmax(1)
    good = (best == y) & ix
    cutoff = np.minimum(3, probs.shape[1])
    truth = probs[np.arange(len(y)), y.clip(min=0)]
    ahead = (probs > truth[:, None]) | ((probs == truth[:, None]) & (np.arange(probs.shape[1]) < y[:, None]))
    top3 = (truth > 0) & (ahead.sum(1) < cutoff) & (y >= 0) & ix
    return dict(n=n, top1=float(good.sum()/n), top3=float(top3.sum()/n),
                fixed=int((good & ~base).sum()), broken=int((~good & base & ix).sum()))


def _encoded(row):
    return base64.b64encode(row.tobytes()).decode("ascii")


def _examples(x, owner, y, pairs, natural, graph):
    samples = []
    for i, key in enumerate(graph["order"]):
        ix = np.flatnonzero(owner == i)
        sample = np.random.default_rng(123+i).choice(ix, min(6,len(ix)), replace=False)
        for j in sample:
            samples.append(dict(script=key, target=int(y[j]), tile=_encoded(x[j]),
                                neighbour=_encoded(x[pairs[j]]) if pairs[j] >= 0 else None, ordered=bool(natural[j])))
    return samples


def run(splits, info, stage, metrics, device, graph_path=None):
    from .model import infer
    print("P123 · matching context and damage controls on held-out signs", flush=True)
    graph = topology(splits, info, links(graph_path, metrics["order"]))
    graph["registry_sha256"] = sha(graph_path / "registry.sqlite3") if graph_path else None
    def predictions(part, seed):
        x, owner, y = panel(splits, info, part)
        p, _, r = infer(stage, x, device, method="chosen")
        pair, ordered = pairing(owner, part, info, seed=seed)
        return x, owner, y, p, r, pair, ordered
    _, owner, y, p, r, pair, ordered = predictions("calibration", 123)
    weights = 1 / np.bincount(owner)[owner]
    def utility(w):
        scores = rescore(p, r, pair, ordered, graph, w)
        return float(np.average(scores.argmax(1) == y, weights=weights))
    weight = max([0., .25, .5, 1., 2.], key=utility)
    threshold = float(np.quantile(p.max(1), .5))
    graph.update(weight=weight, threshold=threshold)
    del p, r
    x, owner, y, p, r, pair, natural = predictions("validation", 124)
    base = p.argmax(1) == y
    enriched = rescore(p, r, pair, natural, graph, weight)
    shuffled = np.full_like(pair, -1)
    ids = np.flatnonzero(pair >= 0)
    if len(ids):
        rand = np.random.default_rng(125)
        for trial in range(100):
            proposal = rand.permutation(pair[ids])
            if (proposal != ids).all():
                shuffled[ids] = proposal
                break
        else:
            raise ValueError("Cannot construct a context permutation free of self-links")
    control = rescore(p, r, shuffled, natural, graph, weight)
    result = dict(image=_score(p, y, base), context=_score(enriched, y, base), shuffled=_score(control, y, base),
                  high_score=_score(p, y, base, p.max(1) >= threshold))
    for label, mask in (("ordered", natural), ("simulated", (~natural) & (pair >= 0))):
        for name, scores in (("image",p), ("context",enriched), ("shuffled",control)):
            result[label+"_"+name] = _score(scores, y, base, mask)
    del control
    broken = x.copy().reshape(-1,24,24)
    broken[:, 8:16, 8:16] = 0
    damaged, _, _ = infer(stage, broken.reshape(-1,576), device, method="chosen")
    result["missing_centre"] = _score(damaged, y, base)
    json_write(stage / "graph.json", graph)
    json_write(stage / "context.json", result)
    json_write(stage / "examples.json", _examples(x, owner, y, pair, natural, graph))
    def decisions():
        for i, (target, image, context, damage) in enumerate(zip(y, p.argmax(1), enriched.argmax(1), damaged.argmax(1))):
            yield dict(index=i, source=graph["order"][owner[i]], target=target, image=image, context=context,
                       damage=damage, companion=pair[i], ordered=natural[i], score=round(float(p[i,image]), 7))
    csv_write(stage / "decisions.csv", decisions(), "index source target image context damage companion ordered score".split())
    return result
