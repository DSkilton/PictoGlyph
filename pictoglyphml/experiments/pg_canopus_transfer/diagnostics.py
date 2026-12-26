"""Describe formula overlap and separate recurrence of sign strings across the two decrees."""

import json
import random
import unicodedata
from statistics import fmean

from ..pg_rosetta_research import signs
from .model import normalise
from .sources import BASE


def longest(text, lines):
    for width in range(len(text), 0, -1):
        fragments = {text[i:i+width] for i in range(len(text)-width+1)}
        matches = {frag: [i for i, line in lines.items() if frag in line] for frag in sorted(fragments)}
        if any(matches.values()):
            return width, {k: v for k, v in matches.items() if v}
    return 0, {}


def sign_check(xml):
    lines, _ = signs.decode(xml)
    source = json.loads((BASE/"snippets.json").read_text(encoding="utf-8"))
    rows = []
    for sample in source["samples"]:
        text = sample["signs"]
        if not text or any(not 0x13000 <= ord(c) < 0x13500 for c in text):
            raise ValueError("Invalid hieroglyphs")
        if sample["codes"].split() != [unicodedata.name(c).split()[-1] for c in text]:
            raise ValueError("Gardiner codes disagree with signs")
        width, hits = longest(text, lines)
        rng = random.Random("canopus-" + text)
        draws = ["".join(rng.sample(text, len(text))) for _ in range(999)]
        counts = sum(longest(t, lines)[0] >= width for t in draws)
        rows.append({**sample, "length": len(text), "longest": width, "hits": hits,
                     "reorders_at_least": counts, "reorders": len(draws)})
    return rows


def shared_runs(data, ids, clauses):
    """Measure longest verbatim run after orthography mapping, within a Rosetta section."""
    result = {c.key: {} for c in clauses}
    for lang in "DG":
        docs = [tuple(normalise(data.forms[lang][k], lang) for k in data.texts[lang][i]) for i in ids]
        pool = {c.key: tuple(normalise(t, lang) for t in (c.demotic if lang == "D" else c.greek["kom"])) for c in clauses}
        for k, tokens in pool.items():
            result[k][lang] = 0
        for width in range(1, max(map(len, pool.values()))+1):
            windows = {doc[i:i+width] for doc in docs for i in range(len(doc)-width+1)}
            pool = {k: t for k, t in pool.items() if any(t[i:i+width] in windows for i in range(len(t)-width+1))}
            if not pool:
                break
            for k in pool:
                result[k][lang] = width
    return result


def sensitivity(overlap, predictions):
    """Keep the complete candidate pool and slice queries after scoring."""
    output = []
    for direction in ("DG", "GD"):
        rows = [r for r in predictions if r["cohort"] == "kom-all" and r["arm"] == "full" and r["direction"] == direction]
        for shared in (False, True):
            ids = {k for k, runs in overlap.items() if (max(runs.values()) >= 4) == shared}
            if ids:
                metrics = {m: fmean(r["top1"] for r in rows if r["method"] == m and r["id"] in ids)
                           for m in ("length", "combined", "linked")}
                output.append({"direction": direction, "shares_four": shared, "n": len(ids), **metrics})
    return output
