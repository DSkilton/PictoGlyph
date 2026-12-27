"""P35 · provisional Canopus word choices. P36 · held-section Rosetta span ranking."""

import csv
from collections import Counter, defaultdict
from hashlib import sha256
from html import escape
from pathlib import Path
from statistics import fmean
from xml.etree import ElementTree as ET

import numpy as np

from ..pg_canopus_transfer import model, sources
from ..pg_context_learning import explain, roles
from ..pg_rosetta_research import align, corpus
from ..pg_rosetta_research.study import csv_file, save

ADDITIONS = Path(__file__).with_name("canopus-additions.csv")
PANEL_HASH = "a3782e86ec98d9a1a828062ddf72bc21c26b6688d11c1257deda203e8cf6fd9a"
ORIGINAL_HASH = "495b0f682e69a047323fecadea72be5d41456900da1b729f95fecbc2bb6b623d"
MAX_SPAN = 8


def _pinned_csv(path, checksum):
    if sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != checksum:
        raise ValueError(f"Changed provisional word panel {path.name}")
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def canopus_panel(clauses):
    """Two-way unique occurrence keys. Only token positions are needed by the scorer."""
    old = _pinned_csv(sources.BASE / "probes.csv", ORIGINAL_HASH)
    panel = [dict(row, panel="original") for row in old]
    index = {c.key: c for c in clauses}
    if len(index) != 40 or len(index) != len(clauses):
        raise ValueError("Expected 40 distinct Canopus passages")
    for row in _pinned_csv(ADDITIONS, PANEL_HASH):
        loc = index[row["id"]].evidence
        if (any(row[k] != loc[k] for k in ("tla_row", "section", "page"))
                or int(loc["kom_start"]) + int(row["g_offset"]) != int(row["kom_global"])
                or (row["tanis_global"] and not int(loc["tanis_start"]) <= int(row["tanis_global"]) < int(loc["tanis_end"]))):
            raise ValueError("Canopus annotation and passage references disagree")
        panel.append(dict(row, panel={"strong": "direct", "review": "contextual"}[row["provisional_confidence"]]))
    if Counter(r["panel"] for r in panel) != {"original": 29, "direct": 46, "contextual": 17}:
        raise ValueError("Unexpected annotation counts")
    for direction in ("DG", "GD"):
        roles._probes(clauses, panel, direction)
    return panel


def _review(clauses, panel, output):
    def highlight(tokens, pos):
        return " ".join(f"<mark>{escape(t)}</mark>" if i == pos else escape(t) for i, t in enumerate(tokens))

    index = {c.key: c for c in clauses}
    doc = ['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
           '<title>Canopus review</title><style>body{font:17px/1.55 system-ui;color:#153c38;margin:auto;max-width:50rem;padding:1rem}',
           'section{border-top:1px solid #bccdca;padding-bottom:1rem}mark{background:#ffe194}</style>',
           '<h1>Private Canopus review</h1><p>Provisional correspondences. No scores are shown. Check both surrounding passages. '
           'Record uncertain cases, alternative offsets and multi-token phrases in a separate copy of review.csv. '
           'All offsets start at zero. Keep source material local.</p>']
    review = []
    for r in panel:
        c = index[r["id"]]
        i, j = int(r["d_index"]), int(r["g_offset"])
        greek = int(c.evidence["kom_start"]) + j
        doc.extend([f"<section><h2>{escape(c.key)} · D {i} / G {j}</h2>",
                    f"<small>TLA Demotic v18 · row {escape(c.evidence['tla_row'])}</small><p>{highlight(c.demotic, i)}</p>",
                    f"<small>I.PHI 218981 · token {greek}</small><p lang='grc'>{highlight(c.greek['kom'], j)}</p>",
                    f"<details><summary>Proposed sense</summary>{escape(r['label'])} · "
                    f"{escape(r.get('justification', c.topic))}</details></section>"])
        review.append(dict(id=c.key, d_index=i, g_offset=j, tla_row=c.evidence["tla_row"], kom_global=greek,
                           decision="PENDING", alternative_span="", reviewer="", notes=""))
    doc.append("<p>Vittmann, Schweitzer and TLA contributors · I.PHI, Sommerschield, Assael et al. via GBaker.</p></html>")
    (output / "review.html").write_text("\n".join(doc), encoding="utf-8")
    csv_file(output / "review.csv", review)


def _summarise(dataset, train_n, records, stamp, metrics=("top1", "top3")):
    by_method = defaultdict(list)
    for row in records:
        by_method[row["method"]].append(row)
    results = []
    for method, group in sorted(by_method.items()):
        for metric in metrics:
            results.append(dict(dataset=dataset, train_n=train_n, method=method, metric=metric,
                                n=len(group), eval_sha256=stamp, value=fmean(r[metric] for r in group),
                                abstentions=sum(r["abstain"] for r in group)))
    return results


def _word_rows(training, clauses, panel, arm, direction, device):
    frozen = model.fit(training, direction, arm, repeats=0)
    linked = set(roles._links(training, direction, frozen.train))
    _, details = roles._words(training, clauses, panel, direction, arm, device)
    if len(details) != len(panel) * 7:
        raise ValueError("Incomplete P35 predictions")
    for row in details:
        pair = tuple(model.normalise(row[k], s) for k, s in zip(("query", "expected"), direction))
        row.update(pair_linked=pair in linked, normal=pair, provisional=True)
    panels = {"original": {"original"}, "direct": {"direct"}, "contextual": {"contextual"},
              "new": {"direct", "contextual"}, "all": {"original", "direct", "contextual"}}
    scores, diagnostics = [], []
    for name, labels in panels.items():
        spec = [s for s in panel if s["panel"] in labels]
        stamp = roles._digest([direction, spec, roles._probes(clauses, spec, direction)])
        dataset = f"canopus-{name}-{direction}"
        subset = [r for r in details if r["panel"] in labels]
        scores.extend(_summarise(dataset, len(frozen.train), subset, stamp))
        grouped = defaultdict(list)
        for row in subset:
            grouped[row["method"], row["pair_linked"]].append(row)
        for (method, seen), rows in sorted(grouped.items()):
            diagnostics.append(dict(dataset=dataset, method=method, pair_linked=seen, n=len(rows),
                                    types=len({r["normal"] for r in rows}), groups=len({r["id"] for r in rows}),
                                    abstentions=sum(r["abstain"] for r in rows), top1=fmean(r["top1"] for r in rows),
                                    top3=fmean(r["top3"] for r in rows)))
    return scores, diagnostics, details, frozen.train


def p35(data, arm, device, output):
    if arm not in align.ARMS:
        raise ValueError("Unknown P35 training arm")
    clauses = data["canopus"]
    panel = canopus_panel(clauses)
    _review(clauses, panel, output)
    scores, exposure, details, splits = [], [], [], {}
    for direction in ("DG", "GD"):
        s, x, d, splits[direction] = _word_rows(data["rosetta"], clauses, panel, arm, direction, device)
        scores.extend(s)
        exposure.extend(x)
        details.extend(d)
    save(output / "word-audit.json", dict(provisional=True, annotation_sha256=PANEL_HASH,
                                          training_sections=splits, canopus_training=False, reviewed=False))
    csv_file(output / "exposure.csv", exposure)
    roles._write(output / "word-probes.jsonl", details)
    explain.write(output, "P32", arm)
    path = output / "evidence.html"
    path.write_text(path.read_text(encoding="utf-8").replace("<h1>P32 ·", "<h1>P35 ·"), encoding="utf-8")
    return scores


def _span_table(section, groups):
    """A group must retain every original token on both sides after strict filtering."""
    positions, links, refs, raw_ids = {}, {}, {}, {}
    for side, group in zip("DG", groups, strict=True):
        retained = list(corpus.tokens(group, True))
        raw_ids[side] = {w.get("n") for w in corpus.source_words(group)}
        positions[side] = {uid: i for i, (uid, _, _) in enumerate(retained)}
        refs[side] = {uid: targets for uid, _, targets in retained}
        links[side] = defaultdict(list)
        for w in corpus.source_words(group):
            if w.get("tp"):
                links[side][w.get("tp")].append(w.get("n"))
    for key in sorted(links["D"].keys() & links["G"].keys()):
        span = {"section": section, "tp": key}
        for side in "DG":
            ids = links[side][key]
            offsets = [positions[side][i] for i in ids if i in positions[side]]
            if len(offsets) != len(ids) or offsets[-1] - offsets[0] + 1 != len(ids):
                break
            span[side] = (offsets[0], len(ids))
        else:
            for a, b in ("DG", "GD"):
                if any(refs[a][uid] & raw_ids[b] != set(links[b][key]) for uid in links[a][key]):
                    raise ValueError("Non-reciprocal Rosetta group")
            yield span


def phrase_panel(raw):
    result = []
    for xml in corpus.documents(raw).values():
        root = ET.fromstring(xml)
        sec = int(root.findtext("title").split()[-1])
        result.extend(_span_table(sec, root.findall(".//wds")[1:]))
    counts = Counter((s["D"][1] > 1, s["G"][1] > 1) for s in result)
    if counts != {(False, False): 112, (True, False): 65, (False, True): 31, (True, True): 94}:
        raise ValueError("Rosetta phrase inventory mismatch")
    return result


def _windows(tokens):
    return [(i, n) for i in range(len(tokens)) for n in range(1, min(MAX_SPAN, len(tokens)-i) + 1)]


def _form(tokens, span):
    i, n = span
    if not 0 <= i < i + n <= len(tokens):
        raise ValueError("Invalid span")
    return " ".join(tokens[i:i+n])


def _shape(x, y):
    return ("one" if x[1] == 1 else "many") + "-to-" + ("one" if y[1] == 1 else "many")


def _structure(x, windows, m, n):
    starts, lengths = np.array(windows).T
    position = -5 * np.abs((x[0] + x[1]/2)/m - (starts + lengths/2)/n)
    length = -np.abs(np.log(lengths / x[1]))
    return position, position + length


def _phrase_fold(tokens, spans, direction, train, held, device, fold):
    if set(train) & set(held) or len(train) != len(set(train)) or len(held) != len(set(held)):
        raise ValueError("Invalid section split")
    a, b = direction
    pairs = [tuple(_form(tokens[s][g["section"]], g[s]) for s in direction) for g in spans if g["section"] in train]
    queries = [g for g in spans if g["section"] in held]
    x = [_form(tokens[a][g["section"]], g[a]) for g in queries]
    y, banks = [], {}
    for k in held:
        windows = _windows(tokens[b][k])
        banks[k] = windows, slice(len(y), len(y)+len(windows))
        y.extend(_form(tokens[b][k], window) for window in windows)
    if any(g[b][1] > MAX_SPAN for g in queries):
        raise ValueError("Gold span outside fixed candidate inventory")
    if not queries or any(len({row[s] for row in pairs}) < 2 for s in (0, 1)):
        raise ValueError("Insufficient phrase evidence")
    neural, valid = roles._projections(pairs, (x, y), device, False)
    shuffled, _ = roles._projections(pairs, (x, y), device, True)
    records = []
    for i, g in enumerate(queries):
        k = g["section"]
        windows, block = banks[k]
        query = g[a]
        pos, shape = _structure(query, windows, len(tokens[a][k]), len(tokens[b][k]))
        all_valid = np.ones(len(windows), dtype=bool)
        mask = valid[i, block]
        values = neural[i, block]
        controls = [("chance", np.zeros_like(pos), all_valid), ("position", pos, all_valid),
                    ("structure", shape, all_valid), ("phrase", values, mask),
                    ("phrase_structure", values + shape, mask), ("shuffled_structure", shuffled[i, block] + shape, mask)]
        gold = g[b]
        j = windows.index(gold)
        for method, score, allowed in controls:
            first, top1, top3 = roles._credit(score, allowed, j)
            leaders = [windows[t] for t in first]
            overlap = [max(0, min(s+n, sum(gold))-max(s, gold[0])) * 2/(n+gold[1]) for s, n in leaders]
            records.append(dict(direction=direction, section=k, tp=g["tp"], fold=fold, method=method,
                                relation=_shape(query, gold), query=query, expected=gold, candidates=len(windows),
                                answer_seen_pair=(x[i], y[block.start+j]) in pairs, supported=bool(allowed[j]),
                                first=leaders if method != "chance" else None, tied=len(leaders), abstain=not leaders,
                                top1=top1, top3=top3, token_f1=fmean(overlap) if overlap else 0.))
    return records, len(pairs)


def p36(data, arm, device, output):
    if arm not in align.ARMS:
        raise ValueError("Unknown P36 training arm")
    c = data["rosetta"]
    if not c.audit.get("bracket_filter"):
        raise ValueError("P36 requires strict Rosetta tokenisation")
    ids = sorted(c.texts["D"].keys() & c.texts["G"].keys())
    spans = phrase_panel(data["archive"])
    if len(ids) != 46 or set(ids) != {g["section"] for g in spans}:
        raise ValueError("Unexpected parallel Rosetta sections")
    tokens = {s: {k: tuple(model.normalise(c.forms[s][i], s) for i in c.texts[s][k]) for k in ids} for s in "DG"}
    folds, seen, details, scores = [], set(), [], []
    for fold in range(align.FOLDS):
        train, held = align.partition(ids, fold, arm)
        if seen & set(held):
            raise ValueError("Repeated evaluation section")
        seen.update(held)
        for direction in ("DG", "GD"):
            result, train_n = _phrase_fold(tokens, spans, direction, train, held, device, fold)
            details.extend(result)
        folds.append(dict(fold=fold, train=train, held=held, train_links=train_n))
    if seen != set(ids) or len(details) != len(spans) * 2 * 6:
        raise ValueError("Incomplete P36 predictions")
    kinds = {"one-to-one", "many-to-one", "one-to-many", "many-to-many"}
    for direction in ("DG", "GD"):
        for name in sorted(kinds | {"multi"}):
            keep = kinds - {"one-to-one"} if name == "multi" else {name}
            subset = [r for r in details if r["direction"] == direction and r["relation"] in keep]
            cases = [(r["section"], r["query"], r["expected"]) for r in subset if r["method"] == "chance"]
            stamp = roles._digest([direction, tokens, MAX_SPAN, cases])
            scores.extend(_summarise(f"rosetta-{name}-{direction}", fmean(len(f["train"]) for f in folds),
                                     subset, stamp, ("top1", "top3", "token_f1")))
    roles._write(output / "phrase-predictions.jsonl", details)
    save(output / "phrase-audit.json", dict(folds=folds, max_target_tokens=MAX_SPAN, span_encoding="zero-based start, length",
                                             groups=spans, candidate_boundaries_supplied=False, source_boundaries_supplied=True))
    return scores
