"""P40. Rank modern editorial translations with and without catalogue evidence."""

import json
import re
from hashlib import sha256
from pathlib import Path
from statistics import fmean
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np

from ..pg_canopus_transfer.evaluate import rank
from ..pg_context_learning import attribution, study
from ..pg_contextual_research import isicily
from ..pg_contextual_research.comparisons import write_records
from ..pg_integrated_research import semantics


FIELDS = ("period", "locality", "material", "document_type")
LANGUAGES = {"en": "english", "it": "italian"}


def _function(xml):
    terms = ET.fromstring(xml).findall(".//{*}textClass//{*}term")
    if len(terms) != 1 or terms[0].get("cert") == "low":
        return ""
    match = re.fullmatch(r"#function\.([a-z-]+)(?:\.[a-z-]+)*", terms[0].get("ana", ""))
    return match[1] if match and match[1] != "unknown" else ""


def _metadata(row, archive, paths):
    interval = attribution._interval(row)
    period = ""
    if interval:
        first, last = ((year - 1) // 200 for year in interval)
        if first == last:
            period = str(first)
    functions = {_function(archive.read(paths[key])) for key in row["ids"]}
    return dict(period=period, locality=row["region"].strip().casefold(), material=attribution._material(row),
                document_type=functions.pop() if len(functions) == 1 else "")


def _panel(rows, archive, paths):
    _, pairs = semantics._read(rows, archive, paths)
    needed = {item[0] for records in pairs.values() for item in records}
    metadata = {row["group"]: _metadata(row, archive, paths) for row in rows if row["group"] in needed}
    return {lang: [(g, key, greek, words, metadata[g]) for g, key, greek, words in records]
            for lang, records in pairs.items()}


def _shuffle_groups(groups, metadata):
    """Move whole metadata profiles among training groups, keeping aliases together."""
    unique = list(dict.fromkeys(groups))
    cycle = np.random.default_rng(4017).permutation(len(unique)).tolist()
    by_group = dict(zip(groups, metadata, strict=True))
    moved = {unique[a]: by_group[unique[b]] for a, b in zip(cycle, cycle[1:] + cycle[:1])}
    return [moved[g] for g in groups]


def _kernel(values, n, device):
    import torch

    lookup = {key: i for i, key in enumerate(sorted(set(values[:n]) - {""}))}
    codes = torch.tensor([lookup.get(key, -1) for key in values], device=device)
    match = (codes[:, None] == codes[None, :n]) & (codes[:, None] >= 0)
    return match.to(torch.float64) / len(FIELDS)


def _scores(train, greek, profiles, candidates, device, *, text_only=False):
    """Fit a regularised Greek-to-target mapping without validation answer assignments."""
    import torch

    n = len(train)
    source, query = semantics._features([r[2] for r in train], greek)
    target, choices = semantics._features([r[3] for r in train], candidates, "word")

    def dense(matrix):
        return torch.as_tensor(matrix.toarray(), dtype=torch.float64, device=device)

    text = torch.cat([dense(source @ source.T), dense(query @ source.T)])
    target_similarity = dense(target @ choices.T)
    regulariser = torch.eye(n, dtype=torch.float64, device=device)
    order = np.random.default_rng(4073).permutation(n)

    def predict(kernel, shuffled=False):
        weights = torch.linalg.solve(kernel[:n] + regulariser, kernel[n:].T).T
        evidence = target_similarity[order.tolist()] if shuffled else target_similarity
        return (weights @ evidence).cpu().numpy()

    if text_only:
        return {"text_only": predict(text), "shuffled_pairs": predict(text, shuffled=True)}, choices.getnnz(axis=1) > 0

    def kernels(records):
        return {key: _kernel([p[key] for p in records + profiles], n, device) for key in FIELDS}

    trained = [r[4] for r in train]
    metadata = kernels(trained)
    shuffled = kernels(_shuffle_groups([r[0] for r in train], trained))
    context = sum(metadata.values())
    combined = text + context
    scores = {
        "chance": np.zeros((len(greek), len(candidates))),
        "p16_text": (text[n:] @ target_similarity).cpu().numpy(),
        "text_only": predict(text),
        "metadata_only": predict(context),
        "combined": predict(combined),
        "shuffled_metadata": predict(text + sum(shuffled.values())),
        "shuffled_pairs": predict(combined, shuffled=True),
    }
    for key in FIELDS:
        scores[f"without_{key}"] = predict(combined - metadata[key])
    return scores, choices.getnnz(axis=1) > 0


def _language(lang, train, held, device, output):
    candidates = sorted({r[3] for r in held})
    digest = sha256(json.dumps([held, candidates], sort_keys=True).encode()).hexdigest()
    info = dict(dataset=f"sicily-greek-{LANGUAGES[lang]}", train_n=len(train), n=len(held), eval_sha256=digest)
    if len({r[0] for r in train}) < 2 or len({r[3] for r in train}) < 2 or len(candidates) < 2:
        return [dict(info, status="BLOCKED_DATA", reason="Need two training groups and distinct translations on each side.",
                     metric="mrr", method="combined", value=None)]
    scores, support = _scores(train, [r[2] for r in held], [r[4] for r in held], candidates, device)
    indexes = {words: j for j, words in enumerate(candidates)}
    known = {r[3] for r in train}
    fields = {key: {r[4][key] for r in train} - {""} for key in FIELDS}
    cases = []
    for i, (group, identity, _, words, metadata) in enumerate(held):
        answer = indexes[words]
        methods = {}
        for name, matrix in scores.items():
            result = rank(matrix[i], answer)
            maxima = np.flatnonzero(np.isclose(matrix[i], matrix[i].max(), atol=1e-12, rtol=0))
            methods[name] = dict(result, best=int(maxima[0]) if len(maxima) == 1 else None, tied_best=len(maxima))
        cases.append(dict(group=group, identity=identity, metadata=metadata, answer=answer, methods=methods,
                          supported={key: metadata[key] in fields[key] for key in FIELDS},
                          seen_translation=words in known, target_in_vocabulary=bool(support[answer])))
    write_records(output / f"translations-{lang}.jsonl", cases)
    write_records(output / f"candidates-{lang}.jsonl", (dict(index=j, words=t) for j, t in enumerate(candidates)))
    return [dict(info, method=name, metric=metric, value=fmean(c["methods"][name][key] for c in cases))
            for name in scores for key, metric in (("rr", "mrr"), ("top1", "top1"), ("top3", "top3"))]


def panels(data, arm):
    train, val = study.cohort(data, "sicily-greek", arm)
    ids = [key for row in data["sicily-greek"] for key in row["ids"]]
    if len(ids) != len(set(ids)):
        raise ValueError("Repeated I.Sicily edition identifier")
    with ZipFile(data["snapshot"]) as archive:
        paths = {Path(p).stem: p for p in isicily._verified(archive)}
        fit = _panel(train, archive, paths)
        held = _panel(val, archive, paths)
    return fit, held


def p40(data, arm, device, output):
    fit, held = panels(data, arm)
    return [row for lang in LANGUAGES
            for row in _language(lang, fit.get(lang, []), held.get(lang, []), device, output)]
