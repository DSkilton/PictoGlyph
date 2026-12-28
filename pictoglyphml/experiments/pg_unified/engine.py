"""Fit and exercise one portable model. Validation scores are never loaded as training data."""
from pathlib import Path

import numpy as np
import torch

from ..pg_extended_research.common import csv_write, json_write
from . import features as f
from . import ranking as r

FORMAT = "pictoglyph-unified-1"
METHODS = ("frequency", "counts", "shared", "specialist", "hard", "soft", "no_metadata")


def _weights(net):
    return {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}


def _restore(state):
    model = r.Ranker()
    model.load_state_dict(state, strict=True)
    return model.eval()


def learn(data, device):
    blocks, base, held = {}, {}, {}
    print("Constructing training-only sign and word contexts", flush=True)
    for name, rows in data.items():
        blocks[name], base[name], held[name] = r.cross_fit(rows)
    print("Calibrating shared and specialist predictions on separate training groups", flush=True)
    pooled, experts = r.fit_panel(blocks, device)
    gates = {}
    for name in blocks:
        gates[name] = r.calibrate(base[name], held[name], pooled, experts[f.STREAMS[name][0]])
    for name, items in held.items():
        if items:
            blocks[name].append(r.training(base[name], items, np.random.default_rng(r.SEED + 1)))
    print("Refitting the shared scorer and all writing-system specialists on full training data", flush=True)
    pooled, experts = r.fit_panel(blocks, device)
    counts = {name: dict(used=sum(len(b.x) for b in chunks), unseen=sum(b.unsupported for b in chunks))
              for name, chunks in blocks.items()}
    transfer = None
    if "linear-a" in data and len(data) > 1:
        print("Testing transfer without using Linear A to fit neural weights", flush=True)
        transfer = r.fit(blocks, [name for name in data if name != "linear-a"], device)
    bundle = dict(format=FORMAT, features=f.FEATURES, seed=r.SEED, epochs=r.EPOCHS,
                  shared=_weights(pooled), specialists={s: _weights(m) for s, m in experts.items()},
                  memories={name: f.build(rows) for name, rows in data.items()}, gates=gates,
                  training=counts, scripts={name: f.STREAMS[name] for name in data})
    return bundle, transfer


def _load(path):
    model = torch.load(path, map_location="cpu", weights_only=True)
    if (model["format"] != FORMAT or tuple(model["features"]) != f.FEATURES
            or model["scripts"] != {n: f.STREAMS[n] for n in model["memories"]}):
        raise ValueError("Unsupported PictoGlyph checkpoint")
    return model


def where(model, corpus, tokens):
    if corpus in model["memories"]:
        return corpus
    if corpus != "auto":
        raise ValueError("Choose auto or one training stream from " + ", ".join(model["memories"]))
    possible = [n for n, table in model["memories"].items() if all(t in table["vocab"] for t in tokens)]
    if len(possible) != 1:
        return None
    return possible[0]


def suggest(model, corpus, left, right, metadata, mode="soft"):
    if not left or len(left) > 2 or len(right) > 2 or any(not x.strip() for x in (*left, *right)):
        raise ValueError("Provide one or two left tokens, and up to two right tokens in reading order")
    if set(metadata) - set(f.FIELDS):
        raise ValueError("Unexpected metadata")
    name = where(model, corpus, left + right)
    if name is None:
        return dict(status="abstain", reason="Ambiguous or unknown inventory. Specify --corpus.",
                    streams=list(model["memories"]), predictions=[])
    script, unit = model["scripts"][name]
    query = f.Query("", tuple(left), tuple(right), f.metadata(metadata))
    table = f.Evidence(model["memories"][name])
    shared, specialist = _restore(model["shared"]), _restore(model["specialists"][script])
    scores = r.score(table, [query], shared, specialist, diagnostics=False)
    gate = model["gates"][name][query.task]
    values = r.combine(scores["shared"], scores["specialist"], gate, mode)[0]
    tokens = list(table.vocab)
    predictions = []
    for i in np.argsort(-values, kind="stable")[:5]:
        item = table.explain(query, tokens[i])
        item.update(probability=float(values[i]), shared=float(scores["shared"][0, i]),
                    specialist=float(scores["specialist"][0, i]), tied=int((values == values[i]).sum()))
        predictions.append(item)
    unknown = [t for t in left + right if t not in table.vocab]
    return dict(status="ranked", corpus=name, script=script, unit=unit, task=query.task,
                mode=mode, left=left, right=right, unknown_context=unknown, metadata=metadata,
                hard_choice=gate["route"], soft_specialist_weight=gate["weight"],
                supported_calibration_queries=gate["calibration_n"], gate_basis=gate["reason"],
                predictions=predictions, note="Scores over observed candidates. Ties shown in catalogue order.")


def predict(checkpoint: Path, corpus, left, right, metadata, mode="soft"):
    return suggest(_load(checkpoint), corpus, left, right, metadata, mode)


def measure(table, queries, scores, gate, clusters=None):
    if not queries:
        raise ValueError("A required validation task has no queries")
    y = table.target(queries)
    for mode in ("soft", "hard"):
        scores[mode] = r.combine(scores["shared"], scores["specialist"], gate, mode)
    parents, index, count = np.unique([q.group for q in queries], return_inverse=True, return_counts=True)
    total = dict(n=len(y), unsupported=int((y < 0).sum()), parents=len(parents), **gate)
    total["calibration_scores"] = total.pop("top1", None)
    by_parent = {}
    for name, value in scores.items():
        if not np.isfinite(value).all():
            raise ArithmeticError("Non-finite rankings")
        top = r.credit(value, y)
        key = "" if name == "shared" else name + "_"
        total["top1" if name == "shared" else name] = float(top.mean())
        total[key + "top5"] = float(r.credit(value, y, 5).mean())
        by_parent[name] = np.bincount(index, top)
        total[key + "macro_parent"] = float((by_parent[name] / count).mean())
    if clusters is not None:
        diff = np.stack([by_parent[m] - by_parent["specialist"] for m in COMPARISONS], axis=1)
        clusters.update(zip(parents.tolist(), np.column_stack((count, diff)), strict=True))
    return total


COMPARISONS = ("shared", "hard", "soft")


def uncertainty(clusters, draws=2000):
    """Paired Bayesian bootstrap of validation records. Rosetta versions share section weights."""
    rng = np.random.default_rng(r.SEED)
    ids = {}
    totals = np.zeros((draws, len(COMPARISONS) + 1))
    equal = np.zeros((draws, len(COMPARISONS)))
    for stream, records in clusters.items():
        for group in records:
            key = f.group_key(dict(corpus=stream, group=group))
            ids.setdefault(key, len(ids))
    weights = rng.exponential(size=(draws, len(ids)))
    for stream, records in clusters.items():
        columns = [ids[f.group_key(dict(corpus=stream, group=g))] for g in records]
        panel = weights[:, columns] @ np.array(list(records.values()))
        totals += panel
        equal += panel[:, 1:] / panel[:, :1]
    estimates = dict(equal_stream=equal / len(clusters), pooled=totals[:, 1:] / totals[:, :1])
    return {key: {name: np.quantile(values[:, j] * 100, [.025, .975]).tolist()
                  for j, name in enumerate(COMPARISONS)} for key, values in estimates.items()}


def _example(model, name, queries):
    if name == "linear-a" and queries[0].task == "next" and "AB81" in model["memories"][name]["vocab"]:
        return suggest(model, name, ["AB81"], [], {})
    vocab = model["memories"][name]["vocab"]
    q = next((q for q in queries if all(x in vocab for x in q.left + q.right)), queries[0])
    return suggest(model, name, list(q.left), list(q.right), {})


def _average(streams, task):
    results = [s[task] for s in streams.values()]
    return {metric: dict(equal_stream=float(np.mean([row[metric] for row in results])),
                         pooled=float(np.average([row[metric] for row in results], weights=[row["n"] for row in results])))
            for metric in ("top1", "specialist", "hard", "soft", "counts", "frequency", "no_metadata")}


def evaluate(model, transfer, data, device):
    streams, examples, transfer_results = {}, [], {}
    clusters = {task: {} for task in f.TASKS}
    pooled = _restore(model["shared"]).to(device)
    for name, rows in data.items():
        script, unit = f.STREAMS[name]
        table = f.Evidence(model["memories"][name])
        specialist = _restore(model["specialists"][script]).to(device)
        info = streams[name] = dict(script=script, unit=unit, vocabulary=len(table.vocab),
                                    fit_queries=model["training"][name]["used"],
                                    unseen_fit_queries=model["training"][name]["unseen"])
        for side, records in rows.items():
            info[side + "_parents"] = len(records)
            info[side + "_tokens"] = sum(len(seq) for rec in records for seq in rec["sequences"])
            info[side + "_metadata"] = {k: sum(bool(rec.get(k)) for rec in records) for k in f.FIELDS}
        panel = list(f.questions(rows["validation"]))
        for task in f.TASKS:
            queries = [q for q in panel if q.task == task]
            control = transfer if name == "linear-a" else None
            scores = r.score(table, queries, pooled, specialist, control)
            records = clusters[task][name] = {}
            outcome = info[task] = measure(table, queries, scores, model["gates"][name][task], records)
            if control is not None:
                transfer_results.update(corpus=name, **{task: outcome["transfer"]})
            examples.append(_example(model, name, queries))
        print(f"{name} · next {info['next']['soft']:.2%} · missing {info['missing']['soft']:.2%} · soft", flush=True)
    n = sum(p.numel() for p in pooled.parameters())
    return dict(format=FORMAT, seed=r.SEED, epochs=r.EPOCHS, device=device, parameters=n,
                specialists=len(model["specialists"]), training_examples=sum(s["fit_queries"] for s in streams.values()),
                training_unsupported=sum(s["unseen_fit_queries"] for s in streams.values()),
                reserved_test_evaluated=False, streams=streams, transfer=transfer_results, examples=examples,
                intervals_vs_specialist_pp={task: uncertainty(panel) for task, panel in clusters.items()},
                averages={task: _average(streams, task) for task in f.TASKS},
                exclusions={"maya": "Reference identifiers only. No eligible ordered training sequences.",
                            "images": "No paired reading order in the isolated image release."})


def run(rows, manifest, device, stage):
    from . import export, report
    if manifest.get("reserved_test_evaluated") is not False:
        raise ValueError("Development data required")
    data = f.partition(rows)
    if set(data) != set(manifest["corpora"]):
        raise ValueError("Training stream inventory changed")
    model, diagnostic = learn({k: v["train"] for k, v in data.items()}, device)
    path = stage / "model.pt"
    torch.save(model, path)
    verified = _load(path)
    results = evaluate(verified, diagnostic, data, device)
    json_write(stage / "summary.json", results)
    json_write(stage / "sources.json", manifest)
    json_write(stage / "gates.json", model["gates"])
    fields = ("corpus", "task", "n", "unsupported", "frequency", "counts", "top1", "specialist",
              "soft", "hard", "route", "weight", "calibration_n", "soft_top5", "hard_top5", "no_metadata")
    rows = [dict(corpus=name, task=t, **{k: stream[t][k] for k in fields[2:]})
            for name, stream in results["streams"].items() for t in f.TASKS]
    csv_write(stage / "summary.csv", rows, fields)
    (stage / "index.html").write_text(report.render(results), encoding="utf-8")
    (stage / "explorer.html").write_text(export.render(verified, results, manifest), encoding="utf-8")
