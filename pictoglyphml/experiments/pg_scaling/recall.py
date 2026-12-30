"""Inspect training parallels for a gap without changing the reader's ranking."""
import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path

from ..pg_experts import evidence, experiment, panels, study
from ..pg_image_library import sequence
from ..pg_resnet_research import sequence as context


def parallels(train, corpus, left, right):
    """Collect every immediate frame and a few representative contexts per alternative."""
    left, right = list(left), list(right)
    experiment._inputs({"tokens": []}, left, right, {})
    hits, complete = Counter(), Counter()
    examples = defaultdict(dict)
    groups = set()
    for row in train:
        parent = row["group"]
        if (row["split"] != "train" or row["corpus"] != corpus or row.get("ordered") is False
                or not parent or parent in groups):
            raise ValueError("Expected distinct ordered training parents of one corpus")
        groups.add(parent)
        for line, run in enumerate(row["sequences"], 1):
            for i in range(1, len(run) - 1):
                if run[i - 1] != left[-1] or run[i + 1] != right[0]:
                    continue
                token = run[i]
                full = list(run[max(0, i-len(left)):i]) == left and list(run[i+1:i+1+len(right)]) == right
                hits[token] += 1
                complete[token] += int(full)
                best = examples[token].get(parent)
                if best is None or (full and not best["all_given_neighbours"]):
                    examples[token][parent] = dict(parent=parent, run=line, position=i+1, all_given_neighbours=full,
                                                   left=run[max(0, i-sequence.WIDTH):i], right=run[i+1:i+1+sequence.WIDTH])
    result = []
    for token in sorted(hits, key=lambda t: (-len(examples[t]), -hits[t], t)):
        cases = sorted(examples[token].values(), key=lambda r: (not r["all_given_neighbours"], r["parent"]))
        result.append(dict(token=token, occurrences=hits[token], parents=len(cases), full_context_hits=complete[token],
                           examples=cases[:3]))
    return result


def _counts(train, left, right):
    tokens = sorted({t for r in train for run in r["sequences"] for t in run})
    vocab = {token: i for i, token in enumerate(tokens)}
    ref = context._reference(train, dict(tokens=tokens, train=sequence._examples(train, vocab)))
    x, attrs = experiment._inputs(ref, left, right, {})
    scores = evidence.statistical(ref, x, attrs)
    counts, graph = scores["counts"][0], scores["graph"][0]
    peak = graph.max()
    leaders = [token for token, score in zip(tokens, graph) if score == peak]
    cutoff = sorted(counts, reverse=True)[min(4, len(tokens)-1)]
    ranked = [dict(token=tokens[i], score=float(counts[i]), graph_score=float(graph[i]))
              for i in (-counts).argsort(kind="stable") if counts[i] >= cutoff]
    return dict(mode="counts", graph_leaders=leaders, unknown_neighbours=int((x == -1).sum()), candidates=ranked)


def recall(root, scope, job, corpus, left, right):
    folder = study.location(root, scope)
    records, source = study.records(root, scope)
    arm, _ = study.JOBS[job]
    parts = panels.split(records, arm)[1]
    if corpus not in parts:
        raise ValueError(f"Choose a corpus from {', '.join(parts)}")
    train = parts[corpus]["train"]
    cases = parallels(train, corpus, left, right)
    result = None
    if folder.exists():
        plan = study.load(folder)
        if plan["source"] != source or plan["environment"] != study.environment():
            raise ValueError("Current corpus or environment differs from the reader")
        result = study.result(folder, job, deep=True)
    statistics = _counts(train, left, right)
    routed = None if result is None else experiment.predict(folder / job, folder / "fits", result, corpus, left, right)
    support = {c["token"]: c["occurrences"] for c in cases}
    for reader in [statistics, routed] if routed else [statistics]:
        for candidate in reader["candidates"]:
            candidate["frame_hits"] = support.get(candidate["token"], 0)
    return dict(corpus=corpus, job=job, scope=scope, left=left, right=right, rows_sha256=source["rows_sha256"],
                training_parents=len(train), reader_ready=result is not None, statistical=statistics, routed=routed,
                training_parallels=cases, note="Immediate neighbours in training only. Parallels do not explain neural weights.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True)
    for side in ("left", "right"):
        parser.add_argument("--" + side, nargs="+", required=True)
    parser.add_argument("--scope", choices=("pilot", "core", "extended"), default=os.environ.get("PG_EXPERT_SCOPE", "core"))
    parser.add_argument("--job", choices=study.JOBS, default="full-s17")
    root = Path(os.environ.get("PICTOGLYPH_RESEARCH_ROOT", "/srv/research/PictoGlyph/research")).absolute()
    print(json.dumps(recall(root, **vars(parser.parse_args())), indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
