"""Contextual sign prediction and train-only witnesses for masked-sign hypotheses."""

import json
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from heapq import merge
from itertools import islice
from pathlib import Path
from random import Random


PRIOR_WEIGHT = 5


def _segments(rows):
    for row in rows:
        for segment, tokens in enumerate(row.get("sequences", [row["tokens"]])):
            if tokens:
                yield row, segment, tokens


def _windows(rows, task, shuffle=None):
    for row, segment, tokens in _segments(rows):
        if shuffle is not None:
            tokens = list(tokens)
            shuffle.shuffle(tokens)
        for i in range(1, len(tokens) - (task == "missing")):
            key = (tokens[i - 1], tokens[i + 1]) if task == "missing" else (tokens[i - 1],)
            yield key, tokens[i], (row, segment, i)


def _reference(position):
    row, segment, index = position
    ref = {k: row[k] for k in ("group", "script", "source") if k in row}
    if row.get("sequence_ids"):
        ref["sequence_id"] = row["sequence_ids"][segment]
    if row["split"] == "train":
        fields = ("region", "region_basis", "date_min", "date_max", "date_basis", "material")
        ref["recorded_context"] = {k: row[k] for k in fields if row.get(k) not in (None, "")}
    return dict(ref, sequence_index=segment, position=index)


@dataclass(slots=True)
class _Witness:
    first: tuple
    other: tuple | None = None
    count: int = 1

    def record(self, position):
        self.count += 1
        if not self.other and position[0]["group"] != self.first[0]["group"]:
            self.other = position


class _Distribution:
    """Rank by (count + prior_weight * unigram) / (total + prior_weight)."""

    def __init__(self, prior, scale, base, matches):
        self.prior, self.scale, self.base, self.matches = prior, scale, base, matches
        self.total = sum(w.count for w in matches.values())
        self.updated = sorted(self._key(s) for s in matches)
        self.replaced = sorted((prior[s], s) for s in matches)
        remaining = (entry for entry in base if entry[1] not in matches)
        self.best = list(islice(merge(self.updated, remaining), 3))
        self.confidence = self._probability(self.best[0][0])
        evidence = matches.get(self.best[0][1])
        unique = len(self.best) == 1 or self.best[0][0] < self.best[1][0]
        self.answer = bool(unique and evidence and evidence.other and self.confidence >= 0.5)

    def _key(self, sign):
        boost = self.scale * self.matches[sign].count if sign in self.matches else 0
        return self.prior[sign] - boost, sign

    def _probability(self, score):
        return -score / (self.scale * (self.total + PRIOR_WEIGHT))

    def rank(self, sign):
        if sign not in self.prior:
            return 0
        key = self._key(sign)
        return 1 + bisect_left(self.base, key) - bisect_left(self.replaced, key) + bisect_left(self.updated, key)

    def candidates(self):
        for score, sign in self.best:
            evidence = self.matches.get(sign)
            refs = [evidence.first, evidence.other] if evidence else []
            rival = next((s for _, s in self.updated if s != sign), None)
            counterexample = dict(sign=rival, reference=_reference(self.matches[rival].first)) if rival else None
            yield dict(sign=sign, probability=self._probability(score),
                       train_occurrences=-self.prior[sign] // PRIOR_WEIGHT,
                       context_matches=evidence.count if evidence else 0,
                       competing_matches=self.total - (evidence.count if evidence else 0),
                       counterexample=counterexample,
                       references=[_reference(p) for p in refs if p])


def _fit(rows, task, model, freq, seed):
    matches = defaultdict(dict)
    if model != "unigram":
        shuffle = Random(seed) if model == "shuffle" else None
        for key, sign, position in _windows(rows, task, shuffle):
            bucket = matches[key]
            if sign in bucket:
                bucket[sign].record(position)
            else:
                bucket[sign] = _Witness(position)
    prior = {sign: -count * PRIOR_WEIGHT for sign, count in freq.items()}
    base = sorted((count, sign) for sign, count in prior.items())
    scale = freq.total()

    @lru_cache(maxsize=2048)
    def predict(key):
        return _Distribution(prior, scale, base, matches.get(key, {}))

    return predict


class _Scores:
    def __init__(self):
        self.n = self.known = self.hits = self.top5 = self.exact = 0
        self.accepted = self.correct = self.rr = 0
        self.groups, self.by_group = Counter(), Counter()
        self.gaps = [0.0] * 10

    def add(self, group, result, rank):
        self.n += 1
        self.groups[group] += 1
        self.known += rank > 0
        self.exact += result.total > 0
        self.hits += rank == 1
        self.by_group[group] += rank == 1
        self.top5 += 0 < rank <= 5
        self.rr += 1 / rank if rank else 0
        self.gaps[min(int(10 * result.confidence), 9)] += result.confidence - (rank == 1)
        if result.answer:
            self.accepted += 1
            self.correct += rank == 1

    def metrics(self):
        macro = sum(self.by_group[g] / n for g, n in self.groups.items()) / len(self.groups)
        return dict(n=self.n, groups=len(self.groups), vocabulary_coverage=self.known / self.n,
                    matched_context_rate=self.exact / self.n, top1=self.hits / self.n,
                    macro_group_top1=macro, top5=self.top5 / self.n, mrr=self.rr / self.n,
                    ece_10=sum(map(abs, self.gaps)) / self.n)


def _evaluate(rows, task, seed, examples):
    scores = {name: _Scores() for name in ("unigram", "shuffle", "observed")}
    unseen = {name: _Scores() for name in scores}
    rng = Random(seed)
    skipped = {}
    for script in sorted({row["script"] for row in rows}):
        train = [r for r in rows if r["script"] == script and r["split"] == "train"]
        val = [r for r in rows if r["script"] == script and r["split"] == "validation"]
        freq = Counter(s for _, _, seq in _segments(train) for s in seq)
        seen = {tuple(seq) for _, _, seq in _segments(train)}
        novel = {(r["group"], i) for r, i, seq in _segments(val) if tuple(seq) not in seen}
        if len(freq) < 2 or next(_windows(train, task), None) is None or next(_windows(val, task), None) is None:
            skipped[script] = "Need ordered train/validation windows and two or more training signs"
            continue
        for model, score in scores.items():
            predict = _fit(train, task, model, freq, seed)
            for key, target, position in _windows(val, task):
                result = predict(key if model != "unigram" else ())
                rank = result.rank(target)
                score.add(position[0]["group"], result, rank)
                if (position[0]["group"], position[1]) in novel:
                    unseen[model].add(position[0]["group"], result, rank)
                if task == "missing" and model == "observed":
                    slot = score.n - 1 if score.n <= 100 else rng.randrange(score.n)
                    if slot < 100:
                        sample = dict(query=_reference(position), left=key[0], right=key[1],
                                      decision="suggest" if result.answer else "abstain",
                                      candidates=list(result.candidates()), held_out=target, rank=rank or None)
                        examples[slot:slot + 1] = [sample]
            predict.cache_clear()
            del predict
    observed = scores["observed"]
    if not observed.n:
        return dict(status="BLOCKED_DATA", reason="No eligible ordered windows", skipped=skipped), observed
    return dict(status="PARTIAL" if skipped else "COMPLETE", skipped=skipped,
                unseen_segments={k: s.metrics() for k, s in unseen.items() if s.n},
                **{k: s.metrics() for k, s in scores.items()}), observed


def run(rows, output: Path, seed: int):
    if any(r["split"] not in {"train", "validation"} for r in rows):
        raise ValueError("Only development groups allowed")
    if len({r["group"] for r in rows}) != len(rows):
        raise ValueError("Expected one row per disjoint artefact group")
    ordered = sorted((r for r in rows if r.get("ordered") is True), key=lambda r: r["group"])
    examples = []
    causal, _ = _evaluate(ordered, "next", seed, examples)
    missing, evidence = _evaluate(ordered, "missing", seed, examples)
    status = causal["status"] if causal["status"] == missing["status"] else "PARTIAL"
    p8 = dict(status=status, ordered_groups=len(ordered), next=causal, missing=missing,
              protocol="Per script, immediate left or both neighbours. Shuffled training within segments. Unknown targets count as misses.")
    if status == "BLOCKED_DATA":
        p8["reason"] = "Need documented reading order in independent train and validation groups."
    p10 = dict(status=missing["status"], task="Masked sign suggestions", examples=len(examples),
               witnesses="Training references carry recorded group metadata for review only. All positions are zero-based.",
               note="Probabilities over the observed training vocabulary. No claim of translation or historical descent.")
    if evidence.n:
        p10.update(queries=evidence.n, answered=evidence.accepted, coverage=evidence.accepted / evidence.n,
                   selective_top1=evidence.correct / evidence.accepted if evidence.accepted else None,
                   ece_10=missing["observed"]["ece_10"], prior_weight=PRIOR_WEIGHT,
                   rule="Require a unique leader with probability >= 0.5 and exact supporting windows in two training groups.")
    else:
        p10["reason"] = missing["reason"]
    summary = dict(P8=p8, P10=p10)
    (output / "sequence-metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    with (output / "hypotheses.jsonl").open("w", encoding="utf8") as stream:
        for record in examples:
            print(json.dumps(record, ensure_ascii=False), file=stream)
    return summary
