"""P138 and P139. Reuse the P123 sequence encoders and test evidence for single gaps."""
from collections import defaultdict
from pathlib import Path
import json

import numpy as np
import torch

from ..pg_extended_research.common import csv_write, sha
from ..pg_image_library import sequence as old
from ..pg_unified import features, ranking, sources

FORMAT = "pg-gap-1"
ARMS = ("selected", "full")
SEED = 138
SHUFFLES = 32
NEURAL_WEIGHT = 0.25
META_WEIGHT = 0.25
SHRINKAGE = 32
DRAWS = 2000
CONTRASTS = (("blend", "both_counts"), ("blend_metadata", "blend"), ("blend_metadata", "blend_shuffled"))


def _attrs(rows):
    """One metadata vector per parent that contributes at least one intact gap."""
    attrs, sizes = [], []
    for row in rows:
        n = sum(max(0, len(run) - 2) for run in row["sequences"])
        if n:
            attrs.append(features.metadata(row))
            sizes.append(n)
    return attrs, sizes


def _reference(rows, panel):
    if any(r["split"] != "train" for r in rows):
        raise ValueError("Only training parents can contribute to the gap reference")
    attrs, sizes = _attrs(rows)
    x, y = panel["train"]
    if sum(sizes) != len(y) or (y < 0).any():
        raise ValueError("Invalid training window inventory")
    return dict(tokens=panel["tokens"], train=(x, y), attrs=attrs, sizes=sizes)


class Metadata:
    """Smoothed training lifts for whole parent records. Unknown values never vote."""

    def __init__(self, reference):
        self.attrs = reference["attrs"]
        labels = reference["train"][1].numpy()
        self.counts = np.zeros((len(self.attrs), len(reference["tokens"])), dtype=np.float64)
        np.add.at(self.counts, (np.repeat(np.arange(len(self.attrs)), reference["sizes"]), labels), 1)
        self.prior = self.counts.sum(0) / len(labels)

    def factors(self, fields, queries, permutation=None):
        training = self.attrs if permutation is None else [self.attrs[i] for i in permutation]
        total = np.zeros((len(queries), len(self.prior)))
        support = np.zeros(len(queries), dtype=int)
        for field in fields:
            i = features.FIELDS.index(field)
            matching, groups = defaultdict(list), defaultdict(list)
            for j, key in enumerate(queries):
                if key[i]:
                    matching[key[i]].append(j)
            for j, key in enumerate(training):
                if key[i] in matching:
                    groups[key[i]].append(j)
            for value, ids in groups.items():
                counts = self.counts[ids].sum(0)
                p = (counts + SHRINKAGE * self.prior) / (counts.sum() + SHRINKAGE)
                ratio = np.divide(p, self.prior, out=np.ones_like(p), where=self.prior > 0)
                total[matching[value]] += np.log(np.clip(ratio, 0.25, 4.0))
                support[matching[value]] += 1
        return np.exp(META_WEIGHT * total / support.clip(min=1)[:, None]), support


def _reweight(scores, factors, group):
    adjusted = scores * factors[group]
    norm = adjusted.sum(1, keepdims=True)
    return np.where((factors == 1).all(axis=1)[group, None], scores, adjusted / norm)


def _network(weights, key, device):
    net = old.SequenceModel(weights["vocabularies"], key == "bigru")
    net.load_state_dict(weights[key], strict=True)
    return net.eval().to(device)


@torch.inference_mode()
def _base(corpus, reference, x, models, device):
    panel = dict(tokens=reference["tokens"], train=reference["train"], validation=(x, None))
    scores = old._controls(panel)
    for name, net in models.items():
        logits = torch.cat([net(corpus, part.to(device)).cpu() for part in x.split(old.BATCH)])
        scores[name] = logits.double().softmax(1).numpy()
    scores["blend"] = (1 - NEURAL_WEIGHT) * scores["both_counts"] + NEURAL_WEIGHT * scores["bigru"]
    return scores


def _credit(scores, y):
    if not np.isfinite(scores).all():
        raise ValueError("Invalid gap predictions")
    return np.stack([ranking.credit(scores, y, k) for k in (1, 3)], axis=1)


def _intervals(clusters):
    """Bayesian bootstrap of validation parents. Rosetta editions share section weights."""
    keys = {key: i for i, key in enumerate(sorted({key for groups, _ in clusters.values() for key in groups}))}
    batch = 100
    rng = np.random.default_rng(SEED)
    estimates = defaultdict(list)
    for _ in range(DRAWS // batch):
        weights = rng.exponential(size=(batch, len(keys)))
        pooled = np.zeros((batch, 1 + len(CONTRASTS)))
        for name, (groups, values) in clusters.items():
            panel = weights[:, [keys[group] for group in groups]] @ values
            pooled += panel
            estimates[name].append(panel[:, 1:] / panel[:, :1])
        estimates["all"].append(pooled[:, 1:] / pooled[:, :1])
    return {name: {method + "_vs_" + control: np.quantile(100 * np.vstack(blocks)[:, j], [.025, .975]).tolist()
                   for j, (method, control) in enumerate(CONTRASTS)} for name, blocks in estimates.items()}


def _diagnose(corpus, reference, validation, panel, models, device):
    attrs, sizes = _attrs(validation)
    x, target = panel["validation"]
    if len(x) != sum(sizes):
        raise ValueError("Metadata must align with all validation questions")
    group = np.repeat(np.arange(len(attrs)), sizes)
    scores = _base(corpus, reference, x, models, device)
    meta = Metadata(reference)
    supported = {}
    for fields in [*[(key,) for key in features.FIELDS], features.FIELDS]:
        key = fields[0] if len(fields) == 1 else "metadata"
        factors, support = meta.factors(fields, attrs)
        supported[key] = int((support[group] > 0).sum())
        scores["blend_" + key] = _reweight(scores["blend"], factors, group)

    y = target.numpy()
    credit = {method: _credit(probs, y) for method, probs in scores.items()}
    rng = np.random.default_rng(SEED)
    shuffled = np.zeros_like(credit["blend"])
    null_top1 = []
    for _ in range(SHUFFLES):
        factors, _ = meta.factors(features.FIELDS, attrs, rng.permutation(len(meta.attrs)))
        null = _credit(_reweight(scores["blend"], factors, group), y)
        shuffled += null
        null_top1.append(float(null[:, 0].mean()))
    credit["blend_shuffled"] = shuffled / SHUFFLES
    summary = {method: values.mean(0).tolist() for method, values in credit.items()}
    effects, totals = {}, [sizes]
    for method, control in CONTRASTS:
        diff = credit[method][:, 0] - credit[control][:, 0]
        totals.append(np.bincount(group, diff))
        effects[method + "_vs_" + control] = dict(net_credit=float(diff.sum()), improved=int((diff > 0).sum()),
                                                   declined=int((diff < 0).sum()), equal_parent_gain_pp=float(100 * (totals[-1] / sizes).mean()))
    details = dict(n=len(y), unsupported=int((y < 0).sum()), parents=len(attrs), supported_fields=supported,
                   training_parents=len(meta.attrs), effects=effects, shuffled_top1=null_top1)
    parents = [features.group_key(row) for row in validation if any(len(run) > 2 for run in row["sequences"])]
    return (summary, details), (parents, np.column_stack(totals))


def _rows(arm, results):
    for name in [*results, "all"]:
        members = list(results.values()) if name == "all" else [results[name]]
        counts = [detail["n"] for _, detail in members]
        pooled = {method: np.average([s[method] for s, _ in members], axis=0, weights=counts)
                  for method in members[0][0]}
        for method, (top1, top3) in pooled.items():
            control = {"left_counts": "frequency", "both_counts": "frequency", "gru": "left_counts",
                       "bigru": "both_counts", "blend": "both_counts", "frequency": None}.get(method, "blend")
            equal = float(np.mean([s[method][0] for s, _ in members])) if name == "all" else None
            yield dict(phase="P138", dataset=f"{arm}/{name}", method=method, n=sum(counts),
                       top1=float(top1), top3=float(top3), equal_script_top1=equal,
                       control_top1=float(pooled[control][0]) if control else None)


def _load(checkpoint):
    bundle = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (bundle["format"] != "pg-sequence-1" or set(bundle["arms"]) != set(ARMS)
            or bundle["settings"] != dict(seed=old.SEED, width=old.WIDTH, embedding=old.EMBED,
                                          hidden=old.HIDDEN, epochs=old.EPOCHS, batch=old.BATCH)):
        raise ValueError("Expected the original P123 sequence models")
    return bundle


def run(root: Path, previous: Path, stage: Path, device: str):
    if not stage.is_dir() or any(stage.iterdir()):
        raise ValueError("Expected an empty P138 stage")
    records, source = sources.from_cache(root)
    folder = previous / "sequence"
    saved = json.loads((folder / "summary.json").read_bytes())
    if (source.get("reserved_test_evaluated") is not False or saved.get("reserved_test_evaluated") is not False
            or saved["sources"]["rows_sha256"] != source["rows_sha256"]):
        raise ValueError("Expected the original P123 development sequences")
    parts = features.partition(records)
    if set(parts) != set(sources.CORE):
        raise ValueError("Incomplete P123 streams")
    checkpoint = folder / "model.pt"
    digest = sha(checkpoint)
    bundle = _load(checkpoint)
    rows, detail, arms, intervals = [], {}, {}, {}
    for arm in ARMS:
        weights = bundle["arms"][arm]
        panels = old._data(parts, arm)
        inventory = {k: p["tokens"] for k, p in panels.items()}
        if list(weights["vocabularies"].items()) != list(inventory.items()):
            raise ValueError("Sequence embedding offsets or vocabulary changed")
        models = {m: _network(weights, m, device) for m in ("gru", "bigru")}
        references, results, clusters = {}, {}, {}
        for name, panel in panels.items():
            if saved["training"][arm][name] != dict(groups=panel["groups"], positions=len(panel["train"][1]),
                                                    vocabulary=len(panel["tokens"])):
                raise ValueError("P123 training counts changed")
            train = parts[name]["train"]
            references[name] = _reference(train if arm == "full" else old._selected(train), panel)
            print(f"P138 · {arm} · {name} · {len(panel['validation'][1]):,} gaps", flush=True)
            results[name], clusters[name] = _diagnose(name, references[name], parts[name]["validation"], panel, models, device)
        intervals[arm] = _intervals(clusters)
        rows.extend(_rows(arm, results))
        detail[arm] = {k: v[1] for k, v in results.items()}
        arms[arm] = references
    replay = {(r["arm"] + "/" + r["corpus"], r["method"]): r for r in saved["rows"]}
    for row in rows:
        if row["method"] in old.METHODS:
            baseline = replay[row["dataset"], row["method"]]
            if (row["n"] != baseline["n"] or (row["method"] not in ("gru", "bigru") and
                    any(abs(row[key] - baseline[key]) > 1e-10 for key in ("top1", "top3")))):
                raise ValueError("P123 sequence comparison panel or count scores changed")
    if sha(checkpoint) != digest:
        raise ValueError("Sequence checkpoint changed")
    torch.save(dict(format=FORMAT, p123_sha256=digest, arms=arms), stage / "sequence.pt")
    csv_write(stage / "scores.csv", rows, list(rows[0]))
    return dict(rows=rows, details=detail, intervals_pp=intervals, draws=DRAWS,
                p123_sha256=digest, source_sha256=source["rows_sha256"],
                reserved_test_evaluated=False, seed=SEED, shuffles=SHUFFLES, neural_weight=NEURAL_WEIGHT,
                metadata_weight=META_WEIGHT, shrinkage=SHRINKAGE)


def predict(stage, previous, corpus, left, right, *, arm="full", metadata=None, k=5):
    """Use a verified P138 stage and the matching P123 sequence model to rank one gap."""
    if (arm not in ARMS or not isinstance(k, int) or k <= 0 or set(metadata or {}) - set(features.FIELDS)
            or any(not isinstance(s, (list, tuple)) or not 1 <= len(s) <= old.WIDTH
                   or any(not isinstance(t, str) or not t.strip() for t in s) for s in (left, right))):
        raise ValueError("Provide 1–4 tokens on each side and recognised metadata fields")
    memory = torch.load(Path(stage) / "sequence.pt", map_location="cpu", weights_only=True)
    checkpoint = Path(previous) / "sequence/model.pt"
    if memory["format"] != FORMAT or sha(checkpoint) != memory["p123_sha256"] or corpus not in memory["arms"][arm]:
        raise ValueError("Unknown corpus or different P123 sequence model")
    ref = memory["arms"][arm][corpus]
    weights = _load(checkpoint)["arms"][arm]
    if ref["tokens"] != weights["vocabularies"][corpus]:
        raise ValueError("Different token inventory")
    vocab = {token: i for i, token in enumerate(ref["tokens"])}
    context = [*left, *right]
    unknown = [t for t in context if t not in vocab]
    ids = [-2] * (old.WIDTH - len(left)) + [vocab.get(t, -1) for t in context] + [-2] * (old.WIDTH - len(right))
    net = _network(weights, "bigru", "cpu")
    base = _base(corpus, ref, torch.tensor([ids]), {"bigru": net}, "cpu")
    factors, support = Metadata(ref).factors(features.FIELDS, [features.metadata(metadata or {})])
    scores = _reweight(base["blend"], factors, [0])[0]
    ranked = np.argsort(-scores, kind="stable")[:k]
    candidates = [dict(token=ref["tokens"][i], score=float(scores[i]), counts=float(base["both_counts"][0, i]),
                       bigru=float(base["bigru"][0, i]), metadata_factor=float(factors[0, i]),
                       tied=int((scores == scores[i]).sum())) for i in ranked]
    return dict(corpus=corpus, arm=arm, method="blend_metadata", unknown=unknown,
                supported_fields=int(support[0]), candidates=candidates,
                all_context_unknown=len(unknown) == len(context),
                note="Uncalibrated rankings among training tokens. Ties appear in catalogue order.")
