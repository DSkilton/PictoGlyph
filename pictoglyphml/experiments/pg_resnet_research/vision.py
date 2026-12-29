"""P134–P137 and P139. Fit heads once per frozen ResNet and apply them without true routes."""
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..pg_extended_research.common import csv_write, sha
from ..pg_full_library import transfer
from ..pg_image_library import additional, context, model

FORMAT = "pg-resnet-reader-v1"
PHASES = {"shared": "P134", "known": "P134", "hard": "P135", "soft": "P135", "adaptive": "P135",
          "retrieval": "P136", "combined": "P136"}


def restore_latin(splits, info, data_root):
    """Restore train-archive reading order missing from P125. Match the exact deduplicated panel."""
    key = "litterarum"
    if key not in info["names"]:
        return info
    root = Path(data_root)
    original, meta = additional.load(root, root, [key])
    codes = {t: i for i, t in enumerate(info["tokens"][key])}
    records, held = {}, set()
    for part in ("validation", "calibration", "train"):
        tiles, labels = original[part][key]
        ix = [i for i, tile in enumerate(tiles) if tile.tobytes() not in held]
        actual = [codes.get(meta["tokens"][key][labels[i]], -1) if labels[i] >= 0 else -1 for i in ix]
        x, y = splits[part][key]
        if not np.array_equal(tiles[ix], x) or not np.array_equal(actual, y):
            raise ValueError(f"Latin {part} panel no longer matches the pinned line crops")
        records[part] = {key: [meta["records"][part][key][i] for i in ix]}
        if part != "train":
            held.update(row.tobytes() for images, _ in splits[part].values() for row in images)
    return dict(info, records=records)


def _ordered(splits, info, order):
    parents, pairs = {}, {}
    for part, panel in splits.items():
        start, paired = 0, []
        for key in order:
            rows = info.get("records", {}).get(part, {}).get(key, [])
            n = len(panel[key][0])
            if rows:
                if len(rows) != n:
                    raise ValueError("Misaligned reading order")
                for row in rows:
                    if row.get("sequence"):
                        parent = row["parent"]
                        if not parent or parents.setdefault((key, parent), part) != part:
                            raise ValueError("A reading-order parent crosses partitions")
                paired.extend((start+i, start+j) for i, j in context.previous(rows).items())
            start += n
        pairs[part] = np.asarray(paired, dtype=np.int64).reshape(-1, 2)
    return pairs


def _transitions(pairs, targets):
    counts = defaultdict(Counter)
    for target, previous in pairs:
        counts[int(targets[previous])][int(targets[target])] += 1
    return {a: {b: 1 + 8*n/(sum(row.values())+4) for b, n in row.items()} for a, row in counts.items()}


def _shuffled(pairs, seed):
    """Derange predecessors, forbidding the target itself as its own evidence."""
    rng = np.random.default_rng(seed)
    targets, preceding = pairs.T
    for _ in range(256):
        other = rng.permutation(preceding)
        if np.all((other != targets) & (other != preceding)):
            return other
    return None


def _adjust(probs, previous_ids, edges, weight):
    out = probs.copy()
    used = np.zeros(len(out), dtype=bool)
    if weight:
        for i, token in enumerate(previous_ids):
            support = edges.get(int(token))
            if support:
                for k, factor in support.items():
                    out[i, k] *= factor ** weight
                out[i] /= out[i].sum()
                used[i] = True
    return out, used


@torch.no_grad()
def _encode(net, tiles, device):
    batch = transfer._batch("resnet18", device)
    return torch.cat([net.encoder(model._float(x, device)).cpu() for x in tiles.split(batch)])


def _specialists(features, labels, groups, device, seed, epochs):
    """Train independent local classifiers on frozen 512-dimensional features."""
    torch.manual_seed(seed + 2)
    packed = nn.Linear(features.size(1), sum(k for k, _ in groups)).to(device)
    start, offset = 0, 0
    for size, count in groups:
        head = nn.Linear(features.size(1), size).to(device)
        x = features[start:start+count].to(device)
        y = labels[start:start+count].to(device) - offset
        opt = torch.optim.AdamW(head.parameters(), lr=.01)
        for _ in range(epochs):
            for ix in torch.randperm(count, device=device).split(min(1024, max(16, count//8))):
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(head(x[ix]), y[ix])
                loss.backward()
                opt.step()
        with torch.no_grad():
            packed.weight[offset:offset+size].copy_(head.weight)
            packed.bias[offset:offset+size].copy_(head.bias)
        start += count
        offset += size
    return packed.eval()


def _raw(bundle, z):
    net = bundle["net"]
    return dict(shared=net.sign(z), router=net.router(z), experts=bundle["experts"](z),
                retrieval=F.normalize(z, dim=1) @ bundle["centres"].T)


def _branches(raw, sizes, temperatures):
    router = (raw["router"]/temperatures["router"]).softmax(1)
    expert = torch.cat([x.softmax(1) for x in (raw["experts"]/temperatures["experts"]).split(sizes, dim=1)], dim=1)
    owner = torch.tensor([i for i, n in enumerate(sizes) for _ in range(n)], device=router.device)
    best = router.argsort(dim=1, descending=True, stable=True)[:, :2]
    scores = {k: (raw[k]/temperatures[k]).softmax(1) for k in ("shared", "retrieval")}
    first = best[:, :1] == owner
    scores["hard"] = expert * first
    soft = expert * router[:, owner] * (first | (best[:, 1:] == owner))
    scores["soft"] = soft / soft.sum(1, keepdim=True)
    return scores, router, expert, owner


@torch.inference_mode()
def _calibrate(bundle, z, labels, scripts, sizes, device, seed):
    rng = np.random.default_rng(seed)
    ix = torch.as_tensor(np.concatenate([rng.permutation(np.flatnonzero(scripts.numpy() == i))[:8192//len(sizes)]
                                         for i in range(len(sizes))]))
    raw = _raw(bundle, z[ix].to(device))
    y, s = labels[ix].to(device), scripts[ix].to(device)
    valid = y >= 0
    if not valid.any():
        raise ValueError("No supported calibration labels")
    temps = {"shared": bundle["temperature"]}
    for key in ("router", "experts", "retrieval"):
        grid = [.005, .01, .025, .05, .1, .25] if key == "retrieval" else [.5, .7, 1., 1.3, 1.7, 2.5, 4.]
        def loss(t):
            if key == "router":
                return F.cross_entropy(raw[key]/t, s)
            if key == "retrieval":
                return F.cross_entropy(raw[key]/t, y, ignore_index=-1)
            logp = torch.cat([part.log_softmax(1) for part in (raw[key]/t).split(sizes, dim=1)], dim=1)
            return F.nll_loss(logp, y, ignore_index=-1)
        temps[key] = grid[int(torch.stack([loss(t) for t in grid]).argmin())]
    p, router, _, _ = _branches(raw, sizes, temps)
    w = torch.bincount(s).double().reciprocal()[s] / len(sizes)
    hard, soft = [p[k].argmax(1) == y for k in ("hard", "soft")]
    def utility(t):
        first = router.amax(1) >= t
        return float((w*(torch.where(first, hard, soft).float() - .01*(~first))).sum())
    threshold = max((i/20 for i in range(10, 21)), key=utility)
    cols = ("shared", "soft", "retrieval")
    truth = {k: p[k][valid, y[valid]] for k in cols}
    def nll(mix):
        return float(-(w[valid]*model._blend(truth, mix).clamp_min(1e-12).log()).sum())
    grid = (dict(zip(cols, (a/10, b/10, (10-a-b)/10))) for a in range(10, -1, -1) for b in range(11-a))
    cal = dict(n=len(ix), temperatures=temps, threshold=threshold, weights=min(grid, key=nll))
    model._decide(p, router, cal)
    scores = {k: float((w*(prob.argmax(1) == y)).sum()) for k, prob in p.items()}
    cal.update(equal_script_top1=scores, chosen=max(scores, key=scores.get))
    return cal


@torch.inference_mode()
def _evaluate(bundle, z, sizes, cal, device, scripts=None):
    """Accumulate the chosen distribution on the host. Only the oracle receives true routes."""
    chosen, routes = [], []
    tops = defaultdict(list)
    batch = transfer._batch("resnet18", device)
    for i, features in enumerate(z.split(batch)):
        raw = _raw(bundle, features.to(device))
        scores, router, expert, owner = _branches(raw, sizes, cal["temperatures"])
        model._decide(scores, router, cal)
        chosen.append(scores[cal["chosen"]].cpu())
        if scripts is not None:
            ix = scripts[i*batch:i*batch+len(features)].to(device)
            scores["known"] = expert * (owner == ix[:, None])
            routes.append(router.argsort(dim=1, descending=True, stable=True)[:, :2].cpu())
            for key, p in scores.items():
                idx = p.argsort(dim=1, descending=True, stable=True)[:, :3]
                tops[key].append(idx.masked_fill(p.gather(1, idx) <= 0, -2).cpu())
    result = torch.cat(chosen).numpy()
    if not np.isfinite(result).all() or not np.allclose(result.sum(1), 1., atol=1e-5):
        raise ValueError("Invalid reader probabilities")
    return result, {k: torch.cat(v).numpy() for k, v in tops.items()}, torch.cat(routes).numpy() if routes else None


def _top(probs):
    ix = np.argsort(-probs, kind="stable")[:, :3]
    return np.where(np.take_along_axis(probs, ix, axis=1) > 0, ix, -2)


def _summary(phase, dataset, method, top, base, truth, scripts):
    if not len(top) or len(top) != len(truth) or len(base) != len(top):
        raise ValueError("No paired observations")
    good = top[:, 0] == truth
    reference = base[:, 0] == truth
    return dict(phase=phase, dataset=dataset, method=method, n=len(top),
                top1=float(good.mean()), top3=float((top == truth[:, None]).any(1).mean()),
                equal_script_top1=float(np.mean([good[scripts == k].mean() for k in np.unique(scripts)])),
                control_top1=float(reference.mean()), fixed=int((good & ~reference).sum()),
                broken=int((reference & ~good).sum()), unseen=int((truth < 0).sum()))


def _calibrate_context(probs, pairs, y, edges):
    if not len(pairs) or not edges:
        return 0.
    ix, before = pairs.T
    previous = probs[before].argmax(1)
    def accuracy(weight):
        p, _ = _adjust(probs[ix], previous, edges, weight)
        return int((p.argmax(1) == y[ix]).sum())
    return max((0., .25, .5, 1., 2.), key=accuracy)


def _context_trials(pairs, probs, edges, y, s, seed, weight, prefix):
    ix, before = pairs.T
    base = _top(probs[ix])
    previous = probs.argmax(1)
    other = _shuffled(pairs, seed)
    if other is None:
        return [], {}
    trials = {"image": (before, 0.), "ordered": (before, weight), "shuffled": (other, weight),
              "ordered_fixed": (before, 1.), "shuffled_fixed": (other, 1.)}
    rows, detail = [], {}
    for name, (partners, w) in trials.items():
        p, used = _adjust(probs[ix], previous[partners], edges, w)
        top = _top(p)
        row = _summary("P137", prefix, name, top, base, y[ix], s[ix])
        rows.append(dict(row, links_used=int(used.sum())))
        detail[name] = top[:, 0]
    return rows, detail


def _decisions(stage, truth, scripts, tops, confidence, keep, pairs, companion):
    def records():
        by_target = {int(i): (index, int(prev)) for index, (i, prev) in enumerate(pairs)}
        for i in range(len(truth)):
            index, prev = by_target.get(i, (None, None))
            yield dict(index=i, script_id=int(scripts[i]), target=int(truth[i]), previous=prev,
                       confidence=float(confidence[i]), retained=int(keep[i]),
                       **{k: int(v[i, 0]) for k, v in tops.items()},
                       **{k: int(v[index]) if index is not None else None for k, v in companion.items()})
    csv_write(stage / "decisions.csv", records(),
              ["index", "script_id", "target", "previous", "confidence", "retained", *tops, *companion])


def run(model_dir, splits, info, stage, device, *, seed):
    """Use verified P128/P133 training weights. The validation answers only enter scoring."""
    model_dir, stage = Path(model_dir), Path(stage)
    if any(stage.iterdir()):
        raise ValueError("Use a fresh reader stage")
    if info.get("reserved_test_evaluated", False) or set(splits) != set(additional.SPLITS):
        raise ValueError("Only development images may enter the reader")
    saved = json.loads((model_dir / "metrics.json").read_bytes())
    order, tokens = list(info["names"]), info["tokens"]
    if (saved["arch"] != "resnet18" or saved["reserved_test_evaluated"] or saved["order"] != order
            or saved["tokens"] != tokens or not 2 <= len(order) <= 8192):
        raise ValueError("Expected the original ResNet-18 vocabulary and development model")
    sizes = [len(tokens[k]) for k in order]
    if min(sizes) < 1 or any(len(set(tokens[k])) != len(tokens[k]) for k in order):
        raise ValueError("Invalid class inventory")
    train, calibration, validation = [model._panel(splits[k], order, sizes, k == "train") for k in additional.SPLITS]
    if [len(part[0]) for part in (train, calibration, validation)] != [saved[k] for k in ("n_train", "n_calibration", "n")]:
        raise ValueError("Development split size changed")
    pairs = _ordered(splits, info, order)
    edges = _transitions(pairs["train"], train[1])
    net = transfer._single_reader(model_dir, saved, device)
    print(f"P134 · frozen ResNet-18 · {len(train[0]):,} labelled crops · {len(order)} heads", flush=True)
    z = _encode(net, train[0], device)
    groups = list(zip(sizes, torch.bincount(train[2]).tolist(), strict=True))
    experts = _specialists(z, train[1], groups, device, seed, saved["epochs"])
    centres = model._centres(F.normalize(z, dim=1), train[1], sum(sizes)).to(device)
    del z
    bundle = dict(net=net, experts=experts, centres=centres, temperature=saved["calibration"]["temperature"])
    print("P135–P136 · calibrating gates and prototype retrieval", flush=True)
    z = _encode(net, calibration[0], device)
    cal = _calibrate(bundle, z, *calibration[1:], sizes, device, seed)
    cp, _, _ = _evaluate(bundle, z, sizes, cal, device)
    cal["context_weight"] = _calibrate_context(cp, pairs["calibration"], calibration[1].numpy(), edges)
    cal["confidence_cutoff"] = float(np.quantile(cp.max(1), .2))
    del cp, z
    print("P137 · testing genuine preceding crops with clean and masked images", flush=True)
    val_x, val_y, val_s = validation
    y, s = val_y.numpy(), val_s.numpy()
    probs, tops, routes = _evaluate(bundle, _encode(net, val_x, device), sizes, cal, device, val_s)
    base = tops["shared"]
    rows = [_summary(phase, "images", key, tops[key], base, y, s) for key, phase in PHASES.items()]
    per_script = []
    for script, key in enumerate(order):
        mask = s == script
        for k, phase in PHASES.items():
            per_script.append(_summary(phase, key, k, tops[k][mask], base[mask], y[mask], s[mask]))
    csv_write(stage/"alphabets.csv", per_script, list(per_script[0]))
    vp = pairs["validation"]
    companion = {}
    context_status = "BLOCKED_DATA"
    if len(vp) and edges and len(pairs["calibration"]):
        for dataset in ("ordered-clean", "ordered-masked"):
            scored = probs
            if dataset == "ordered-masked":
                ids = np.unique(vp)
                masked = val_x[ids].clone()
                masked[:, :, 8:16, 8:16] = 0
                scored = np.zeros_like(probs)
                scored[ids] = _evaluate(bundle, _encode(net, masked, device), sizes, cal, device)[0]
            part, detail = _context_trials(vp, scored, edges, y, s, seed, cal["context_weight"], dataset)
            if part:
                rows.extend(part)
                companion.update({dataset+"-"+k: v for k, v in detail.items()})
                context_status = "COMPLETE"
    chosen = tops[cal["chosen"]]
    confidence = probs.max(1)
    keep = confidence >= cal["confidence_cutoff"]
    rows.append(_summary("P139", "images", "chosen", chosen, base, y, s))
    if keep.any():
        held = _summary("P139", "accepted-images", "confidence", chosen[keep], base[keep], y[keep], s[keep])
        rows.append(dict(held, coverage=float(keep.mean())))
    _decisions(stage, y, s, tops, confidence, keep, vp, companion)
    print(f"P139 · {cal['chosen']} · {int(keep.sum()):,}/{len(y):,} images above calibration cutoff", flush=True)
    meta = dict(format=FORMAT, order=order, tokens=tokens, seed=seed, calibration=cal, epochs=saved["epochs"],
                backbone_sha256=sha(model_dir/"model.pt"), reserved_test_evaluated=False)
    torch.save(dict(meta=meta, encoder=net.cpu().state_dict(), experts=experts.cpu().state_dict(),
                    centres=centres.cpu(), edges=edges), stage/"vision.pt")
    return dict(**meta, rows=rows, alphabets=per_script, n_train=len(train[0]), n_validation=len(y), n_calibration=len(calibration[0]),
                context_status=context_status, n_ordered={k: len(p) for k, p in pairs.items()},
                coverage=float(keep.mean()), router_top1=float((routes[:, 0] == s).mean()),
                router_top2=float((routes == s[:, None]).any(1).mean()))


@torch.inference_mode()
def predict(stage, tiles, device="cpu", *, previous=None, topk=5):
    """Rank prepared ink tiles, with optional aligned preceding crops and no supplied script."""
    if not isinstance(topk, int) or topk < 1:
        raise ValueError("Choose at least one candidate")
    x = model._tiles(tiles)
    prior = model._tiles(previous) if previous is not None else None
    if prior is not None and len(x) != len(prior):
        raise ValueError("Supply one preceding image per query")
    state = torch.load(Path(stage)/"vision.pt", map_location="cpu", weights_only=True)
    meta = state["meta"]
    if meta["format"] != FORMAT or meta["reserved_test_evaluated"]:
        raise ValueError("Invalid reader checkpoint")
    vocab = [(k, token) for k in meta["order"] for token in meta["tokens"][k]]
    sizes = [len(meta["tokens"][k]) for k in meta["order"]]
    net = transfer._build("resnet18", sizes, device)
    net.load_state_dict(state["encoder"])
    head = nn.Linear(net.sign.in_features, len(vocab))
    head.load_state_dict(state["experts"])
    bundle = dict(net=net.eval(), experts=head.to(device).eval(), centres=state["centres"].to(device))
    cal = meta["calibration"]

    def rank(scores):
        return [dict(script=vocab[j][0], token=vocab[j][1], score=float(scores[j]))
                for j in np.argsort(-scores, kind="stable")[:topk] if scores[j] > 0]

    results = []
    size = transfer._batch("resnet18", device)
    for i, batch in enumerate(x.split(size)):
        p = _evaluate(bundle, _encode(net, batch, device), sizes, cal, device)[0]
        adjusted, used = p, np.zeros(len(batch), dtype=bool)
        if prior is not None and cal["context_weight"]:
            z = _encode(net, prior[i*size:i*size+len(batch)], device)
            previous_ids = _evaluate(bundle, z, sizes, cal, device)[0].argmax(1)
            adjusted, used = _adjust(p, previous_ids, state["edges"], cal["context_weight"])
        for original, scores, applied in zip(p, adjusted, used, strict=True):
            confidence = float(original.max())
            results.append(dict(method=cal["chosen"], abstain=confidence < cal["confidence_cutoff"],
                                confidence=confidence, confidence_cutoff=cal["confidence_cutoff"],
                                candidates=rank(scores), image_candidates=rank(original), context_used=bool(applied)))
    return results
