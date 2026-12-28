"""P119–P122. Train a reusable visual encoder, calibrate routing and audit paired decisions."""
import base64
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

METHODS = ("pixels", "scratch", "shared", "retrieval", "hard", "soft", "adaptive", "combined", "known")
D = 128


class Reader(nn.Module):
    def __init__(self, n, scripts):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 12, 5, 2, 2), nn.BatchNorm2d(12), nn.ReLU(),
            nn.Conv2d(12, 20, 3, 1, 1), nn.BatchNorm2d(20), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(20, 28, 3, 1, 1), nn.BatchNorm2d(28), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(252, D), nn.ReLU())
        self.sign = nn.Linear(D, n)
        self.router = nn.Linear(D, scripts)


def _tiles(x):
    if not isinstance(x, np.ndarray) or x.dtype != np.uint8 or x.ndim != 2 or x.shape[1] != 576 or not len(x):
        raise ValueError("Supply a non-empty uint8 matrix of flattened 24 × 24 tiles")
    return torch.from_numpy(np.require(x, requirements=['C', 'W'])).view(-1, 1, 24, 24)


def _panel(split, order, sizes, training=False):
    if set(split) != set(order):
        raise ValueError("Every split must contain the same scripts")
    samples, labels, scripts = [], [], []
    offset = 0
    for i, (key, size) in enumerate(zip(order, sizes)):
        x, y = split[key]
        y = np.asarray(y)
        if y.shape != (len(x),) or y.dtype.kind not in "iu" or y.min(initial=0) < -1 or y.max(initial=0) >= size:
            raise ValueError(f"Invalid labels for {key}. Use -1 for an unseen validation label")
        if training and set(y.tolist()) != set(range(size)):
            raise ValueError(f"Expected every training class for {key}")
        samples.append(_tiles(x))
        target = torch.as_tensor(y.astype(np.int64))
        labels.append(torch.where(target < 0, -1, target + offset))
        scripts.append(torch.full((len(x),), i, dtype=torch.long))
        offset += size
    return torch.cat(samples), torch.cat(labels), torch.cat(scripts)


def _float(x, device):
    return x.to(device=device, dtype=torch.float32, memory_format=torch.channels_last) / 255


def _augment(x):
    a, s, dx, dy = torch.rand(4, len(x), device=x.device) * 2 - 1
    s = 1. + .08*s
    theta = torch.stack([s, .13*a, .08*dx, -.13*a, s, .08*dy], dim=1).reshape(-1, 2, 3)
    return F.grid_sample(x, F.affine_grid(theta, x.size(), align_corners=False), align_corners=False)


def _fit_encoder(train, sizes, device, epochs, seed, ssl_epochs, unlabelled):
    torch.manual_seed(seed)
    net = Reader(sum(sizes), len(sizes)).to(device, memory_format=torch.channels_last)
    images, targets, scripts = train
    batch = min(384 if str(device).startswith("cuda") else 192, max(16, len(images)//12))
    if ssl_epochs:
        pool = images if unlabelled is None else torch.cat([images, _tiles(unlabelled)])
        decoder = nn.Linear(D, 576).to(device)
        opt = torch.optim.AdamW([*net.encoder.parameters(), *decoder.parameters()], lr=.003)
        for epoch in range(ssl_epochs):
            total = torch.zeros((), device=device)
            for ids in torch.randperm(len(pool)).split(batch):
                clean = _float(pool[ids], device)
                mask = F.interpolate((torch.rand(len(ids), 1, 8, 8, device=device) < .25).float(), scale_factor=3)
                corrupted = (clean * (1-mask) + .075 * torch.randn_like(clean)).clamp(0., 1.)
                recovered = decoder(net.encoder(corrupted)).sigmoid().view_as(clean)
                loss = ((recovered - clean).square() * (1 + 2*mask)).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                total += loss.detach() * len(ids)
            print(f"P119 · denoising {epoch+1}/{ssl_epochs} · loss {float(total)/len(pool):.5f}", flush=True)
    torch.manual_seed(seed + 1)
    opt = torch.optim.AdamW(net.parameters(), lr=.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=.00035)
    weights = torch.bincount(scripts).float().rsqrt().to(device)
    for epoch in range(epochs):
        total = torch.zeros((), device=device)
        for ids in torch.randperm(len(images)).split(batch):
            x = _augment(_float(images[ids], device))
            y, s = targets[ids].to(device), scripts[ids].to(device)
            embedding = F.dropout(net.encoder(x), .12)
            cost = F.cross_entropy(net.sign(embedding), y, reduction="none")
            cost = cost + .25 * F.cross_entropy(net.router(embedding), s, reduction="none")
            loss = (cost * weights[s]).sum() / weights[s].sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.detach() * len(ids)
        schedule.step()
        print(f"P120 · {'pretrained' if ssl_epochs else 'scratch'} {epoch+1}/{epochs} · loss {float(total)/len(images):.4f}", flush=True)
    return net.eval()


@torch.no_grad()
def _centres(x, y, n):
    sums = torch.zeros((n, x.shape[1]))
    for part, labels in zip(x.split(2048), y.split(2048)):
        sums.index_add_(0, labels, part.float())
    return F.normalize(sums, dim=1)


def _specialists(z, y, s, sizes, device, epochs, seed):
    torch.manual_seed(seed + 2)
    heads, offset = [], 0
    for i, size in enumerate(sizes):
        rows = s == i
        examples, targets = z[rows].to(device), y[rows].to(device) - offset
        head = nn.Linear(D, size).to(device)
        opt = torch.optim.AdamW(head.parameters(), lr=.01)
        batch = min(1024, max(16, len(targets)//8))
        for _ in range(epochs):
            for ix in torch.randperm(len(targets), device=device).split(batch):
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(head(examples[ix]), targets[ix])
                loss.backward()
                opt.step()
        heads.append(head.eval())
        offset += size
    packed = nn.Linear(D, sum(sizes)).to(device)
    with torch.no_grad():
        packed.weight.copy_(torch.cat([head.weight for head in heads]))
        packed.bias.copy_(torch.cat([head.bias for head in heads]))
    return packed.eval()


def _logits(bundle, x, device):
    model = bundle[bundle["backbone"]]
    features = {k: bundle[k].encoder(_float(x, device)) for k in ("scratch", "shared")}
    z = features[bundle["backbone"]]
    pixels = F.normalize(x.flatten(1).to(device).float(), dim=1)
    return dict(pixels=pixels @ bundle["pixels"].T, scratch=bundle["scratch"].sign(features["scratch"]),
                shared=bundle["shared"].sign(features["shared"]), router=model.router(z), experts=bundle["experts"](z),
                retrieval=F.normalize(z, dim=1) @ bundle["centres"].T, embedding=F.normalize(z, dim=1))


def _temperatures(logits, sizes, y, s):
    temps = {}
    for key in ("pixels", "scratch", "shared", "retrieval", "router", "experts"):
        grid = [.005, .01, .025, .05, .1, .25] if key in ("pixels", "retrieval") else [.5, .7, 1., 1.3, 1.7, 2.5, 4.]
        labels = s if key == "router" else y
        valid = labels >= 0
        if not valid.any():
            raise ValueError("No supported labels for calibration")
        raw = logits[key][valid]
        loss = []
        for t in grid:
            parts = (raw/t).split(sizes, dim=1) if key == "experts" else [raw/t]
            logprob = torch.cat([part.log_softmax(1) for part in parts], dim=1)
            loss.append(F.nll_loss(logprob, labels[valid]))
        temps[key] = grid[int(torch.stack(loss).argmin())]
    return temps


def _branches(logits, sizes, temps):
    result = {key: (logits[key]/temps[key]).softmax(1) for key in ("shared", "retrieval", "scratch", "pixels")}
    router = (logits["router"]/temps["router"]).softmax(1)
    expert = torch.cat([(part/temps["experts"]).softmax(1) for part in logits["experts"].split(sizes, dim=1)], dim=1)
    owner = torch.tensor([i for i, n in enumerate(sizes) for _ in range(n)], device=router.device)
    top = router.argsort(dim=1, descending=True, stable=True)[:, :2]
    first = top[:, :1] == owner
    result["hard"] = expert * first
    soft = (expert * router[:, owner]) * (first | (top[:, 1:] == owner))
    result["soft"] = soft / soft.sum(1, keepdim=True)
    return result, router, expert, owner


def _blend(result, weights):
    return sum(w*result[key] for key, w in weights.items() if w)


def _decide(result, router, calibration):
    result["adaptive"] = torch.where(router.amax(1, keepdim=True) >= calibration["threshold"], result["hard"], result["soft"])
    result["combined"] = _blend(result, calibration["weights"])


def _calibrate(bundle, panel, sizes, device):
    x, y, s = panel
    indices = []
    rng = np.random.default_rng(1901)
    for i in range(len(sizes)):
        ids = torch.where(s == i)[0].numpy()
        indices.extend(rng.permutation(ids)[:max(1, 8192//len(sizes))])
    ix = torch.as_tensor(indices)
    y, s = y[ix].to(device), s[ix].to(device)
    groups = [_logits(bundle, x[ids], device) for ids in ix.split(512)]
    logits = {key: torch.cat([part[key] for part in groups]) for key in groups[0]}
    temps = _temperatures(logits, sizes, y, s)
    result, router, _, _ = _branches(logits, sizes, temps)
    w = torch.bincount(s).float().reciprocal()[s] / len(sizes)
    confidence = router.amax(1)
    hard, soft = [result[k].argmax(1) == y for k in ("hard", "soft")]
    def utility(t):
        choose = confidence >= t
        return float(((torch.where(choose, hard, soft).float() - .01*(~choose)) * w).sum())
    threshold = max((i / 20 for i in range(10, 21)), key=utility)
    valid = y >= 0
    cols = ("shared", "soft", "retrieval", "scratch")
    truth = {k: result[k][valid, y[valid]] for k in cols}
    def loss(mix):
        return float(-(w[valid] * _blend(truth, mix).clamp_min(1e-12).log()).sum())
    grid = (dict(zip(cols, (a/10, b/10, c/10, (10-a-b-c)/10)))
            for a in range(11) for b in range(11-a) for c in range(11-a-b))
    calibration = dict(n=len(ix), temperatures=temps, threshold=threshold, weights=min(grid, key=loss))
    _decide(result, router, calibration)
    scores = {k: float(((result[k].argmax(1) == y)*w).sum()) for k in METHODS if k != "known"}
    calibration["equal_script_top1"] = scores
    chosen = max(("combined", "shared", "retrieval", "scratch", "adaptive", "soft", "hard", "pixels"), key=scores.get)
    return calibration, chosen


def _metrics(bundle, validation, order, sizes, calibration, device):
    x, y, s = validation
    hits = {m: [] for m in METHODS}
    top3 = {m: [] for m in METHODS}
    confidence, routed = [], []
    for batch, labels, script in zip(x.split(512), y.split(512), s.split(512)):
        raw = _logits(bundle, batch, device)
        result, router, expert, owner = _branches(raw, sizes, calibration["temperatures"])
        _decide(result, router, calibration)
        result["known"] = expert * (owner == script.to(device)[:, None])
        confidence.append(router.amax(1).cpu())
        routed.append(router.argsort(dim=1, descending=True, stable=True)[:, :2].cpu())
        labels = labels.to(device)
        for m, p in result.items():
            hits[m].append((p.argmax(1) == labels).cpu())
            true = p.gather(1, labels.clamp_min(0)[:, None])
            ahead = (p > true) | ((p == true) & (torch.arange(p.shape[1], device=device) < labels[:, None]))
            top3[m].append(((labels >= 0) & (true[:, 0] > 0) & (ahead.sum(1) < 3)).cpu())
    routed = torch.cat(routed)
    confidence = torch.cat(confidence)
    base = torch.cat(hits["scratch"])
    metrics = {}
    for method in METHODS:
        top, three = torch.cat(hits[method]), torch.cat(top3[method])
        def score(ix):
            n = int(ix.sum())
            fixed = int((ix & top & ~base).sum())
            broken = int((ix & ~top & base).sum())
            return dict(n=n, top1=int(top[ix].sum())/n, top3=int(three[ix].sum())/n,
                        fixed=fixed, broken=broken, gain_pp=100*(fixed-broken)/n)
        row = score(s >= 0)
        row["by_script"] = {key: score(s == i) for i, key in enumerate(order)}
        row["equal_script_top1"] = sum(v["top1"] for v in row["by_script"].values()) / len(order)
        metrics[method] = row
    n = len(s)
    diagnostics = dict(script_top1=int((routed[:, 0] == s).sum()) / n,
                       script_top2=int((routed == s[:, None]).any(1).sum()) / n,
                       mean_experts=1 + int((confidence < calibration["threshold"]).sum())/n,
                       unseen=int((y < 0).sum()))
    return metrics, diagnostics


def _encoded(value):
    raw = value.detach().cpu().numpy().astype("<f4", copy=False).tobytes()
    return base64.b64encode(raw).decode("ascii")


def _dense(layer):
    return dict(w=_encoded(layer.weight), b=_encoded(layer.bias))


def _portable(net):
    layers = []
    for i in (0, 3, 7):
        conv = nn.utils.fusion.fuse_conv_bn_eval(net.encoder[i], net.encoder[i+1])
        layers.append(_dense(conv))
    return dict(layers=layers + [_dense(net.encoder[12])], sign=_dense(net.sign), router=_dense(net.router))


def _json(path, record):
    path.write_text(json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf8")


@torch.inference_mode()
def _choose_encoder(scratch, shared, cal, device):
    x, y, s = cal
    scores = {}
    for key, net in (("scratch", scratch), ("shared", shared)):
        outputs = [net.sign(net.encoder(_float(batch, device))).argmax(1).cpu() for batch in x.split(512)]
        correct = torch.cat(outputs) == y
        scripts = torch.unique(s)
        scores[key] = sum(float(correct[s == i].double().mean()) for i in scripts) / len(scripts)
    return max(scores, key=scores.get)


def _check_unlabelled(unlabelled, cal, val):
    if unlabelled is None:
        return
    _tiles(unlabelled)
    held = {row.tobytes() for panel in (cal, val) for row in panel[0].numpy()}
    if any(row.tobytes() in held for row in unlabelled):
        raise ValueError("An unlabelled tile matches calibration or validation")


def fit(splits, info, device, stage: Path, *, epochs=14, seed=119, unlabelled=None):
    stage = Path(stage)
    order = list(info["names"])
    sizes = [len(info["tokens"][key]) for key in order]
    if len(order) < 2 or set(splits) != {"train", "calibration", "validation"} or epochs <= 0 or min(sizes) == 0:
        raise ValueError("Expected at least two scripts and three development partitions")
    if info.get("reserved_test_evaluated", False) or any(len(set(info["tokens"][k])) != len(info["tokens"][k]) for k in order):
        raise ValueError("Check development inputs and token identities")
    train = _panel(splits["train"], order, sizes, True)
    cal = _panel(splits["calibration"], order, sizes)
    val = _panel(splits["validation"], order, sizes)
    _check_unlabelled(unlabelled, cal, val)
    ssl_epochs = max(1, epochs//3)
    scratch = _fit_encoder(train, sizes, device, epochs, seed, 0, None)
    shared = _fit_encoder(train, sizes, device, epochs, seed, ssl_epochs, unlabelled)
    backbone = _choose_encoder(scratch, shared, cal, device)
    selected = scratch if backbone == "scratch" else shared
    x, y, scripts = train
    print(f"P119 · regenerating {len(x):,} train-only gallery vectors", flush=True)
    with torch.no_grad():
        z = torch.cat([selected.encoder(_float(batch, device)).cpu() for batch in x.split(512)])
    gallery = F.normalize(z, dim=1)
    np.save(stage / "gallery.npy", gallery.numpy(), allow_pickle=False)
    np.save(stage / "gallery_labels.npy", y.numpy(), allow_pickle=False)
    print(f"P121 · fitting {len(sizes)} specialist heads", flush=True)
    experts = _specialists(z, y, scripts, sizes, device, epochs, seed)
    bundle = dict(backbone=backbone, scratch=scratch, shared=shared, experts=experts,
                  pixels=_centres(x.flatten(1), y, sum(sizes)).to(device), centres=_centres(gallery, y, sum(sizes)).to(device))
    print("P122 · calibrating and scoring paired methods", flush=True)
    with torch.inference_mode():
        calibration, chosen = _calibrate(bundle, cal, sizes, device)
        metrics, diagnostics = _metrics(bundle, val, order, sizes, calibration, device)
    result = dict(backbone=backbone, order=order, names=info["names"], tokens=info["tokens"], seed=seed, epochs=epochs, ssl_epochs=ssl_epochs,
                  n_train=len(y), n_unlabelled=len(unlabelled) if unlabelled is not None else 0, n_calibration=len(cal[0]),
                  calibration=calibration, methods=list(METHODS), metrics=metrics, diagnostics=diagnostics, chosen=chosen,
                  reserved_test_evaluated=False)
    state = dict(result=result, shared=shared.cpu().state_dict(), scratch=scratch.cpu().state_dict(),
                 experts=experts.cpu().state_dict(), pixels=bundle["pixels"].cpu(), centres=bundle["centres"].cpu())
    torch.save(state, stage / "model.pt")
    portable = dict(backbone=backbone, order=order, names=info["names"], tokens=info["tokens"], calibration=calibration, chosen=chosen,
                    shared=_portable(shared), scratch=_portable(scratch), experts=_dense(experts),
                    pixels=_encoded(state["pixels"]), centres=_encoded(state["centres"]))
    _json(stage / "model.json", portable)
    _json(stage / "metrics.json", result)
    return result


def _restore(stage, device):
    state = torch.load(Path(stage) / "model.pt", map_location="cpu", weights_only=True)
    result = state["result"]
    sizes = [len(result["tokens"][k]) for k in result["order"]]
    for key in ("scratch", "shared", "experts"):
        module = nn.Linear(D, sum(sizes)) if key == "experts" else Reader(sum(sizes), len(sizes))
        module.load_state_dict(state[key])
        state[key] = module.to(device).eval()
    state["backbone"] = result["backbone"]
    for key in ("pixels", "centres"):
        state[key] = state[key].to(device)
    return state, result, sizes


@torch.inference_mode()
def infer(stage, tiles, device="cpu", *, method="combined", script=None):
    bundle, result, sizes = _restore(stage, device)
    if method == "chosen":
        method = result["chosen"]
    if method not in METHODS or (method == "known" and script not in result["order"]):
        raise ValueError("Unknown method or missing known script")
    outputs = []
    for batch in _tiles(tiles).split(512):
        raw = _logits(bundle, batch, device)
        predictions, router, expert, owner = _branches(raw, sizes, result["calibration"]["temperatures"])
        _decide(predictions, router, result["calibration"])
        if method == "known":
            predictions["known"] = expert * (owner == result["order"].index(script))
        outputs.append((predictions[method].cpu(), raw["embedding"].cpu(), router.cpu()))
    return tuple(torch.cat(parts).numpy() for parts in zip(*outputs))


def predict(stage, tiles, device="cpu", *, method="combined", topk=5, script=None):
    if topk < 1:
        raise ValueError("Need at least one prediction")
    stage = Path(stage)
    probs, z, router = infer(stage, tiles, device, method=method, script=script)
    labels = np.load(stage / "gallery_labels.npy", mmap_mode="r", allow_pickle=False)
    gallery = np.load(stage / "gallery.npy", mmap_mode="r", allow_pickle=False)
    data = json.loads((stage / "metrics.json").read_bytes())
    keys = data["order"]
    classes = [(key, token) for key in keys for token in data["tokens"][key]]
    owner = np.array([keys.index(key) for key, token in classes])[labels]
    starts = np.searchsorted(owner, np.arange(len(keys)))
    def describe(i, score):
        key, token = classes[i]
        return dict(script=key, token=token, score=float(score))
    result = []
    for p, emb, r in zip(probs, z, router):
        scores = gallery @ emb
        result.append(dict(candidates=[describe(i, p[i]) for i in np.argsort(-p, kind="stable")[:topk] if p[i] > 0],
                           scripts=[dict(script=keys[i], score=float(r[i])) for i in np.argsort(-r, kind="stable")],
                           neighbours=[dict(**describe(labels[i], scores[i]), index=int(i - starts[owner[i]]))
                                       for i in np.argsort(-scores, kind="stable")[:topk]]))
    return result
