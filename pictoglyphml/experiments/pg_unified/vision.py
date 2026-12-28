"""Independent script routing experiment on isolated handwritten or rendered signs."""
import base64
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SEED = 115
METHODS = ("script_top1", "script_top2", "known", "shared", "hard", "soft", "adaptive", "combined")


def _network(n):
    return nn.Sequential(
        nn.Conv2d(1, 8, 5, stride=2, padding=2), nn.ReLU(),
        nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(576, 64), nn.ReLU(), nn.Dropout(.15), nn.Linear(64, n))


def _augment(x):
    a, s, dx, dy = torch.rand(4, len(x)) * 2 - 1
    s = 1. + .07*s
    theta = torch.stack([s, .10*a, .09*dx, -.10*a, s, .09*dy], dim=1).reshape(-1, 2, 3)
    grid = F.affine_grid(theta, x.size(), align_corners=False)
    return F.grid_sample(x, grid, align_corners=False)


@torch.inference_mode()
def _prob(net, x):
    module, temp = net
    return torch.cat([module(z) for z in x.split(256)]).div(temp).softmax(1).numpy()


def _fit(train, calibration, size, epochs):
    x, y = train
    if set(y.tolist()) != set(range(size)):
        raise ValueError("Missing image classes in training")
    net = _network(size)
    optim = torch.optim.AdamW(net.parameters(), lr=.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim, epochs, eta_min=.00035)
    batch = min(192, max(32, len(y) // 12))
    for _ in range(epochs):
        for ix in torch.randperm(len(y)).split(batch):
            optim.zero_grad(set_to_none=True)
            loss = F.cross_entropy(net(_augment(x[ix])), y[ix])
            loss.backward()
            optim.step()
        schedule.step()
    net.eval()
    with torch.inference_mode():
        x, y = calibration
        logits = torch.cat([net(z) for z in x.split(256)])
        temp = min((i/10 for i in range(4, 41)), key=lambda t: float(F.cross_entropy(logits/t, y)))
    return net, temp


def _tensor(split, names, offsets=None):
    images, labels = [], []
    for i, name in enumerate(names):
        x, y = split[name]
        if len(x) != len(y) or x.shape[1:] != (576,) or x.dtype != np.uint8:
            raise ValueError("Invalid vision panel")
        images.append(x)
        labels.append(y + offsets[i] if offsets is not None else np.full(len(x), i))
    pixels = torch.from_numpy(np.concatenate(images)).float().reshape(-1, 1, 24, 24) / 255
    return pixels, torch.as_tensor(np.concatenate(labels), dtype=torch.long)


def _pack(net):
    module, temp = net
    def encode(t):
        return base64.b64encode(t.detach().numpy().astype("<f4").tobytes()).decode("ascii")
    return dict(temperature=temp, layers=[dict(w=encode(m.weight), b=encode(m.bias))
                                         for m in module if isinstance(m, (nn.Conv2d, nn.Linear))])


def _panel(split, names, offsets, router, experts, universal, weight=None):
    pixels, script = _tensor(split, names)
    _, target = _tensor(split, names, offsets)
    target, script = target.numpy(), script.numpy()
    probs = _prob(router, pixels)
    top = np.argsort(-probs, axis=1, kind="stable")[:, :2]
    ix = np.arange(len(target))
    scores, labels, panels = [], [], []
    for i, key in enumerate(names):
        visual = _prob(experts[key], pixels)
        active = (top == i).any(axis=1)
        panels.append(visual * (probs[:, i] * active)[:, None])
        best = visual.argmax(1)
        labels.append(best + offsets[i])
        scores.append(visual[ix, best] * probs[:, i])
    labels = np.stack(labels, axis=1)
    scores = np.stack(scores, axis=1)
    choose = np.where(scores[ix, top[:, 1]] > scores[ix, top[:, 0]], top[:, 1], top[:, 0])
    joint = _prob(universal, pixels)
    routed = np.concatenate(panels, axis=1)
    routed /= routed.sum(axis=1, keepdims=True)
    if weight is None:
        def loss(w):
            truth = (1-w)*joint[ix, target] + w*routed[ix, target]
            return float(-np.log(np.maximum(truth, 1e-12)).mean())
        weight = min((i/20 for i in range(21)), key=loss)
    combined = (1-weight)*joint + weight*routed
    outcomes = dict(script_top1=top[:, 0] == script, script_top2=(top == script[:, None]).any(axis=1),
                    known=labels[ix, script] == target, shared=joint.argmax(1) == target,
                    combined=combined.argmax(1) == target,
                    hard=labels[ix, top[:, 0]] == target, soft=labels[ix, choose] == target)
    return outcomes, probs.max(axis=1), script, weight


def select(outcomes, confidence, threshold):
    return np.where(confidence >= threshold, outcomes["hard"], outcomes["soft"])


def threshold_for(outcomes, confidence):
    """Charge one point of accuracy per extra specialist averaged across calibration queries."""
    def utility(t):
        return select(outcomes, confidence, t).mean() - .01 * (confidence < t).mean()
    return max((i / 20 for i in range(10, 21)), key=utility)


def _metrics(outcomes, mask, confidence, threshold):
    totals = {k: float(outcomes[k][mask].mean()) for k in METHODS}
    hard, soft = outcomes["hard"][mask], outcomes["soft"][mask]
    shared, combined = outcomes["shared"][mask], outcomes["combined"][mask]
    return dict(n=int(mask.sum()), **totals, combined_fixed=int((combined & ~shared).sum()),
                combined_broken=int((shared & ~combined).sum()), soft_fixed=int((soft & ~hard).sum()),
                soft_broken=int((hard & ~soft).sum()), mean_experts=1 + float((confidence[mask] < threshold).mean()))


def experiment(splits, info, epochs=40):
    train, calibration = splits["train"], splits["calibration"]
    names = list(info["names"])
    tokens = info["tokens"]
    if len(names) < 2 or any(set(s) != set(names) for s in splits.values()):
        raise ValueError("Expected matching script inventories")
    sizes = [len(tokens[name]) for name in names]
    offsets = np.cumsum([0] + sizes[:-1]).tolist()
    torch.manual_seed(SEED)
    print("Fitting visual router and joint baseline", flush=True)
    router = _fit(_tensor(train, names), _tensor(calibration, names), len(names), epochs)
    universal = _fit(_tensor(train, names, offsets), _tensor(calibration, names, offsets), sum(sizes), epochs)
    experts = {}
    for name, size in zip(names, sizes):
        print(f"Fitting {name} specialist · {size} character classes", flush=True)
        experts[name] = _fit(_tensor(train, [name], [0]), _tensor(calibration, [name], [0]), size, epochs)
    fitted = names, offsets, router, experts, universal
    truth, confidence, _, weight = _panel(calibration, *fitted)
    threshold = threshold_for(truth, confidence)
    validation = splits["validation"]
    results, confidence, script, _ = _panel(validation, *fitted, weight=weight)
    results["adaptive"] = select(results, confidence, threshold)
    metrics = _metrics(results, script >= 0, confidence, threshold)
    metrics["by_script"] = {key: _metrics(results, script == i, confidence, threshold) for i, key in enumerate(names)}
    samples = []
    rng = np.random.default_rng(SEED)
    for _ in range(2):
        for key in names:
            pixels, y = validation[key]
            j = rng.integers(len(y))
            samples.append(dict(label=f"Example {len(samples)+1}", corpus=key, token=tokens[key][y[j]], pixels=pixels[j].tolist()))
    print(f"Validation · {metrics['n']:,} crops · hard {metrics['hard']:.2%} · top two {metrics['soft']:.2%}", flush=True)
    return dict(names=info["names"], tokens=tokens, credit=info["credit"], samples=samples, metrics=metrics,
                threshold=threshold, seed=SEED, epochs=epochs, router=_pack(router),
                universal=_pack(universal), weight=weight,
                experts={key: _pack(net) for key, net in experts.items()})


def rendered(bundle, font_root):
    from . import glyphs
    splits, info = glyphs.render(bundle, Path(font_root))
    info["names"] = {key: bundle["scripts"][key][0] for key in glyphs.FONTS}
    info["tokens"] = {key: list(bundle["memories"][key]["vocab"]) for key in glyphs.FONTS}
    info["credit"] = "Noto fonts · SIL Open Font License. " + " ".join(
        dict.fromkeys(str(x["credit"]) for x in info["fonts"].values()))
    return splits, info
