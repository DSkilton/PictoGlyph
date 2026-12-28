"""Paired compact residual and ResNet-18 comparisons to the scratch reader."""
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from . import model


class ResidualBlock(nn.Module):
    def __init__(self, incoming, width, stride):
        super().__init__()
        self.path = nn.Sequential(
            nn.Conv2d(incoming, width, 3, stride, 1, bias=False), nn.BatchNorm2d(width), nn.ReLU(),
            nn.Conv2d(width, width, 3, 1, 1, bias=False), nn.BatchNorm2d(width))
        self.shortcut = nn.Identity() if incoming == width and stride == 1 else nn.Sequential(
            nn.Conv2d(incoming, width, 1, stride, bias=False), nn.BatchNorm2d(width))

    def forward(self, x):
        return F.relu(self.path(x) + self.shortcut(x))


class ResidualReader(nn.Module):
    def __init__(self, classes, scripts):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 12, 5, 2, 2, bias=False), nn.BatchNorm2d(12), nn.ReLU(),
            ResidualBlock(12, 12, 1), ResidualBlock(12, 20, 2), ResidualBlock(20, 28, 2),
            nn.Flatten(), nn.Linear(252, model.D), nn.ReLU())
        self.sign = nn.Linear(model.D, classes)
        self.router = nn.Linear(model.D, scripts)


class ResNet18Reader(nn.Module):
    def __init__(self, classes, scripts):
        super().__init__()
        layers = [nn.Conv2d(1, 64, 3, 1, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU()]
        incoming = 64
        for width in (64, 128, 256, 512):
            layers.append(ResidualBlock(incoming, width, 1 if width == incoming else 2))
            layers.append(ResidualBlock(width, width, 1))
            incoming = width
        self.encoder = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.sign = nn.Linear(512, classes)
        self.router = nn.Linear(512, scripts)
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")


def _layout(device):
    return torch.contiguous_format if torch.device(device).type == "cpu" else torch.channels_last


def _train(train, sizes, device, epochs, seed, resnet18):
    torch.manual_seed(seed)
    architecture = ResNet18Reader if resnet18 else ResidualReader
    name = "ResNet-18" if resnet18 else "Residual"
    net = architecture(sum(sizes), len(sizes)).to(device, memory_format=_layout(device))
    images, targets, scripts = train
    batch = min(384 if str(device).startswith("cuda") else 192, max(16, len(images)//12))
    if resnet18:
        batch = min(batch, 96 if torch.device(device).type == "cuda" else 32)
    torch.manual_seed(seed + 1)
    opt = torch.optim.AdamW(net.parameters(), lr=.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=.00035)
    weights = torch.bincount(scripts).float().rsqrt().to(device)
    for epoch in range(epochs):
        total = torch.zeros((), device=device)
        for ids in torch.randperm(len(images)).split(batch):
            x = model._augment(model._float(images[ids], device))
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
        print(f"{name} · supervised {epoch+1}/{epochs} · loss {float(total)/len(images):.4f}", flush=True)
    return net.eval()


@torch.inference_mode()
def _score(net, scratch, temperature, validation, order, device):
    tiles, y, scripts = validation
    hits, top3, baseline = [], [], []
    for x, labels in zip(tiles.split(512), y.split(512)):
        x = model._float(x, device)
        labels = labels.to(device)
        base = (scratch.sign(scratch.encoder(x)) / temperature).softmax(1)
        baseline.append((base.argmax(1) == labels).cpu())
        if isinstance(net, ResNet18Reader):
            logits = torch.cat([net.sign(net.encoder(part)) for part in x.split(128)])
        else:
            logits = net.sign(net.encoder(x))
        hits.append((logits.argmax(1) == labels).cpu())
        top = logits.argsort(dim=1, descending=True, stable=True)[:, :3]
        top3.append((top == labels[:, None]).any(1).cpu())
    hit, three, original = map(torch.cat, (hits, top3, baseline))
    def score(ix):
        n = int(ix.sum())
        fixed, broken = int((ix & hit & ~original).sum()), int((ix & ~hit & original).sum())
        return dict(n=n, top1=int(hit[ix].sum())/n, top3=int(three[ix].sum())/n,
                    fixed=fixed, broken=broken, gain_pp=100*(fixed-broken)/n)
    result = score(scripts >= 0)
    result["by_script"] = {key: score(scripts == i) for i, key in enumerate(order)}
    result["equal_script_top1"] = sum(r["top1"] for r in result["by_script"].values()) / len(order)
    return result


def fit(splits, info, device, stage, *, epochs=24, seed=119, resnet18=False):
    stage = Path(stage)
    name = "resnet18" if resnet18 else "residual"
    if (stage / f"{name}.pt").exists() or (stage / f"{name}.json").exists():
        raise ValueError("Residual comparison already exists")
    if set(splits) != {"train", "calibration", "validation"} or info.get("reserved_test_evaluated", False):
        raise ValueError("Only development partitions can enter the residual comparison")
    saved = json.loads((stage / "metrics.json").read_text(encoding="utf8"))
    order = list(info["names"])
    if saved["order"] != order or saved["tokens"] != info["tokens"] or saved["epochs"] != epochs or saved["seed"] != seed:
        raise ValueError("Match the original alphabet vocabulary, supervised epochs and seed")
    checkpoint = torch.load(stage / "model.pt", map_location="cpu", weights_only=True)
    if checkpoint["result"] != saved or saved["reserved_test_evaluated"]:
        raise ValueError("The supplied results and scratch model must match")
    sizes = [len(info["tokens"][key]) for key in order]
    train = model._panel(splits["train"], order, sizes, True)
    validation = model._panel(splits["validation"], order, sizes)
    if len(train[0]) != saved["n_train"] or len(validation[0]) != saved["metrics"]["scratch"]["n"]:
        raise ValueError("Expected the same training and validation panel lengths")
    scratch = model.Reader(sum(sizes), len(order)).to(device, memory_format=torch.channels_last)
    scratch.load_state_dict(checkpoint["scratch"])
    net = _train(train, sizes, device, epochs, seed, resnet18)
    result = _score(net, scratch.eval(), saved["calibration"]["temperatures"]["scratch"], validation, order, device)
    torch.save(dict(model=net.cpu().state_dict(), order=order, tokens=info["tokens"], seed=seed, epochs=epochs,
                    reserved_test_evaluated=False), stage / f"{name}.pt")
    model._json(stage / f"{name}.json", result)
    return result


@torch.inference_mode()
def infer(stage, tiles, device="cpu", *, resnet18=False):
    name = "resnet18" if resnet18 else "residual"
    state = torch.load(Path(stage) / f"{name}.pt", map_location="cpu", weights_only=True)
    count = sum(len(state["tokens"][key]) for key in state["order"])
    architecture = ResNet18Reader if resnet18 else ResidualReader
    net = architecture(count, len(state["order"])).to(device, memory_format=_layout(device))
    net.load_state_dict(state["model"])
    net.eval()
    return torch.cat([net.sign(net.encoder(model._float(x, device))).softmax(1).cpu()
                      for x in model._tiles(tiles).split(128 if resnet18 else 512)]).numpy()
