"""Train on a memory-mapped image library, then evaluate on an independent labelled panel."""
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..pg_image_library import model, residual

ARCHES = ("cnn", "residual", "resnet18", "gru", "bigru")
WINDOW = 131072


class RowEncoder(nn.Module):
    def __init__(self, bidirectional):
        super().__init__()
        self.gru = nn.GRU(24, model.D // (2 if bidirectional else 1), batch_first=True, bidirectional=bidirectional)

    def forward(self, x):
        _, state = self.gru(x[:, 0].contiguous())
        return state.transpose(0, 1).reshape(len(x), model.D)


class RowReader(nn.Module):
    def __init__(self, classes, scripts, bidirectional):
        super().__init__()
        self.encoder = RowEncoder(bidirectional)
        self.sign = nn.Linear(model.D, classes)
        self.router = nn.Linear(model.D, scripts)


def _build(arch, sizes, device):
    args = sum(sizes), len(sizes)
    if arch in {"gru", "bigru"}:
        return RowReader(*args, bidirectional=arch == "bigru").to(device)
    factory = dict(cnn=model.Reader, residual=residual.ResidualReader, resnet18=residual.ResNet18Reader)[arch]
    layout = torch.channels_last if arch == "cnn" else residual._layout(device)
    return factory(*args).to(device, memory_format=layout)


def _batch(arch, device):
    gpu = torch.device(device).type == "cuda"
    if arch == "resnet18":
        return 96 if gpu else 32
    return 384 if gpu else 192


def _sha(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def _atomic(path, write):
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        try:
            write(f)
            f.flush()
            os.fsync(f.fileno())
            f.close()
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)


class _Progress:
    def __init__(self, folder, config):
        self.folder = None if folder is None else Path(folder)
        self.config = config
        self.slot = 1
        self.gpu = torch.device(config["device"]).type == "cuda"
        if self.folder is not None:
            if self.folder.is_symlink():
                raise ValueError("Use a private checkpoint folder")
            self.folder.mkdir(parents=True, exist_ok=True)
            self.index = self.folder / "progress.json"

    def load(self):
        if self.folder is None:
            return None
        if self.index.is_symlink():
            raise ValueError("Checkpoint index is a link")
        if not self.index.exists():
            return None
        index = json.loads(self.index.read_bytes())
        if index["slot"] not in (0, 1):
            raise ValueError("Invalid checkpoint slot")
        path = self.folder / f"state-{index['slot']}.pt"
        if path.is_symlink() or not path.is_file() or _sha(path) != index["sha256"]:
            raise ValueError("Checkpoint checksum mismatch")
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["config"] != self.config or state["cursor"] != index["cursor"]:
            raise ValueError("Checkpoint configuration or cursor changed")
        self.slot = index["slot"]
        print("Resuming", state["cursor"], flush=True)
        return state

    def restore(self, state, net, opt, decoder=None, schedule=None):
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["optimizer"])
        if decoder is not None:
            decoder.load_state_dict(state["decoder"])
        if schedule is not None:
            schedule.load_state_dict(state["schedule"])
        torch.set_rng_state(state["rng"])
        if self.gpu:
            torch.cuda.set_rng_state(state["cuda"], device=self.config["device"])

    def save(self, cursor, net, opt, decoder=None, schedule=None):
        if self.folder is None:
            return
        state = dict(config=self.config, cursor=cursor, net=net.state_dict(), optimizer=opt.state_dict(),
                     rng=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(self.config["device"]) if self.gpu else None,
                     decoder=decoder.state_dict() if decoder is not None else None,
                     schedule=schedule.state_dict() if schedule is not None else None)
        slot = 1 - self.slot
        path = self.folder / f"state-{slot}.pt"
        _atomic(path, lambda f: torch.save(state, f))
        record = dict(slot=slot, sha256=_sha(path), cursor=cursor)
        _atomic(self.index, lambda f: f.write(json.dumps(record, allow_nan=False).encode()))
        self.slot = slot


def _windows(n, seed, epoch, skip):
    count = (n + WINDOW - 1) // WINDOW
    blocks = np.random.default_rng([seed, epoch, 0]).permutation(count)
    for i in range(skip, count):
        offset = int(blocks[i]) * WINDOW
        size = min(n-offset, WINDOW)
        order = np.random.default_rng([seed, epoch, i+1]).permutation(size)
        yield i, offset, order


def _denoise(net, decoder, opt, tiles, device):
    clean = model._float(tiles, device)
    mask = F.interpolate((torch.rand(len(tiles), 1, 8, 8, device=device) < .25).float(), scale_factor=3)
    corrupted = (clean*(1-mask) + .075*torch.randn_like(clean)).clamp(0., 1.)
    recovered = decoder(net.encoder(corrupted)).sigmoid().view_as(clean)
    loss = ((recovered-clean).square() * (1+2*mask)).mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    return loss.detach()


def _pretrain(net, pool, panels, progress, state):
    cfg = progress.config
    arch, device, passes = cfg["arch"], cfg["device"], cfg["passes"]
    batch = _batch(arch, device)
    if not passes:
        return []
    decoder = nn.Linear(net.sign.in_features, 576).to(device)
    opt = torch.optim.AdamW([*net.encoder.parameters(), *decoder.parameters()], lr=.003)
    cursor = dict(phase="denoise", epoch=0, window=0, exposures=0, loss=0., history=[])
    if state is not None:
        progress.restore(state, net, opt, decoder=decoder)
        cursor = state["cursor"]
    held = {row.tobytes() for panel in panels for row in panel[0].numpy()}
    for epoch in range(cursor["epoch"], passes):
        for i, offset, order in _windows(len(pool), cfg["seed"], epoch, cursor["window"]):
            block = np.array(pool[offset:offset+len(order)], order="C", copy=True)
            if not epoch and any(row.tobytes() in held for row in block):
                raise ValueError("Library contains a calibration or validation tile")
            images = model._tiles(block)
            total = torch.zeros((), device=device)
            for ix in torch.from_numpy(order).split(batch):
                total += _denoise(net, decoder, opt, images[ix], device)*len(ix)
            cursor["loss"] += float(total)
            cursor["exposures"] += len(order)
            cursor["window"] = i + 1
            seen = cursor["exposures"] - epoch * len(pool)
            mean = cursor["loss"] / seen
            if seen == len(pool):
                cursor["history"].append(mean)
                cursor.update(epoch=epoch+1, window=0, loss=0.)
            print(f"{arch} · denoising {epoch+1}/{passes} · {seen:,}/{len(pool):,} tiles · loss {mean:.6f}", flush=True)
            progress.save(cursor, net, opt, decoder=decoder)
    if cursor["exposures"] != len(pool)*passes or len(cursor["history"]) != passes:
        raise ValueError("Incomplete library coverage")
    return cursor["history"]


def _supervise(net, train, history, progress, state):
    cfg = progress.config
    arch, device, epochs = cfg["arch"], cfg["device"], cfg["epochs"]
    images, targets, scripts = train
    batch = min(_batch(arch, device), max(16, len(images)//12))
    torch.manual_seed(cfg["seed"]+1)
    opt = torch.optim.AdamW(net.parameters(), lr=.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=.00035)
    weights = torch.bincount(scripts).float().rsqrt().to(device)
    cursor = dict(phase="supervised", epoch=0, exposures=cfg["n_unlabelled"]*cfg["passes"], history=history)
    if state is not None:
        progress.restore(state, net, opt, schedule=schedule)
        cursor = state["cursor"]
    for epoch in range(cursor["epoch"], epochs):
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
        cursor["epoch"] = epoch+1
        print(f"{arch} · supervised {epoch+1}/{epochs} · loss {float(total)/len(images):.4f}", flush=True)
        progress.save(cursor, net, opt, schedule=schedule)
    return net.eval()


def _cnn(net, train, calibration, validation, sizes, result, stage, device):
    epochs, seed = result["epochs"], result["seed"]
    scratch = model._fit_encoder(train, sizes, device, epochs, seed, 0, None) if result["passes"] else net
    x, y, scripts = train
    print("cnn · fitting specialist heads and training gallery", flush=True)
    with torch.no_grad():
        z = torch.cat([net.encoder(model._float(batch, device)).cpu() for batch in x.split(512)])
    gallery = F.normalize(z, dim=1)
    np.save(stage / "gallery.npy", gallery.numpy(), allow_pickle=False)
    np.save(stage / "gallery_labels.npy", y.numpy(), allow_pickle=False)
    experts = model._specialists(z, y, scripts, sizes, device, epochs, seed)
    bundle = dict(backbone="shared", scratch=scratch, shared=net, experts=experts,
                  pixels=model._centres(x.flatten(1), y, sum(sizes)).to(device),
                  centres=model._centres(gallery, y, sum(sizes)).to(device))
    with torch.inference_mode():
        calibrated, chosen = model._calibrate(bundle, calibration, sizes, device)
        metrics, diagnostics = model._metrics(bundle, validation, result["order"], sizes, calibrated, device)
    result.update(backbone="shared", calibration=calibrated, methods=list(model.METHODS), metrics=metrics,
                  diagnostics=diagnostics, chosen=chosen)
    return dict(result=result, shared=net.cpu().state_dict(), scratch=scratch.cpu().state_dict(),
                experts=experts.cpu().state_dict(), pixels=bundle["pixels"].cpu(), centres=bundle["centres"].cpu())


@torch.inference_mode()
def _single(net, calibration, validation, result, device):
    batch = _batch(result["arch"], device)
    grid = (.5, .7, 1., 1.3, 1.7, 2.5, 4.)
    nll = torch.zeros(len(grid), device=device)
    for x, y in zip(calibration[0].split(batch), calibration[1].split(batch)):
        logits = net.sign(net.encoder(model._float(x, device)))
        labels = y.to(device)
        for i, temp in enumerate(grid):
            nll[i] += F.cross_entropy(logits/temp, labels, ignore_index=-1, reduction="sum")
    temperature = grid[int(nll.argmin())] if (calibration[1] >= 0).any() else 1.
    x, y, s = validation
    hits, hits3 = [], []
    for tiles, labels in zip(x.split(batch), y.split(batch)):
        scores = (net.sign(net.encoder(model._float(tiles, device)))/temperature).softmax(1)
        labels = labels.to(device)
        hits.append((scores.argmax(1) == labels).cpu())
        top = scores.argsort(dim=1, descending=True, stable=True)[:, :3]
        hits3.append(((top == labels[:, None]) & (scores.gather(1, top) > 0)).any(1).cpu())
    hit, hit3 = torch.cat(hits), torch.cat(hits3)
    def score(ix):
        n = int(ix.sum())
        return dict(n=n, top1=int(hit[ix].sum())/n, top3=int(hit3[ix].sum())/n)
    row = score(s >= 0)
    row["by_script"] = {k: score(s == i) for i, k in enumerate(result["order"])}
    row["equal_script_top1"] = sum(r["top1"] for r in row["by_script"].values()) / len(result["order"])
    result.update(calibration=dict(temperature=temperature), methods=["shared"], metrics=dict(shared=row),
                  diagnostics=dict(unseen=int((y < 0).sum())), chosen="shared")
    return dict(result=result, shared=net.cpu().state_dict())


def _panel_digest(panels):
    digest = sha256()
    for panel in panels:
        for tensor in panel:
            digest.update(memoryview(tensor.numpy()).cast("B"))
    return digest.hexdigest()


def run(arch, pool, splits, info, stage, device, *, passes=1, epochs=24, seed=119, resume_dir=None):
    stage = Path(stage)
    if arch not in ARCHES or passes < 0 or epochs < 1 or seed < 0:
        raise ValueError("Check architecture, pass count, supervised epochs and seed")
    if info.get("reserved_test_evaluated", False) or set(splits) != {"train", "calibration", "validation"}:
        raise ValueError("Expected development partitions only")
    if passes and (not isinstance(pool, np.ndarray) or pool.dtype != np.uint8 or pool.ndim != 2 or pool.shape[1] != 576 or not len(pool)):
        raise ValueError("Supply the nonempty approved uint8 library of flattened 24 × 24 tiles")
    if any((stage / f).exists() for f in ("model.pt", "metrics.json", "gallery.npy", "gallery_labels.npy")):
        raise ValueError("Use a clean output stage for transfer")
    order = list(info["names"])
    sizes = [len(info["tokens"][key]) for key in order]
    if len(order) < 2 or min(sizes) < 1 or any(len(set(info["tokens"][key])) != n for key, n in zip(order, sizes)):
        raise ValueError("Invalid alphabet or token vocabulary")
    train = model._panel(splits["train"], order, sizes, True)
    cal = model._panel(splits["calibration"], order, sizes)
    val = model._panel(splits["validation"], order, sizes)
    stage.mkdir(parents=True, exist_ok=True)
    count = len(pool) if pool is not None else 0
    result = dict(arch=arch, order=order, tokens=info["tokens"], names=info["names"], seed=seed, epochs=epochs, passes=passes,
                  n_train=len(train[0]), n_calibration=len(cal[0]), n_unlabelled=count, exposures=passes*count,
                  primary="shared", reserved_test_evaluated=False)
    config = dict(**result, version=1, device=str(device), window=WINDOW, panels=_panel_digest((train, cal, val)))
    progress = _Progress(resume_dir, config)
    state = progress.load()
    torch.manual_seed(seed)
    net = _build(arch, sizes, device)
    replay = state is not None and state["cursor"]["phase"] == "supervised"
    history = state["cursor"]["history"] if replay else _pretrain(net, pool, (cal, val), progress, state)
    result["denoising_loss"] = history
    net = _supervise(net, train, history, progress, state if replay else None)
    del state
    if arch == "cnn":
        checkpoint = _cnn(net, train, cal, val, sizes, result, stage, device)
    else:
        checkpoint = _single(net, cal, val, result, device)
    result.update(result["metrics"]["shared"])
    torch.save(checkpoint, stage / "model.pt")
    model._json(stage / "metrics.json", result)
    return result


def _single_reader(stage, result, device):
    state = torch.load(stage / "model.pt", map_location="cpu", weights_only=True)
    if state["result"] != result:
        raise ValueError("Transfer model and metrics differ")
    sizes = [len(result["tokens"][k]) for k in result["order"]]
    net = _build(result["arch"], sizes, device)
    net.load_state_dict(state["shared"])
    net.eval()
    return net


@torch.inference_mode()
def infer(stage, tiles, device="cpu", *, method="chosen"):
    stage = Path(stage)
    result = json.loads((stage / "metrics.json").read_bytes())
    if result["arch"] == "cnn":
        return model.infer(stage, tiles, device, method=method)[0]
    if method not in {"chosen", "shared"}:
        raise ValueError("Only the single shared classifier is available")
    net = _single_reader(stage, result, device)
    temp = result["calibration"]["temperature"]
    batch = _batch(result["arch"], device)
    return torch.cat([(net.sign(net.encoder(model._float(x, device)))/temp).softmax(1).cpu()
                      for x in model._tiles(tiles).split(batch)]).numpy()


@torch.inference_mode()
def score_pool(stage, pool, device="cpu"):
    stage = Path(stage)
    result = json.loads((stage / "metrics.json").read_bytes())
    if not isinstance(pool, np.ndarray) or pool.dtype != np.uint8 or pool.ndim != 2 or pool.shape[1] != 576:
        raise ValueError("Expected a matrix of 24 × 24 uint8 tiles")
    cnn = result["arch"] == "cnn"
    cal = result["calibration"]
    if cnn:
        bundle, saved, sizes = model._restore(stage, device)
        if saved != result:
            raise ValueError("Transfer model and metrics differ")
    else:
        net = _single_reader(stage, result, device)
    batch = 128 if result["arch"] == "resnet18" else 512
    methods = [k for k in result["methods"] if k != "known"]
    for start in range(0, len(pool), batch):
        x = model._tiles(pool[start:start+batch].copy())
        if cnn:
            logits = model._logits(bundle, x, device)
            scores, router, _, _ = model._branches(logits, sizes, cal["temperatures"])
            model._decide(scores, router, cal)
        else:
            raw = net.sign(net.encoder(model._float(x, device)))
            scores = {"shared": (raw/cal["temperature"]).softmax(1)}
        maxima = [scores[k].max(1) for k in methods]
        ids = torch.stack([top.indices for top in maxima]).to(torch.int32).cpu().numpy()
        confidence = torch.stack([top.values for top in maxima]).cpu().numpy()
        yield {k: (ids[i], confidence[i]) for i, k in enumerate(methods)}
