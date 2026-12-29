"""Fit each distinct network once. Reuse requires an exact training, recipe and weight match."""
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from ..pg_context_learning.study import lock
from ..pg_extended_research.common import json_write, sha, verify
from ..pg_image_library import sequence as old
from . import networks
from .panels import fingerprint

BATCH, LR = 512, 0.003
BASE = "mha64h8"
MIX = "moe-top2"
ROUTED = ("bigru", BASE, MIX)
MODES = ("soft", "hard", "top2")


def matrix():
    comparison = {"bigru": ("P140", {})}
    for width in (64, 128):
        for heads in (4, 8, 16, 32):
            comparison[f"mha{width}h{heads}"] = ("P141", dict(width=width, heads=heads))
    rotary = dict(rope=True, rms=True)
    latent = dict(**rotary, latent=True)
    for name, method in (("gqa8-2", dict(kv_heads=2)), ("mqa8-1", dict(kv_heads=1)),
                         ("rope", dict(rope=True)), ("rms", dict(rms=True)), ("rope-rms", rotary)):
        comparison[name] = ("P142", method)
    comparison.update({"latent": ("P143", dict(latent=True)), "latent-rotary": ("P143", latent)})
    comparison.update({"moe-" + mode: ("P144", dict(**latent, moe=mode)) for mode in MODES})
    return comparison


def build(method, inventories, config):
    return old.SequenceModel(inventories, True) if method == "bigru" else networks.build(inventories, config)


def fit(model, train, device, seed, epochs):
    optimiser = torch.optim.AdamW(model.parameters(), lr=LR)
    tensors = {k: tuple(t.to(device) for t in pair) for k, pair in train.items()}
    losses = []
    for epoch in range(epochs):
        batches = []
        for key, (_, labels) in tensors.items():
            rng = np.random.default_rng(int(fingerprint([seed, epoch, key])[:16], 16))
            order = torch.as_tensor(rng.permutation(len(labels)), device=device)
            batches.extend((key, ix) for ix in order.split(BATCH))
        np.random.default_rng([seed, epoch]).shuffle(batches)
        total = torch.zeros((), device=device)
        for key, ix in batches:
            x, y = tensors[key]
            optimiser.zero_grad(set_to_none=True)
            loss = cross_entropy(model(key, x[ix]), y[ix]) + getattr(model, "aux_loss", 0.)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimiser.step()
            total += loss.detach() * len(ix)
        losses.append(float(total.cpu()) / sum(len(y) for _, y in tensors.values()))
    return losses


def recipe(method, panels, seed, epochs, device):
    config = matrix()[method][1]
    inputs = [[name, p["training_hash"]] for name, p in panels.items()]
    return dict(version=1, method=method, config=config, inputs=inputs, seed=seed, epochs=epochs,
                optimiser="AdamW", lr=LR, batch=BATCH, torch=str(torch.__version__), numpy=np.__version__,
                device=device, code={Path(f).name: sha(Path(f)) for f in (__file__, networks.__file__, old.__file__)})


def check(folder, spec):
    if folder.is_symlink() or folder.resolve() != folder:
        raise ValueError("Invalid fit directory")
    for name in ("model.pt", "fit.json", "fit.sha256"):
        if (folder / name).is_symlink():
            raise ValueError("Invalid fit link")
    verify(folder / "fit.json", (folder / "fit.sha256").read_text().strip())
    info = json.loads((folder / "fit.json").read_bytes())
    if info["recipe"] != spec:
        raise ValueError("Training receipt mismatch")
    verify(folder / "model.pt", info["weights"])
    return info


def acquire(cache, method, panels, seed, epochs, device):
    if epochs < 1 or seed < 0 or not set(panels):
        raise ValueError("Expected a training panel, positive epochs and a seed")
    spec = recipe(method, panels, seed, epochs, device)
    prefix = next(iter(panels)) if len(panels) == 1 else f"shared{len(panels)}"
    key = f"{prefix}-{method}-e{epochs}-b{BATCH}-lr{LR}-s{seed}-{fingerprint(spec)[:24]}"
    folder = cache / key
    inventories = {name: p["tokens"] for name, p in panels.items()}
    torch.manual_seed(seed)
    model = build(method, inventories, spec["config"])
    with lock(cache / (key + ".lock")):
        if folder.exists() or folder.is_symlink():
            info = check(folder, spec)
            model.load_state_dict(torch.load(folder / "model.pt", map_location="cpu", weights_only=True))
        else:
            print("Fit", key, flush=True)
            losses = fit(model.to(device), {k: p["train"] for k, p in panels.items()}, device, seed, epochs)
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                stage = Path(tmp)
                torch.save(model.cpu().state_dict(), stage / "model.pt")
                info = dict(recipe=spec, weights=sha(stage / "model.pt"), losses=losses,
                            parameters=sum(p.numel() for p in model.parameters()))
                json_write(stage / "fit.json", info)
                (stage / "fit.sha256").write_text(sha(stage / "fit.json") + "\n")
                stage.rename(folder)
    return model.eval().to(device), dict(path=key, **info)


@torch.inference_mode()
def probabilities(model, name, windows, device):
    logits = torch.cat([model(name, batch.to(device)).cpu() for batch in windows.split(BATCH)])
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite logits")
    return logits.double().softmax(dim=1).numpy()
