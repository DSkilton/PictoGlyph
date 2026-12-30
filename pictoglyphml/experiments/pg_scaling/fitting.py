"""Use the P141 optimiser and data order unchanged. Only the head count and width vary."""
from pathlib import Path
import tempfile
import time

import torch

from ..pg_context_learning.study import lock
from ..pg_experts import networks, training
from ..pg_experts.panels import fingerprint
from ..pg_extended_research.common import json_write, sha

ANCHOR = "mha128h32"
GRID = {f"mha{w}h{h}": dict(width=w, heads=h) for w in (128, 256, 512) for h in (32, 64, 128)}
EPOCHS = 8


def recipe(name, panels, seed, device):
    spec = training.recipe(ANCHOR, panels, seed, EPOCHS, device)
    if name != ANCHOR:
        spec.update(method=name, config=GRID[name])
        spec["code"]["fitting.py"] = sha(Path(__file__))
    return spec


def acquire(cache, name, panels, seed, device):
    spec = recipe(name, panels, seed, device)
    key = f"shared{len(panels)}-{name}-e{EPOCHS}-b{training.BATCH}-lr{training.LR}-s{seed}-{fingerprint(spec)[:24]}"
    folder = cache / key
    torch.manual_seed(seed)
    model = networks.build({k: p["tokens"] for k, p in panels.items()}, spec["config"])
    with lock(cache / (key + ".lock")):
        if folder.exists() or folder.is_symlink():
            info = training.check(folder, spec)
            model.load_state_dict(torch.load(folder / "model.pt", map_location="cpu", weights_only=True))
        else:
            print("Fit", key, flush=True)
            if device == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            losses = training.fit(model.to(device), {k: p["train"] for k, p in panels.items()}, device, seed, EPOCHS)
            if device == "cuda":
                torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            peak = torch.cuda.max_memory_allocated() if device == "cuda" else None
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                stage = Path(tmp)
                torch.save(model.cpu().state_dict(), stage / "model.pt")
                info = dict(recipe=spec, weights=sha(stage / "model.pt"), losses=losses, seconds=seconds,
                            peak_bytes=peak, parameters=sum(p.numel() for p in model.parameters()))
                json_write(stage / "fit.json", info)
                (stage / "fit.sha256").write_text(sha(stage / "fit.json") + "\n")
                stage.rename(folder)
            print(f"{name} · {seconds:.2f}s · {info['parameters']:,} parameters", flush=True)
    return model.eval().to(device), dict(path=key, **info)
