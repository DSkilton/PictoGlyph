"""One top prediction per method per pool row. No pseudo-labels enter training."""
from contextlib import closing
import json
from hashlib import sha256

import numpy as np

from ..pg_image_library import intake, workflow as base
from ..pg_extended_research.common import json_write, sha
from . import transfer

REQUIRED = {"scores.npy", "scores.json"}


def _columns(result):
    return [k for k in result["methods"] if k != "known"]


def _dtype(methods):
    return np.dtype([(k, [("index", "<i4"), ("confidence", "<f4")]) for k in methods])


def save(output, model, images, device, digest, worker):
    folder = output / (model.name + "-scores")
    binding = sha256((digest + sha(model / "receipt.json")).encode()).hexdigest()
    if base._verified(folder, REQUIRED, binding):
        return
    result = json.loads((model / "metrics.json").read_bytes())
    methods = _columns(result)
    stage = output / (".predict-" + model.name)
    stage.mkdir(exist_ok=True)
    if stage.is_symlink() or any(p.is_symlink() or not p.is_file() or p.stat().st_nlink != 1 for p in stage.iterdir()):
        raise ValueError("Unexpected object in scoring folder")
    path, progress = stage / "scores.npy", stage / "scores.json"
    count = len(images)
    classes = sum(len(result["tokens"][s]) for s in result["order"])
    identity = dict(binding=binding, rows=count, methods=methods, labels_used=False)
    dtype = _dtype(methods)
    offset = 0
    chunks = []
    if progress.exists():
        record = json.loads(progress.read_bytes())
        if record["identity"] != identity:
            raise ValueError("Predictions belong to another model")
        target = np.load(path, mmap_mode="r+", allow_pickle=False)
        if target.dtype != dtype or target.shape != (count,):
            raise ValueError("Unexpected prediction layout")
        chunks = record["chunks"]
        for end, checksum in chunks:
            if not offset < end <= count or sha256(target[offset:end]).hexdigest() != checksum:
                raise ValueError("Changed partial predictions")
            offset = end
    else:
        target = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=(count,))
    start = offset
    if offset < count:
        for batch in transfer.score_pool(model, images[offset:], device):
            stop = start + len(batch["shared"][0])
            if stop > count or stop <= start or set(batch) != set(methods):
                raise ValueError("Unexpected predictions")
            for method, (labels, probs) in batch.items():
                if labels.shape != probs.shape or probs.shape != (stop-start,) or labels.min() < 0 or labels.max() >= classes:
                    raise ValueError("Invalid class predictions")
                if not np.all(np.isfinite(probs) & (probs >= 0) & (probs <= 1.00001)):
                    raise ValueError("Invalid scores")
                target[method]["index"][start:stop] = labels
                target[method]["confidence"][start:stop] = probs
            if stop-offset >= transfer.WINDOW or stop == count:
                target.flush()
                chunks.append([stop, sha256(target[offset:stop]).hexdigest()])
                json_write(progress, dict(identity=identity, chunks=chunks))
                print(f"{model.name} · predicted {stop:,}/{count:,}", flush=True)
                offset = stop
            start = stop
    if start != count:
        raise ValueError("Missing predictions")
    del target
    base._publish(stage, folder, REQUIRED, binding, worker)


def inspect(output, i, models):
    with closing(intake._connect(output / "pool/index.sqlite3")) as db:
        row = db.execute("SELECT source,n,collection,path,member FROM images WHERE i=?", (i,)).fetchone()
    if not row:
        raise ValueError("Choose a zero-based image index in the pool")
    print(f"{i} · {row[0]} row {row[1]} · {row[2]} · {row[3]} · {row[4]}")
    print("Closed-set guesses only. These may be outside the trained vocabulary.")
    for key in models:
        result = json.loads((output / key / "metrics.json").read_bytes())
        classes = [(result["names"][s], c) for s in result["order"] for c in result["tokens"][s]]
        data = np.load(output / (key + "-scores/scores.npy"), mmap_mode="r", allow_pickle=False)
        for method in _columns(result):
            label, confidence = data[method][i]
            script, sign = classes[label]
            print(f"{key:18} {method:10} {confidence:7.2%}   {script} · {sign}")
