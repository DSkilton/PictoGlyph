"""Private, searchable views of verified checkpoints. The original studies stay immutable."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from pictoglyphml.experiments.pg_context_learning.study import lock
from pictoglyphml.experiments.pg_extended_research.common import csv_write, json_write, sha
from pictoglyphml.experiments.pg_image_library import workflow as images
from pictoglyphml.experiments.pg_unified import workflow as joint

FIELDS = ("phase", "architecture", "scope", "n_train", "n_pretrain", "epochs", "passes", "seed",
          "optimiser", "learning_rate", "batch_size", "top1", "reused",
          "job", "folder", "checkpoint_key", "checkpoint_sha256", "weights", "metrics")


def _read(path):
    return json.loads(images._file(path).read_bytes())


def _settings(architecture, config, n, device):
    if architecture == "ranker":
        return dict(optimiser="AdamW", learning_rate=.008, weight_decay=.002, batch_size=min(2048, max(64, n//32)),
                    max_gradient_norm=2., loss="Stream-weighted negative log likelihood")
    if architecture.startswith("token-"):
        return dict(optimiser="AdamW", learning_rate=.006, batch_size=config.get("batch", 1024),
                    sequence_settings={k: config[k] for k in ("width", "hidden", "embedding") if k in config},
                    loss="Cross entropy")
    limit = (96 if device == "cuda" else 32) if architecture == "resnet18" else (384 if device == "cuda" else 192)
    return dict(optimiser="AdamW", learning_rate=.003, batch_size=min(limit, max(16, n//12)), tile_size=[24, 24],
                scheduler="CosineAnnealingLR", minimum_learning_rate=.00035, dropout=.12, router_loss_weight=.25,
                loss="Inverse square root script frequency weighted sign and script cross entropy")


def _entry(folder, phase, architecture, scope, config, key, score=None, *, passes=0, weights="model.pt",
           metrics="metrics.json", prior=None):
    receipt = _read(folder / "receipt.json")
    checksum = receipt["files"][weights]
    epochs, seed, n = (int(config[k]) for k in ("epochs", "seed", "n_train"))
    device = _read(folder.parent / "plan.json")["device"]
    settings = _settings(architecture, config, n, device)
    name = (f"{phase}-{architecture}-{scope}-n{n}-e{epochs}-p{int(passes)}-s{seed}-"
            f"adamw-lr{settings['learning_rate']}-b{settings['batch_size']}-{checksum[:12]}")
    n_pretrain = (n if phase == "P123" else config["n_unlabelled"]) if passes else 0
    return dict(phase=phase, architecture=architecture, scope=scope, n_train=n, n_pretrain=n_pretrain, epochs=epochs, passes=passes,
                seed=seed, top1=score, reused=bool(prior), reused_control=prior, worker=receipt["worker"],
                job=receipt["worker"].get("job"), folder="models/" + name, checkpoint_key=key, checkpoint_sha256=checksum,
                weights=str(folder / weights), metrics=str(folder / metrics), metrics_sha256=receipt["files"][metrics],
                plan=str(folder.parent / "plan.json"), plan_sha256=sha(folder.parent / "plan.json"),
                receipt=str(folder / "receipt.json"), receipt_sha256=sha(folder / "receipt.json"), device=device, **settings)


def _original(output):
    plan = images.load_plan(output)
    digest = sha(output / "plan.json")
    for arm in images.ARMS:
        folder = output / arm
        if not images._verified(folder, images.requirements(plan), digest):
            continue
        info = _read(folder / "metrics.json")
        for key in ("scratch", "shared"):
            passes = info["ssl_epochs"] if key == "shared" else 0
            yield _entry(folder, "P123", "cnn-" + key, arm, info, key, info["metrics"][key]["top1"], passes=passes)
        for arch in (["residual", "resnet18"] if plan["resnet18"] else ["residual"]):
            score = _read(folder / (arch + ".json"))["top1"]
            yield _entry(folder, "P123", arch, arm, info, "model", score, weights=arch + ".pt", metrics=arch + ".json")
    folder = output / "sequence"
    if plan["sequence"] and images._verified(folder, images.SEQUENCE, digest):
        info = _read(folder / "summary.json")
        for arm in images.ARMS:
            n = sum(v["positions"] for v in info["training"][arm].values())
            config = dict(info["settings"], n_train=n)
            scores = {r["method"]: r["top1"] for r in info["rows"] if r["arm"] == arm and r["corpus"] == "all"}
            for arch in ("gru", "bigru"):
                yield _entry(folder, "P123", "token-" + arch, arm, config, f"arms.{arm}.{arch}", scores[arch], metrics="summary.json")


def _library(output):
    from pictoglyphml.experiments.pg_full_library import workflow as library

    library.load(output)
    if (output / "pool").is_symlink():
        raise ValueError("Unexpected linked pool directory")
    if not (output / "pool").exists():
        return
    digest = library.binding(output)
    for arch, phase in library.JOBS.items():
        for name in library.names(arch):
            folder = output / name
            if not images._verified(folder, library.requirements(name), digest):
                continue
            info = _read(folder / "metrics.json")
            model = "row-" + arch if arch in ("gru", "bigru") else arch
            for key in (("shared", "scratch") if arch == "cnn" else ("shared",)):
                passes = 0 if key == "scratch" else info["passes"]
                scope = "full-library" if passes else "full-control"
                prior = None if passes else info.get("reused_control")
                yield _entry(folder, phase, model, scope, info, key, info["metrics"][key]["top1"], passes=passes, prior=prior)


def _entries(record):
    for phase in ("115", "123", "131"):
        if not record.get("out" + phase):
            continue
        output = Path(record["out" + phase])
        if not output.exists():
            continue
        if phase == "123":
            yield from _original(output)
        elif phase == "131":
            yield from _library(output)
        else:
            joint.load_plan(output)
            if joint.completed(output):
                folder = output / "result"
                info = _read(folder / "summary.json")
                config = dict(info, n_train=info["training_examples"])
                yield _entry(folder, "P115", "ranker", "streams", config, "shared", metrics="summary.json")


def _link(control, stage, entry):
    destination = control / entry["folder"]
    links = {"weights.pt": entry["weights"], "metrics.json": entry["metrics"], "plan.json": entry["plan"],
             "receipt.json": entry["receipt"]}
    if destination.is_symlink():
        raise ValueError("Unexpected linked model directory")
    if destination.exists():
        if _read(destination / "model.json") != entry or any(
                not (destination / k).is_symlink() or (destination / k).resolve() != Path(v) for k, v in links.items()):
            raise ValueError(f"Changed model catalogue entry at {destination}")
        return
    tmp = stage / destination.name
    tmp.mkdir()
    for link, source in links.items():
        (tmp / link).symlink_to(os.path.relpath(source, destination))
    json_write(tmp / "model.json", entry)
    tmp.rename(destination)


def refresh(record, control):
    """Refresh the catalogue under the batch lock without copying weights or rehashing pool tiles."""
    guard = control / ".catalogue.lock"
    models = control / "models"
    if control.is_symlink() or guard.is_symlink() or models.is_symlink() or (control / "models.csv").is_symlink():
        raise ValueError("Unexpected link in the batch catalogue")
    with lock(guard), TemporaryDirectory(dir=control) as tmp:
        stage = Path(tmp)
        models.mkdir(mode=0o700, exist_ok=True)
        rows = list(_entries(record))
        for entry in rows:
            _link(control, stage, entry)
        csv_write(stage / "models.csv", rows, FIELDS)
        (stage / "models.csv").replace(control / "models.csv")
    print(f"{len(rows)} model entries · {sum(r['reused'] for r in rows)} reused controls · {control / 'models.csv'}")
    return rows
