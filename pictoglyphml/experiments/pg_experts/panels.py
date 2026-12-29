"""Keep each parent and all editions of a Rosetta section on one side of a split."""
import hashlib
import json
from pathlib import Path

from ..pg_image_library import sequence as old
from ..pg_resnet_research import sequence as context
from ..pg_unified import features, sources


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, ensure_ascii=True, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def pilot(cache, offline=True):
    records, credits = [], {}
    cat = sources.cat
    for name in ("linear-a", "indus", "linear-b"):
        reader = cat.READERS[name][0]
        keys, credit = next(p[name] for p in cat.sources.PANELS.values() if name in p)
        archive = cat.sources.cached(Path(cache), keys[0], offline)
        rows, info = cat.sources.rows_for(name, reader(archive))
        fields = cat._metadata(name, archive, Path(cache))
        records.extend(sources._ordered(name, r, fields.get(r["group"], {})) for r in rows)
        credits[name] = dict(credit=credit, sha256=cat.sources.FILES[keys[0]][2], **info)
    records.sort(key=lambda r: (r["corpus"], r["group"]))
    return records, dict(corpora=credits, rows_sha256=fingerprint(records), reserved_test_evaluated=False)


def gaps(row):
    return sum(max(0, len(run) - 2) for run in row["sequences"])


def split(records, arm):
    if arm not in ("selected", "full"):
        raise ValueError("Use selected or full training")
    parts = features.partition(records)
    selected = {k: old._selected(p["train"]) if arm == "selected" else p["train"] for k, p in parts.items()}
    pools = {}
    for name, rows in selected.items():
        pool = "rosetta" if name.startswith("rosetta-") else name
        pools.setdefault(pool, set()).update(features.group_key(r) for r in rows if gaps(r))
    held = set()
    for keys in pools.values():
        ordered = sorted(keys, key=lambda k: fingerprint(["pg147-cal", k]))
        held.update(ordered[:max(1, round(len(keys) * .20))])
    inner, final = {}, {}
    for name, rows in selected.items():
        fit = [r for r in rows if features.group_key(r) not in held]
        cal = [r for r in rows if features.group_key(r) in held]
        if not any(map(gaps, fit)) or not any(map(gaps, cal)):
            raise ValueError(f"Need independent fit and calibration parents with intact gaps in {name}")
        inner[name] = dict(train=fit, validation=cal)
        final[name] = dict(train=rows, validation=parts[name]["validation"])
    return inner, final


def prepare(parts):
    panels = old._data(parts, "full")
    for name, p in panels.items():
        train, evaluate = parts[name]["train"], parts[name]["validation"]
        p["reference"] = context._reference(train, p)
        p["attrs"] = [features.metadata(r) for r in evaluate for _ in range(gaps(r))]
        p["parents"] = [features.group_key(r) for r in evaluate for _ in range(gaps(r))]
        p["training_hash"] = fingerprint([[r["group"], r["sequences"]] for r in train])
        if len(p["attrs"]) != len(p["validation"][1]):
            raise ValueError("Misaligned contexts")
    return panels
