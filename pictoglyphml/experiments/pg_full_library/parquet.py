"""Pinned CATMuS training lines and licensed TWKM graph drawings."""
from __future__ import annotations

import csv
import json
from hashlib import file_digest, sha256
from pathlib import Path

from ..pg_spatial_research.library import MAX_BYTES
from .stream import _decode

MEDIEVAL = "overnight-images-batch2/catmus-medieval"
MODERN = "overnight-images-batch2/catmus-modern"
MAYA = "scripts/maya-twkm-huggingface"
REVISION = "73fe9da1d975a5f1e588c7d42c952dfda53cefd0"
DIRECTORIES = {
    MEDIEVAL: "train", MODERN: "data/train", MAYA: f"snapshot/{REVISION}/data/graphs",
}
CREDITS = {
    MEDIEVAL: "CATMuS Medieval · CC BY 4.0 · https://huggingface.co/datasets/CATMuS/medieval/tree/e11965909ba89dea89476f665fc4d8541b0bf7a1",
    MODERN: "CATMuS Modern · CC BY 4.0 · https://huggingface.co/datasets/CATMuS/modern/tree/a23ea5136db7512c1d9ef08698aac8335c3e3be0",
    MAYA: "Christian Prager, TWKM, University of Bonn · standardised drawings · CC BY 4.0 · https://classicmayan.org/portal/signcatalog",
}
PIN_SHA = "052ddb454e73da66d9f31c9bcd9254386bcccc7b78a92d5e26ee93a1aa84115a"
COLUMNS = {
    MEDIEVAL: ("im", "gen_split", "shelfmark", "project"),
    MODERN: ("im", "gen_split", "shelfmark", "project"),
    MAYA: ("image", "image_sha256", "drawing_creator", "drawing_license", "graph_no"),
}


def _pins():
    raw = Path(__file__).with_suffix(".sha256").read_bytes()
    if sha256(raw).hexdigest() != PIN_SHA:
        raise ValueError("Parquet training shard list changed")
    rows = [r.split() for r in raw.decode("ascii").splitlines()]
    return {(collection, name): (int(size), digest) for digest, collection, size, name in rows}


def _name(path):
    return sha256(path.name.encode()).hexdigest()[:24]


def _trusted(path, root):
    return path.is_relative_to(root) and path.resolve(strict=True) == path


def _parent(name):
    text = " ".join(str(name or "").strip().casefold().split())
    return sha256(text.encode()).hexdigest() if text else None


def _prior(root):
    if root is None:
        return [], []
    root = Path(root).resolve(strict=True)
    parents, panels = set(), []
    for folder in sorted(root.glob("post-submission/context-*/catmus-staged*")):
        manifest, stamp = folder / "manifest-staged.csv", folder / "staging.json"
        if not _trusted(manifest, root) or not _trusted(stamp, root):
            raise ValueError("Unverified CATMuS panel")
        meta = json.loads(stamp.read_bytes())
        if meta["source"]["kind"] != "catmus":
            raise ValueError("Unexpected CATMuS panel")
        with manifest.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        if digest != meta["manifest_sha256"]:
            raise ValueError("Changed CATMuS panel")
        with manifest.open(encoding="utf-8-sig", newline="") as stream:
            groups = [r["group"] for r in csv.DictReader(stream)]
        if not groups or any(not g.startswith("catmus:") or not g[7:].strip() for g in groups):
            raise ValueError("Missing CATMuS parent")
        parents.update(_parent(g[7:]) for g in groups)
        panels.append(digest)
    return sorted(parents), panels


def _columns(source, table):
    names = table.schema_arrow.names
    required = COLUMNS[source]
    if not set(required) <= set(names) or len(set(names)) != len(names):
        return None
    return [*required, *(k for k in ("split", "gen_split") if k in names and k not in required)]


def _arrow():
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("Local Parquet inputs need PyArrow in the PictoGlyph environment") from exc
    return pq


def preflight(data_root, research_root=None):
    """Bind safe paths and count rows from footers. Recheck the published file hashes before decoding."""
    root, pins = Path(data_root).resolve(strict=True), _pins()
    files, issues = [], []
    try:
        parents, panels = _prior(research_root)
    except (ValueError, OSError, RuntimeError, KeyError, csv.Error, TypeError):
        parents, panels = [], []
        issues.append(dict(collection=MEDIEVAL, status="INVALID_LOCAL_PANEL"))
    for collection, dirname in DIRECTORIES.items():
        folder = root / collection / dirname
        try:
            if not _trusted(folder, root) or not folder.is_dir():
                raise ValueError("Unexpected folder")
            paths = sorted(folder.glob("*.parquet"))
        except (ValueError, OSError, RuntimeError):
            issues.append(dict(collection=collection, status="MISSING_OR_UNSAFE_DIRECTORY"))
            continue
        expected = {k for k in pins if k[0] == Path(collection).name}
        found = set()
        for path in paths:
            ref = dict(collection=collection, path=path.relative_to(root).as_posix())
            pin = Path(collection).name, _name(path)
            if pin not in expected or pin in found:
                issues.append(dict(**ref, status="OUTSIDE_TRAINING_PINS"))
                continue
            size, digest = pins[pin]
            try:
                if not _trusted(path, root) or not path.is_file() or path.stat().st_size != size:
                    raise ValueError("Unexpected file")
            except (ValueError, OSError, RuntimeError):
                issues.append(dict(**ref, status="UNSAFE_OR_WRONG_SIZE"))
                continue
            pq = _arrow()
            try:
                with pq.ParquetFile(path, pre_buffer=False) as table:
                    n = table.metadata.num_rows
                    columns = _columns(collection, table)
            except (ValueError, OSError, TypeError, KeyError):
                issues.append(dict(**ref, status="UNREADABLE_FOOTER"))
                continue
            found.add(pin)
            status = "READY"
            if not columns:
                status = "UNKNOWN_SCHEMA"
            elif collection == MEDIEVAL and not panels:
                status = "LOCAL_PANEL_REVIEW_REQUIRED"
            if status != "READY":
                issues.append(dict(**ref, status=status, rows=n))
            files.append(dict(**ref, sha256=digest, size=size, mtime_ns=path.stat().st_mtime_ns,
                              rows=n, columns=columns, status=status))
        if found != expected:
            issues.append(dict(collection=collection, status="MISSING_TRAINING_SHARDS", count=len(expected-found)))
    return dict(files=files, issues=issues, rows=sum(f["rows"] for f in files), panels=panels,
                protected_parents=parents, credits=CREDITS, pins_sha256=PIN_SHA)


def _reason(collection, row, parents):
    for field in ("split", "gen_split"):
        if field in row and str(row[field]).strip().casefold() != "train":
            return "NON_TRAIN_SPLIT"
    if collection == MAYA:
        image = row["image"]
        if not image or isinstance(image, dict) and not image.get("bytes"):
            return "MISSING_EMBEDDED_BYTES"
        if row["drawing_license"] != "CC BY 4.0" or row["drawing_creator"] != "Christian Prager":
            return "UNVERIFIED_DRAWING_RIGHTS"
        if not str(row["graph_no"] or "").strip():
            return "MISSING_GRAPH_ID"
    else:
        name = _parent(row["shelfmark"])
        if not name or not str(row["project"] or "").strip():
            return "MISSING_PARENT_OR_PROJECT"
        if name in parents:
            return "LOCAL_PANEL_PARENT"
    return None


def _sample(collection, path, member, row, parents, permit):
    reason = _reason(collection, row, parents)
    if reason:
        return "", reason, None
    value = row["image" if collection == MAYA else "im"]
    raw = value.get("bytes") if isinstance(value, dict) else value
    if not isinstance(raw, bytes) or not raw:
        return "", "MISSING_EMBEDDED_BYTES", None
    if len(raw) > MAX_BYTES:
        return "", "SIZE_EXCLUDED", None
    digest = sha256(raw).hexdigest()
    if collection == MAYA and row["image_sha256"] != digest:
        return digest, "IMAGE_HASH_MISMATCH", None
    reason = permit(collection, path, member, digest)
    if reason is not None:
        if not isinstance(reason, str) or not reason.strip() or reason in {"PASS", "RECOVERED"}:
            raise ValueError("Expected an exclusion reason or None")
        return digest, reason, None
    status, tile = _decode(raw, digest, "PASS")
    return digest, status, tile


def _validate_file(root, item, pins):
    collection = item["collection"]
    path = root / item["path"]
    key = Path(collection).name, _name(path)
    if (path.parent != root / collection / DIRECTORIES[collection] or path.relative_to(root).as_posix() != item["path"]
            or not _trusted(path, root) or not path.is_file() or pins.get(key) != (item["size"], item["sha256"])
            or path.stat().st_size != item["size"] or path.stat().st_mtime_ns != item["mtime_ns"]):
        raise ValueError("Changed or untrusted Parquet source")
    return path


def _rows(path, item, start, parents, permit, width):
    collection, relative, n = item["collection"], item["path"], item["rows"]
    reason = item["status"]
    if reason == "READY":
        with path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != item["sha256"]:
                reason = "SHARD_HASH_MISMATCH"
    if reason != "READY":
        for i in range(start, n):
            yield i, "", reason, None
        return
    with _arrow().ParquetFile(path, pre_buffer=False) as table:
        columns = _columns(collection, table)
        if not columns or columns != item["columns"] or n != table.metadata.num_rows:
            raise ValueError("Changed Parquet schema or row count")
        i = 0
        for batch in table.iter_batches(batch_size=width, columns=columns, use_threads=False):
            if i + len(batch) <= start:
                i += len(batch)
                continue
            for row in batch.to_pylist():
                if i >= start:
                    yield i, *_sample(collection, relative, str(i), row, parents, permit)
                i += 1
        if i != n or path.stat().st_mtime_ns != item["mtime_ns"]:
            raise ValueError("Parquet changed during streaming")


def batches(data_root, specs, *, batch=8192, start=0, permit):
    """Yield lists in deterministic source order. The cursor counts all rows, including exclusions."""
    if (type(start) is not int or type(batch) is not int or not 0 <= start <= specs["rows"]
            or not 1 <= batch <= 65536 or specs["pins_sha256"] != PIN_SHA):
        raise ValueError("Invalid Parquet cursor, batch size or pin set")
    root, pins = Path(data_root).resolve(strict=True), _pins()
    parents = set(specs["protected_parents"])
    count, pending = 0, []
    for item in specs["files"]:
        path = _validate_file(root, item, pins)
        if not specs["panels"] and item["collection"] == MEDIEVAL and item["status"] == "READY":
            raise ValueError("CATMuS local panel review required")
        if count + item["rows"] > start:
            first = max(0, start-count)
            for i, digest, status, tile in _rows(path, item, first, parents, permit, min(16, batch)):
                pending.append((count+i+1, digest, item["collection"], item["path"], str(i), status, tile))
                if len(pending) == batch:
                    yield pending
                    pending = []
        count += item["rows"]
    if count != specs["rows"]:
        raise ValueError("Invalid Parquet row count")
    if pending:
        yield pending
