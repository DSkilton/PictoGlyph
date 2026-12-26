"""Create a separate, viewer-compatible graph snapshot for reference use."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path


_SCHEMA = """
CREATE TABLE node(id TEXT PRIMARY KEY, kind TEXT NOT NULL, properties TEXT NOT NULL);
CREATE TABLE edge(id TEXT PRIMARY KEY, source TEXT NOT NULL REFERENCES node(id),
                  target TEXT NOT NULL REFERENCES node(id), relation TEXT NOT NULL, properties TEXT NOT NULL);
"""
_BRIDGE_TYPES = {"script", "language", "artefact"}


def _stable(path):
    if any(Path(str(path) + suffix).exists() for suffix in ("-wal", "-shm", "-journal")):
        raise ValueError(f"Use a stable SQLite export without a WAL or journal: {path}")


def _copy(source, stream, expected):
    _stable(source)
    before = source.stat()
    digest = hashlib.sha256()
    with source.open("rb") as reader:
        while chunk := reader.read(1024 * 1024):
            digest.update(chunk)
            stream.write(chunk)
    _stable(source)
    after = source.stat()
    if before.st_ino != after.st_ino or before.st_mtime_ns != after.st_mtime_ns or digest.hexdigest() != expected.lower():
        raise ValueError("Source changed or SQLite checksum mismatch")


def _check_schema(db):
    if db.execute("SELECT 1 FROM sqlite_schema WHERE type='trigger' LIMIT 1").fetchone():
        raise ValueError("Cannot extend a graph with triggers")
    tables = {row[1]: row[2] for row in db.execute("PRAGMA main.table_list")}
    required = {"node": {"id", "kind", "properties"}, "edge": {"source", "target", "relation", "properties"}}
    schema = {}
    for name, fields in required.items():
        columns = {row[1]: row[2].upper() for row in db.execute(f"PRAGMA table_info({name})")}
        schema[name] = columns
        if tables.get(name) != "table" or not fields <= columns.keys():
            raise ValueError(f"Expected the PictoGlyph {name} table with {sorted(fields)}")
    if db.execute("SELECT 1 FROM node WHERE id LIKE 'pgkeys:%' LIMIT 1").fetchone():
        raise ValueError("This export already contains a pgkeys layer")
    edge_id = schema["edge"].get("id")
    if edge_id is not None and "INT" not in edge_id and db.execute("SELECT 1 FROM edge WHERE id LIKE 'pgkeys:%' LIMIT 1").fetchone():
        raise ValueError("This export already contains pgkeys edge IDs")
    return edge_id


def _terms(kind, node_id, labels):
    value = node_id.removeprefix("pgkeys:").casefold()
    prefix = kind + ":"
    if value.startswith(prefix):
        value = value[len(prefix):]
    elif ":" in value:
        value = ""
    return {(kind, s.strip().casefold()) for s in (value, *labels) if isinstance(s, str) and s.strip()}


def _bridges(db, nodes):
    lookup = defaultdict(set)
    for node in nodes:
        if node["type"] in _BRIDGE_TYPES:
            labels = [node["label"], *node.get("details", {}).get("aliases", [])]
            for term in _terms(node["type"], node["id"], labels):
                lookup[term].add(node["id"])
    matches = defaultdict(list)
    query = "SELECT id, lower(kind), properties FROM node WHERE lower(kind) IN ('script','language','artefact')"
    for old_id, kind, raw in db.execute(query):
        if not isinstance(old_id, str):
            continue
        try:
            props = json.loads(raw or "{}")
        except (TypeError, ValueError):
            props = {}
        labels = [props.get(field) for field in ("label", "name", "value")] if isinstance(props, dict) else []
        found = set().union(*(lookup.get(term, ()) for term in _terms(kind, old_id, labels)))
        for key in found:
            matches[key].append(old_id if len(found) == 1 else None)
    for key, ids in sorted(matches.items()):
        if len(ids) == 1 and ids[0] is not None and db.execute("SELECT count(*) FROM node WHERE id=?", (ids[0],)).fetchone()[0] == 1:
            yield dict(source=key, target=ids[0], type="candidate_match", status="unreviewed_candidate",
                       evidence="Unique exact ID or label match within type. Identity requires review.", training_approved=False)


def _json(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _extend(db, graph):
    edge_id = _check_schema(db)
    nodes, edges = graph["nodes"], graph["edges"]
    ids = {node["id"] for node in nodes}
    if len(ids) != len(nodes) or any(not key.startswith("pgkeys:") for key in ids):
        raise ValueError("New node IDs must be unique and begin with pgkeys:")
    if any(edge["source"] not in ids or edge["target"] not in ids for edge in edges):
        raise ValueError("Reference edge has an unknown endpoint")
    bridges = list(_bridges(db, nodes))
    db.executemany("INSERT OR ABORT INTO node(id,kind,properties) VALUES(?,?,?)",
                   ((n["id"], n["type"], _json({**n.get("details", {}), "label": n["label"]})) for n in nodes))
    integer = edge_id and "INT" in edge_id
    start = db.execute("SELECT coalesce(max(id),0) FROM edge").fetchone()[0] if integer else 0
    columns = "source,target,relation,properties" + (",id" if edge_id is not None else "")
    placeholders = "?,?,?,?" + (",?" if edge_id is not None else "")
    for i, edge in enumerate([*edges, *bridges], 1):
        props = {k: v for k, v in edge.items() if k not in {"source", "target", "type"}}
        values = [edge["source"], edge["target"], edge["type"], _json(props)]
        if edge_id is not None:
            values.append(start + i if integer else f"pgkeys:edge:{i}")
        db.execute(f"INSERT OR ABORT INTO edge({columns}) VALUES({placeholders})", values)
    return dict(nodes=db.execute("SELECT count(*) FROM node").fetchone()[0],
                edges=db.execute("SELECT count(*) FROM edge").fetchone()[0],
                added_nodes=len(nodes), added_edges=len(edges) + len(bridges), bridges=len(bridges))


def write_snapshot(path: Path, graph: dict, database: Path | None = None, sha256: str | None = None) -> dict:
    """Write a new database, optionally starting from a checksum-pinned copy."""
    if (database is None) != (sha256 is None):
        raise ValueError("Supply database and sha256 together")
    path = Path(path)
    _stable(path)
    if database is not None:
        database = Path(database).resolve(strict=True)
        if any(path.resolve() == Path(str(database) + suffix) for suffix in ("-wal", "-shm", "-journal")):
            raise ValueError("Destination cannot be a source sidecar")
    stream = path.open("xb")
    try:
        with stream:
            path.chmod(0o600)
            if database is not None:
                _copy(database, stream, sha256)
        with closing(sqlite3.connect(path)) as db:
            db.execute("PRAGMA trusted_schema=OFF")
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("PRAGMA journal_mode=DELETE")
            if database is None:
                db.executescript(_SCHEMA)
            with db:
                result = _extend(db, graph)
        with path.open("rb") as reader:
            result["sha256"] = hashlib.file_digest(reader, "sha256").hexdigest()
        return result
    except BaseException:
        path.unlink(missing_ok=True)
        raise
