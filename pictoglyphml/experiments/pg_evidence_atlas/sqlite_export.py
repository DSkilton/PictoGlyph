"""Build a read-only, bounded display excerpt from a local PictoGlyph snapshot."""
from collections import deque
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3

_TABLES = {"node": {"id", "kind", "properties"}, "edge": {"source", "relation", "target", "properties"}}
_LABELS = ("label", "name", "unicode_name", "codepoint", "release_label", "group", "record_id", "method", "suite")
_PRIVATE = re.compile(r"[/\\@<>=]|password|passwd|secret|token[: _-]|api[ _-]?key|data:|file:|bearer ", re.I)
_KEY = re.compile(r"[\w.:+-]{1,200}")
_ROSETTA = "pgkeys:artefact:rosetta-bm"


def _stamp(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Choose a regular SQLite snapshot")
    if any(Path(str(path) + suffix).exists() for suffix in ("-wal", "-shm", "-journal")):
        raise ValueError("Use a stable SQLite export without a journal or WAL")
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _check(db):
    db.execute("PRAGMA trusted_schema=OFF")
    db.execute("PRAGMA query_only=ON")
    tables = {row[1]: row[2] for row in db.execute("PRAGMA main.table_list")}
    for name, required in _TABLES.items():
        if tables.get(name) != "table" or not required <= {row[1] for row in db.execute(f"PRAGMA main.table_info({name})")}:
            raise ValueError("Expected the PictoGlyph node and edge tables")


def _safe(value):
    return isinstance(value, str) and 0 < len(value) <= 140 and value.isprintable() and not _PRIVATE.search(value)


def _id(raw):
    if not isinstance(raw, str) or not raw:
        raise ValueError("Expected text node identifiers")
    if _KEY.fullmatch(raw) and not _PRIVATE.search(raw):
        return raw
    return "hidden-" + sha256(raw.encode()).hexdigest()


def _node(identifier, kind, raw):
    uid = _id(identifier)
    if not _safe(kind):
        kind = "object"
    try:
        props = json.loads(raw) if isinstance(raw, str) and len(raw) < 65536 else {}
    except (ValueError, RecursionError):
        props = {}
    if not isinstance(props, dict) or "review" in kind.casefold():
        props = {}
    labels = _LABELS + (("value",) if kind == "MetadataAssertion" else ())
    label = next((props[k] for k in labels if _safe(props.get(k))), f"{kind} · {uid[-10:]}")
    node = dict(id=uid, type=kind, label=label)
    for key in ("status", "partition", "field", "codepoint"):
        if _safe(props.get(key)):
            node[key] = props[key]
    return node


def _roots(db, query):
    if not query:
        yield _ROSETTA
        for row in db.execute("SELECT DISTINCT source FROM edge ORDER BY source"):
            yield row[0]
        return
    for row in db.execute("SELECT id,kind,properties FROM node ORDER BY id"):
        if any(query in value.casefold() for value in _node(*row).values()):
            yield row[0]


def _neighbours(db, key, limit):
    return db.execute("""SELECT source,relation,target FROM edge WHERE source=?
                         UNION ALL
                         SELECT source,relation,target FROM edge WHERE target=? AND source<>?
                         ORDER BY 1,2,3 LIMIT ?""", (key, key, key, limit))


def _excerpt(db, query, limit):
    edges, expanded, nodes = [], set(), {}

    def ensure(key):
        if key not in nodes:
            row = db.execute("SELECT id,kind,properties FROM node WHERE id=?", (key,)).fetchone()
            if row is None:
                raise ValueError("An edge has a missing endpoint")
            nodes[key] = _node(*row)
        return nodes[key]["id"]

    for root in _roots(db, query):
        queue = deque([root])
        while queue:
            key = queue.popleft()
            if key in expanded:
                continue
            for source, relation, target in _neighbours(db, key, limit):
                other = source if target == key else target
                if other in expanded:
                    continue
                name = relation if _safe(relation) else "related"
                edges.append(dict(source=ensure(source), relation=name, target=ensure(target)))
                if len(edges) == limit:
                    return list(nodes.values()), edges
                queue.append(other)
            expanded.add(key)
    if not edges:
        raise ValueError("No connected nodes matched this snapshot or search")
    return list(nodes.values()), edges


def export(path: Path, *, limit: int = 1200, search: str = "") -> dict:
    """Expand incident edges in both directions. Retain only safe display fields."""
    if type(limit) is not int or not 1 <= limit <= 10000:
        raise ValueError("Choose an edge limit between 1 and 10000")
    path = Path(path)
    before = _stamp(path)
    try:
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
            _check(db)
            total = db.execute("SELECT count(*) FROM edge").fetchone()[0]
            nodes, edges = _excerpt(db, search.strip().casefold(), limit)
    except sqlite3.DatabaseError as error:
        raise ValueError("Cannot read this PictoGlyph SQLite snapshot") from error
    if _stamp(path) != before:
        raise ValueError("SQLite snapshot changed during export")
    return dict(nodes=nodes, edges=edges, title="PictoGlyph · SQLite snapshot", scope="viewer_only",
                note=f"Local excerpt of {len(edges):,} of {total:,} edges. Follows both directions from each match up to the limit. "
                     "May include reserved annotations. Excluded from training and evaluation.")
