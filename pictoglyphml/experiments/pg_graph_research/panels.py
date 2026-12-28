"""Reconcile P99's object and sign nodes with the order in the pinned editions."""
from collections import Counter, defaultdict
from contextlib import closing
import json
import sqlite3

from ..pg_context_learning.study import ARMS, cohort
from ..pg_cumulative import catalogues as cat
from ..pg_extended_research.common import sha, verify

FIELDS = ("site", "period", "object_type", "motif")
SCHEMA = """
PRAGMA foreign_keys=ON;
CREATE TABLE parent(uid TEXT PRIMARY KEY, corpus TEXT NOT NULL, group_id TEXT UNIQUE NOT NULL,
 split TEXT CHECK(split IN ('train','validation')) NOT NULL, site TEXT, period TEXT, object_type TEXT, motif TEXT);
CREATE TABLE sign(uid TEXT PRIMARY KEY, token TEXT NOT NULL);
CREATE TABLE occurrence(parent_uid TEXT REFERENCES parent, run INTEGER, pos INTEGER, sign_uid TEXT NOT NULL REFERENCES sign,
 PRIMARY KEY(parent_uid,run,pos)) WITHOUT ROWID;
CREATE INDEX by_sign ON occurrence(sign_uid,parent_uid);
CREATE VIEW next_sign AS
 SELECT a.parent_uid,a.run,a.pos,a.sign_uid AS before,b.sign_uid AS after
 FROM occurrence a JOIN occurrence b ON a.parent_uid=b.parent_uid AND a.run=b.run AND a.pos+1=b.pos;
"""


def split(data, name, arm):
    if arm not in ARMS or name not in cat.READERS:
        raise ValueError("Unknown panel or arm")
    rows = []
    for row in data[name]:
        seq = row["sequences"]
        if row.get("ordered") is False or not seq or not all(seq):
            raise ValueError("Expected intact, ordered runs")
        tokens = [s for run in seq for s in run]
        if tokens != row.get("tokens", tokens) or not all(isinstance(s, str) and s.strip() for s in tokens):
            raise ValueError("Invalid ordered sign inventory")
        rows.append(dict(row, tokens=tokens))
    return cohort({name: rows}, name, arm)


def files(base, info):
    cache = base / "discovery-cache-v1"
    if (base / "catalogues-v1").is_symlink():
        raise ValueError("Linked catalogue directory")
    panels = {}
    for phase in ("P57", "P58"):
        for name, (keys, credit) in cat.sources.PANELS[phase].items():
            paths = [cat.sources.cached(cache, k, True) for k in keys]
            hashes = {p.name: cat.sources.FILES[p.name][2] for p in paths}
            if info.get(name, {}).get("sha256") != hashes:
                raise ValueError(f"P99 does not include the required edition of {name}")
            panels[name] = dict(credit=credit, sha256=hashes)
    archive = cat._archive(base)
    if not archive or info.get("rosetta", {}).get("xml_sha256") != cat.corpus.XML_SHA256:
        raise ValueError("Expected the P99 Rosetta word inventory and local Ugarit archive")
    panels["rosetta"] = dict(credit=cat.UG_CREDIT, archive=str(archive), sha256=sha(archive), xml=cat.corpus.XML_SHA256)
    return panels


def _nodes(db, origin, kind):
    nodes = {}
    for uid, body in db.execute("""SELECT uid, body FROM node JOIN description USING(n)
            JOIN provenance USING(s) WHERE provenance.label=? AND node.kind=?""", (origin, kind)):
        if uid in nodes:
            raise ValueError(f"Ambiguous {origin} description")
        nodes[uid] = json.loads(body)
    return nodes


def _incidence(db, origin):
    counts = defaultdict(dict)
    for obj, sign, body in db.execute("""SELECT a.uid,b.uid,v.body FROM edge e
          JOIN evidence v USING(e) JOIN provenance p USING(s)
          JOIN node a ON a.n=e.a JOIN node b ON b.n=e.b
          WHERE e.relation='contains_sign' AND p.label=?""", (origin,)):
        count = json.loads(body)["count"]
        if sign in counts[obj] or type(count) is not int or count < 1:
            raise ValueError(f"Ambiguous sign multiplicity in {origin}")
        counts[obj][sign] = count
    return counts


def _reconcile(db, target, name, rows, metadata):
    origin = cat.NAMES[name]
    _, script, language, representation = cat.READERS[name]
    parents = _nodes(db, origin, "object")
    signs = _nodes(db, origin, "sign")
    edges = _incidence(db, origin)
    facets = cat._facets(script, language)
    ids = {}
    for token, total in Counter(t for row in rows for t in row["tokens"]).items():
        key = cat._code(token) if representation in ("letter", "encoded sign") else token
        uid = cat._uid(script, key)
        desc = signs.pop(uid, {})
        needed = dict(corpus=name, representation=representation, occurrences=total, **facets)
        if any(desc.get(k) != v for k, v in needed.items()):
            raise ValueError(f"P99 sign inventory changed in {origin}")
        target.execute("INSERT INTO sign VALUES(?,?)", (uid, token))
        ids[token] = uid
    totals = Counter()
    for row in rows:
        group = row["group"]
        uid = "object-" + cat.fingerprint([group])[:24]
        desc = parents.pop(uid, {})
        attrs = metadata.get(group, {})
        if desc != dict(corpus=name, split=row["split"], **attrs, **facets):
            raise ValueError(f"Parent, split or metadata mismatch for {group}")
        if edges.pop(uid, {}) != Counter(ids[t] for t in row["tokens"]):
            raise ValueError(f"Occurrence mismatch for {group}")
        target.execute("INSERT INTO parent VALUES(?,?,?,?,?,?,?,?)",
                       (uid, name, group, desc["split"], *(desc.get(k) for k in FIELDS)))
        target.executemany("INSERT INTO occurrence VALUES(?,?,?,?)",
                           ((uid, i, j, ids[s]) for i, run in enumerate(row["sequences"]) for j, s in enumerate(run)))
        totals[row["split"]] += 1
        totals.update(k for k in (*FIELDS, "language", "script") if desc.get(k))
        totals.update(occurrences=len(row["tokens"]), runs=len(row["sequences"]))
    if parents or signs or edges:
        raise ValueError(f"Unmatched source records in {origin}")
    return dict(totals, signs=len(ids), parents=len(rows), adjacent=totals["occurrences"]-totals["runs"])


def project(db, target_path, base, sources):
    totals = {}
    cache = base / "discovery-cache-v1"
    with closing(sqlite3.connect(target_path)) as target:
        target.executescript(SCHEMA)
        for name, (reader, *_) in cat.READERS.items():
            paths = [cache / k for k in sources[name]["sha256"]]
            rows, _ = cat.sources.rows_for(name, reader(*paths))
            metadata = cat._metadata(name, paths[0], cache)
            tally = totals[name] = _reconcile(db, target, name, rows, metadata)
            print(f"{name} · {tally['parents']:,} parents · {tally['occurrences']:,} sign occurrences", flush=True)
        target.commit()
    _, corpus, _ = cat.corpus.load(sources["rosetta"]["archive"])
    words = _nodes(db, "Rosetta · Ugarit", "word")
    for stream, texts in corpus.texts.items():
        counts = Counter(t for section in texts.values() for t in section)
        for key, form in corpus.forms[stream].items():
            uid = f"word:rosetta:{stream}:" + cat.fingerprint([form])[:24]
            if words.pop(uid, {}).get("occurrences") != counts[key]:
                raise ValueError("P99 Rosetta word inventory changed")
    if words:
        raise ValueError("Unexpected Rosetta words")
    return totals


def load(path, digest):
    verify(path, digest)
    panels = defaultdict(list)
    with closing(sqlite3.connect(path.as_uri()+"?mode=ro&immutable=1", uri=True)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        records = {}
        for uid, corpus, group, side, *values in db.execute("SELECT * FROM parent ORDER BY group_id"):
            row = dict(group=group, split=side, sequences=[], tokens=[], ordered=True, **dict(zip(FIELDS, values, strict=True)))
            panels[corpus].append(row)
            records[uid] = row
        for uid, run, pos, token in db.execute("""SELECT parent_uid,run,pos,token FROM occurrence o
                JOIN sign s ON s.uid=o.sign_uid ORDER BY parent_uid,run,pos"""):
            row = records[uid]
            if pos == 0:
                row["sequences"].append([])
            if len(row["sequences"]) != run+1 or len(row["sequences"][run]) != pos:
                raise ValueError("Broken occurrence order")
            row["sequences"][run].append(token)
            row["tokens"].append(token)
    return dict(panels)
