"""Single-build registry. Stable identities have source-specific descriptions and relationships."""
from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3

SCHEMA = """
PRAGMA foreign_keys=ON;
CREATE TABLE node(n INTEGER PRIMARY KEY, uid TEXT UNIQUE NOT NULL, kind TEXT NOT NULL, label TEXT NOT NULL);
CREATE TABLE provenance(s INTEGER PRIMARY KEY, label TEXT UNIQUE NOT NULL);
CREATE TABLE description(n INTEGER REFERENCES node, s INTEGER REFERENCES provenance, body TEXT NOT NULL,
 PRIMARY KEY(n,s,body)) WITHOUT ROWID;
CREATE TABLE edge(e INTEGER PRIMARY KEY, a INTEGER REFERENCES node, relation TEXT NOT NULL,b INTEGER REFERENCES node,
 UNIQUE(a,relation,b));
CREATE INDEX inbound ON edge(b,a);
CREATE TABLE evidence(e INTEGER REFERENCES edge,s INTEGER REFERENCES provenance,body TEXT NOT NULL,
 PRIMARY KEY(e,s,body)) WITHOUT ROWID;
CREATE TABLE run(plan_sha256 TEXT PRIMARY KEY, phases TEXT, device TEXT, status TEXT, parent_sha256 TEXT);
CREATE TABLE artifact(plan_sha256 TEXT REFERENCES run, arm TEXT, name TEXT, sha256 TEXT,
 PRIMARY KEY(plan_sha256,arm,name)) WITHOUT ROWID;
CREATE TABLE manifest(key TEXT PRIMARY KEY,value TEXT NOT NULL);
"""


def encode(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",",":")).replace("<","\\u003c")


class Graph:
    def __init__(self, path):
        if Path(path).exists():
            raise FileExistsError(path)
        self.db = sqlite3.connect(path)
        self.db.executescript(SCHEMA)
        self.ids, self.sources = {}, {}

    @contextmanager
    def savepoint(self):
        sizes = len(self.ids), len(self.sources)
        self.db.execute("SAVEPOINT import_source")
        try:
            yield
        except BaseException:
            self.db.execute("ROLLBACK TO import_source")
            for index, size in zip((self.ids, self.sources), sizes):
                while len(index) > size:
                    index.popitem()
            raise
        finally:
            self.db.execute("RELEASE import_source")

    def origin(self, name):
        if name not in self.sources:
            if not isinstance(name,str) or not name.strip():
                raise ValueError("Missing source")
            self.sources[name] = self.db.execute("INSERT INTO provenance(label) VALUES (?)",(name,)).lastrowid
        return self.sources[name]

    def node(self, uid, kind, label, source, **attrs):
        if not all(isinstance(k,str) and k.strip() for k in (uid,kind,label)):
            raise ValueError("Invalid node")
        if uid not in self.ids:
            index = self.db.execute("INSERT INTO node(uid,kind,label) VALUES(?,?,?)",(uid,kind,label)).lastrowid
            self.ids[uid] = index
        else:
            index = self.ids[uid]
            previous, name = self.db.execute("SELECT kind,label FROM node WHERE n=?", (index,)).fetchone()
            if previous.casefold()!=kind.casefold():
                raise ValueError(f"Conflicting types for {uid} · {previous} / {kind}")
            if name != label:
                attrs["alternate_label"] = label
        self.db.execute("INSERT OR IGNORE INTO description VALUES(?,?,?)",(index,self.origin(source),encode(attrs)))
        return uid

    def edge(self, source_id, relation, target_id, source, **attrs):
        if not isinstance(relation,str) or not relation.strip():
            raise ValueError("Missing relation")
        row = self.ids[source_id],relation,self.ids[target_id]
        ins = self.db.execute("INSERT OR IGNORE INTO edge(a,relation,b) VALUES(?,?,?)",row)
        index = ins.lastrowid if ins.rowcount else self.db.execute(
            "SELECT e FROM edge WHERE a=? AND relation=? AND b=?",row).fetchone()[0]
        self.db.execute("INSERT OR IGNORE INTO evidence VALUES(?,?,?)",(index,self.origin(source),encode(attrs)))

    def finish(self, metadata):
        for table in ("node","edge","provenance","artifact","run"):
            metadata[table] = self.db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
        metadata["types"] = dict(self.db.execute("SELECT kind,count(*) FROM node GROUP BY kind"))
        self.db.executemany("INSERT INTO manifest VALUES(?,?)",[(k,encode(v)) for k,v in metadata.items()])
        self.db.commit()
        if self.db.execute("PRAGMA quick_check").fetchone()[0]!="ok" or self.db.execute("PRAGMA foreign_key_check").fetchone():
            raise ValueError("Incomplete registry")

    def dump(self, f):
        f.write('{"sources":'+encode(list(self.sources))+',"nodes":[')
        records = self.db.execute("SELECT n,uid,kind,label,s,body FROM node JOIN description USING(n) ORDER BY n,s")
        last = 0
        for index,uid,kind,label,origin,body in records:
            if index!=last:
                if last:
                    f.write(']],')
                f.write(encode([uid,kind,label])[:-1]+',[')
                last = index
            else:
                f.write(',')
            f.write(f'[{origin-1},{body}]')
        f.write(']]],"edges":[' if last else '],"edges":[')
        records = self.db.execute("SELECT e,a,relation,b,s,body FROM edge JOIN evidence USING(e) ORDER BY e,s")
        last = 0
        for index,a,rel,b,origin,body in records:
            if index!=last:
                if last:
                    f.write(']],')
                f.write(encode([a-1,rel,b-1])[:-1]+',[')
                last = index
            else:
                f.write(',')
            f.write(str(origin-1) if body=="{}" else f'[{origin-1},{body}]')
        f.write(']]]}' if last else ']}')
