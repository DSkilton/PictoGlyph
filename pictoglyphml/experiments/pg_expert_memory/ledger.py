"""One ledger of measured comparisons with a graph projection for each expert."""
import csv
from contextlib import contextmanager
import hashlib
import io
import json
import math
from pathlib import Path
import sqlite3


SCHEMA = """
CREATE TABLE studies (
    study TEXT PRIMARY KEY, kind TEXT NOT NULL, origin TEXT NOT NULL,
    source_sha256 TEXT, imported TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE runs (
    study TEXT REFERENCES studies, job TEXT, arm TEXT NOT NULL, seed INTEGER,
    seed_count INTEGER NOT NULL, result_sha256 TEXT NOT NULL, origin TEXT NOT NULL,
    PRIMARY KEY (study,job)
);
CREATE TABLE observations (
    study TEXT, job TEXT, corpus TEXT, method TEXT, phase TEXT NOT NULL,
    n INTEGER NOT NULL, parents INTEGER NOT NULL, questions TEXT, parent_hash TEXT,
    top1 REAL NOT NULL, top3 REAL NOT NULL, gain_pp REAL NOT NULL, detail TEXT NOT NULL,
    PRIMARY KEY (study,job,corpus,method),
    FOREIGN KEY (study,job) REFERENCES runs
);
CREATE TABLE votes (
    study TEXT, job TEXT, corpus TEXT, router TEXT, expert TEXT, mean_weight REAL NOT NULL,
    PRIMARY KEY (study,job,corpus,router,expert),
    FOREIGN KEY (study,job,corpus,router) REFERENCES observations,
    FOREIGN KEY (study,job,corpus,expert) REFERENCES observations
);
CREATE VIEW evidence AS
SELECT a.*, r.arm, r.seed, r.seed_count, r.result_sha256, r.origin,
       s.kind, s.source_sha256, b.method AS control, b.top1 AS control_top1
FROM observations a JOIN runs r USING(study,job) JOIN studies s USING(study)
JOIN observations b ON a.study=b.study AND a.job=b.job AND a.corpus=b.corpus AND b.method='counts';
CREATE VIEW edges AS
SELECT study, job, corpus, method AS subject, 'gain_pp_vs' AS relation, control AS target, gain_pp AS value
FROM evidence WHERE method!=control
UNION ALL SELECT study, job, corpus, router, 'mean_weight_on', expert, mean_weight FROM votes;
PRAGMA application_id=1346848077;
PRAGMA user_version=1;
"""


@contextmanager
def connect(path, write=False):
    path = Path(path).absolute()
    if path.is_symlink() or (write and path.exists() and not path.is_file()):
        raise ValueError("Choose a regular local memory database")
    new = not path.exists() and write
    if new:
        path.touch(mode=0o600, exist_ok=False)
    db = sqlite3.connect(path.as_uri() + ("?mode=rw" if write else "?mode=ro"), uri=True, timeout=60)
    try:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA trusted_schema=OFF")
        if new:
            db.executescript("BEGIN IMMEDIATE;" + SCHEMA + "COMMIT;")
        if db.execute("PRAGMA application_id").fetchone()[0] != 1346848077 or db.execute("PRAGMA user_version").fetchone()[0] != 1:
            raise ValueError("Expected an expert memory database")
        with db:
            if write:
                db.execute("BEGIN IMMEDIATE")
            yield db
    finally:
        db.close()


def check(row):
    if not all(isinstance(row[k], str) and row[k].strip() for k in ("corpus", "method", "phase")):
        raise ValueError("Missing corpus, method or phase")
    if not 0 < int(row["parents"]) <= int(row["n"]) or not 0 <= float(row["top1"]) <= float(row["top3"]) <= 1.000000001:
        raise ValueError("Expected positive parent and gap counts and top-1 / top-3 proportions")
    if not -100 <= float(row["gain_pp"]) <= 100:
        raise ValueError("Invalid gain")


def record(db, study, job, arm, seed, seeds, path, digest, rows, cohorts=None, usage=None):
    if not rows or arm not in ("selected", "full") or seeds < 1:
        raise ValueError("Expected a selected or full comparison with a seed count")
    existing = db.execute("SELECT result_sha256 FROM runs WHERE study=? AND job=?", (study, job)).fetchone()
    if existing:
        if existing[0] != digest:
            raise ValueError("Run changed since import")
        return 0
    db.execute("INSERT INTO runs VALUES(?,?,?,?,?,?,?)", (study, job, arm, seed, seeds, digest, str(path)))
    controls = {r["corpus"]: r for r in rows if r["method"] == "counts"}
    for row in rows:
        check(row)
        corpus, method = row["corpus"], row["method"]
        ref = controls.get(corpus)
        if ref is None or any(ref.get(k) != row.get(k) for k in ("n", "parents", "unseen", "seeds")):
            raise ValueError("Need a matching two-sided count control for every panel")
        gain = 100 * (float(row["top1"]) - float(ref["top1"]))
        if not math.isclose(gain, float(row["gain_pp"]), abs_tol=1e-6):
            raise ValueError("Gain does not match the same-panel count control")
        panel = cohorts[corpus] if cohorts else {}
        detail = json.dumps({k: v for k, v in row.items() if k != "credit_by_parent"}, allow_nan=False)
        db.execute("INSERT INTO observations VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                   (study, job, corpus, method, row["phase"], int(row["n"]), int(row["parents"]),
                    panel.get("questions"), panel.get("parent_hash"), float(row["top1"]), float(row["top3"]), gain, detail))
    for corpus, gates in (usage or {}).items():
        for router, weights in gates.items():
            if not math.isclose(sum(weights.values()), 1, abs_tol=1e-5) or not all(0 <= w <= 1.000001 for w in weights.values()):
                raise ValueError("Invalid routing weights")
            db.executemany("INSERT INTO votes VALUES(?,?,?,?,?,?)",
                           [(study, job, corpus, router, expert, w) for expert, w in weights.items()])
    return len(rows)


def aggregate(db, path):
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    fields = reader.fieldnames or []
    required = {"arm", "corpus", "method", "phase", "n", "parents", "seeds", "top1", "top3", "gain_pp"}
    if not required <= set(fields) or len(set(fields)) != len(fields) or "seed" in fields:
        raise ValueError("Expected an aggregate expert summary CSV")
    arms = {}
    for row in reader:
        if None in row or None in row.values() or row.get("reserved_test_evaluated", "false").casefold() != "false":
            raise ValueError("Malformed record or reserved evaluation")
        arms.setdefault(row["arm"], []).append(row)
    if not arms:
        raise ValueError("No comparisons")
    db.execute("INSERT OR IGNORE INTO studies(study,kind,origin) VALUES(?,?,?)", (digest, "aggregate", str(path)))
    count = 0
    for arm, rows in arms.items():
        if len({r["seeds"] for r in rows}) != 1:
            raise ValueError("Mixed seed counts in one arm")
        count += record(db, digest, arm + "-mean", arm, None, int(rows[0]["seeds"]), path, digest, rows)
    return count


def _observations(result):
    for corpus, entries in result["rows"].items():
        for entry in entries:
            row = dict(entry, corpus=corpus)
            method = entry["method"]
            key = "specialist-" + corpus if method == "specialist" else method
            fit = result["final"].get(key)
            if fit:
                row.update(weights_sha256=fit["weights"], parameters=fit["parameters"], config=fit["recipe"]["config"])
                for name in ("seconds", "peak_bytes"):
                    if name in fit:
                        row[name] = fit[name]
            yield row


def verified(db, path, only_job=None):
    path = Path(path).absolute()
    if path.is_symlink() or (path / "plan.json").is_symlink():
        raise ValueError("Expected original results and plan")
    raw = (path / "plan.json").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if json.loads(raw)["study"] == "pg-scaling-v1":
        from ..pg_scaling import study
        scaling = True
    else:
        from ..pg_experts import study
        scaling = False
    if only_job is not None and only_job not in study.JOBS:
        raise ValueError("Unknown seed or arm")
    plan = study.load(path, digest)
    if plan["source"]["reserved_test_evaluated"] is not False:
        raise ValueError("Expected verified development data")
    db.execute("INSERT OR IGNORE INTO studies(study,kind,origin,source_sha256) VALUES(?,?,?,?)",
               (digest, "verified", str(path), plan["source"]["rows_sha256"]))
    count = 0
    for job in study.JOBS if only_job is None else [only_job]:
        result = study.result(path, job, plan, deep=True) if scaling else study.result(path, job, deep=True)
        if result is None:
            continue
        rows = list(_observations(result))
        metrics = path / job / "metrics.json"
        count += record(db, digest, job, result["arm"], result["seed"], 1, metrics,
                        study.sha(metrics), rows, result["cohorts"], result["usage"])
    study.load(path, digest)
    return count


def ingest(db, path):
    path = Path(path).absolute()
    if path.is_symlink():
        raise ValueError("Use the original source")
    return verified(db, path) if path.is_dir() else aggregate(db, path)
