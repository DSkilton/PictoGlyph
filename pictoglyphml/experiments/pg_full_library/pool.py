"""Stream local images once into a recoverable, position-indexed 24 × 24 store."""
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
import tempfile

import numpy as np

from ..pg_extended_research.common import csv_write, json_write, sha
from ..pg_image_library import workflow as base, cohort, intake
from . import scope

REQUIRED = {"tiles.u8", "index.sqlite3", "counts.json", "coverage.csv", "labelled.npz", "labels.json"}
GOOD = {"PASS", "RECOVERED"}
SIZE = 576
BATCH = 8192


def summarise(library):
    index = library / "library.sqlite3"
    stamp = intake._snapshot(index)
    with closing(intake._connect(index)) as db:
        state = dict(db.execute("SELECT k,v FROM cursor"))
        if not state.get("complete") or not state.get("candidates"):
            raise ValueError("Finish indexing the library first")
        def count(table):
            return db.execute("SELECT count(*) FROM " + table).fetchone()[0]
        result = dict(sha256=sha(index), occurrences=count("occurrences"), candidates=count("candidates"),
                      protected_hashes=count("protected"), qa_checked=count("qa"))
    if intake._snapshot(index) != stamp:
        raise ValueError("Inventory changed during preflight")
    return result


def store_labels(stage, splits, info):
    arrays = {}
    for part in cohort.SPLITS:
        for i, key in enumerate(info["names"]):
            arrays[f"{part}_{i}_x"], arrays[f"{part}_{i}_y"] = splits[part][key]
    with (stage / "labelled.tmp").open("wb") as file:
        np.savez(file, **arrays)
    (stage / "labelled.tmp").replace(stage / "labelled.npz")
    json_write(stage / "labels.json", {k: v for k, v in info.items() if k != "records"})


def load_labels(folder):
    info = json.loads((folder / "labels.json").read_bytes())
    with np.load(folder / "labelled.npz", allow_pickle=False) as arrays:
        splits = {part: {key: (arrays[f"{part}_{i}_x"], arrays[f"{part}_{i}_y"]) for i, key in enumerate(info["names"])}
                  for part in cohort.SPLITS}
    return splits, info


def labelled(splits, info, start):
    rows = []
    i = 0
    for key in info["names"]:
        for tile, record in zip(splits["train"][key][0], info["records"]["train"][key], strict=True):
            i += 1
            if i > start:
                rows.append((i, record["sha256"], key, record["archive"], record["member"], "PASS", tile.tobytes()))
                if len(rows) == BATCH:
                    yield rows
                    rows = []
    if rows:
        yield rows


def _digest(rows):
    return sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


class Writer:
    def __init__(self, stage, db, file, digest):
        self.db, self.file, self.stage = db, file, stage
        db.executescript("""
          CREATE TABLE IF NOT EXISTS binding(digest TEXT PRIMARY KEY);
          CREATE TABLE IF NOT EXISTS images(i INTEGER PRIMARY KEY, source TEXT, n INTEGER, sha TEXT, collection TEXT, path TEXT, member TEXT);
          CREATE TABLE IF NOT EXISTS chunks(id INTEGER PRIMARY KEY, source TEXT, scanned INTEGER, kept INTEGER,
                                             checksum TEXT, provenance TEXT, decisions TEXT);
        """)
        if not db.execute("SELECT 1 FROM binding").fetchone():
            with db:
                db.execute("INSERT INTO binding VALUES (?)", (digest,))
        if db.execute("SELECT * FROM binding").fetchall() != [(digest,)]:
            raise ValueError("Pool belongs to another plan")
        self.total = 0
        self.counts, self.scanned = Counter(), Counter()
        file.seek(0)
        for src, scanned, kept, checksum, provenance, decisions in db.execute(
                "SELECT source,scanned,kept,checksum,provenance,decisions FROM chunks ORDER BY id"):
            if sha256(file.read(SIZE * kept)).hexdigest() != checksum:
                raise ValueError("A committed tile block changed")
            rows = db.execute("SELECT * FROM images WHERE i>=? AND i<? ORDER BY i", (self.total, self.total+kept)).fetchall()
            if _digest(rows) != provenance or len(rows) != kept:
                raise ValueError("Index no longer matches the image store")
            counts = {(src, c, s): v for c, s, v in json.loads(decisions)}
            if sum(counts.values()) != scanned or sum(n for (_, _, s), n in counts.items() if s in GOOD) != kept:
                raise ValueError("Counts do not reconcile")
            self.scanned[src] += scanned
            self.counts.update(counts)
            self.total += kept
        if db.execute("SELECT count(*) FROM images").fetchone()[0] != self.total:
            raise ValueError("Unexpected unbound records")
        file.truncate(SIZE * self.total)

    def write(self, src, batch, reject):
        block, rows, counts = bytearray(), [], Counter()
        for n, digest, collection, path, member, status, tile in batch:
            if bool(tile is not None) != (status in GOOD):
                raise ValueError(f"Invalid {src} status or missing image {status}")
            if tile is not None:
                if len(tile) != SIZE:
                    raise ValueError("Wrong image shape")
                reason = reject(digest, tile)
                if reason:
                    status = reason
                else:
                    rows.append((self.total+len(rows), src, n, digest, collection, path, member))
                    block.extend(tile)
            counts[src, collection, status] += 1
        decisions = json.dumps([(c, s, v) for (_, c, s), v in sorted(counts.items())])
        self.file.write(block)
        self.file.flush()
        os.fsync(self.file.fileno())
        with self.db:
            self.db.executemany("INSERT INTO images VALUES (?,?,?,?,?,?,?)", rows)
            self.db.execute("INSERT INTO chunks VALUES (NULL,?,?,?,?,?,?)",
                            (src, len(batch), len(rows), sha256(block).hexdigest(), _digest(rows), decisions))
        self.total += len(rows)
        self.scanned[src] += len(batch)
        self.counts.update(counts)

    def consume(self, src, expected, batches, reject):
        if self.scanned[src] < expected:
            for batch in batches:
                self.write(src, batch, reject)
                print(f"{src} · checked {self.scanned[src]:,}/{expected:,} · {self.total:,} images retained", flush=True)
        if self.scanned[src] != expected:
            raise ValueError(f"Incomplete {src} stream. Expected {expected} rows, saw {self.scanned[src]}")

    def finish(self, info):
        counts = dict(scanned=dict(self.scanned), total=self.total, labelled=info["counts"],
                      kept=dict(sum_kept(self.counts)), reserved_test_evaluated=False)
        if not self.total or self.total != sum(counts["kept"].values()) or self.file.tell() != SIZE*self.total:
            raise ValueError("Incomplete tile store")
        lines = [dict(source=s, collection=c, decision=d, included=int(d in GOOD), images=n)
                 for (s, c, d), n in sorted(self.counts.items())]
        with tempfile.TemporaryDirectory(dir=self.stage) as directory:
            temp = Path(directory) / "coverage.csv"
            csv_write(temp, lines, ("source", "collection", "decision", "included", "images"))
            temp.replace(self.stage / temp.name)
        json_write(self.stage / "counts.json", counts)


def sum_kept(counts):
    result = Counter()
    for (src, _, decision), n in counts.items():
        if decision in GOOD:
            result[src] += n
    return result


def _extras(writer, plan, library, data, splits, info, bull):
    from . import stream, parquet
    deny = scope.Gate(plan["scope"], bull)
    raw = {r["sha256"] for part in cohort.SPLITS for rows in info["records"][part].values() for r in rows}
    tiles = {sha256(row).digest() for part in cohort.SPLITS for x, _ in splits[part].values() for row in x}

    index = library / "library.sqlite3"
    stamp = intake._snapshot(index)
    with closing(intake._connect(index)) as db:
        print("Checking indexed aliases for exclusions", flush=True)
        query = """SELECT o.collection,o.path,o.member,o.sha FROM occurrences o
                   JOIN candidates c ON o.sha=c.sha WHERE o.n<>c.n"""
        blocked = {digest for collection, path, member, digest in db.execute(query) if deny(collection, path, member, digest)}

    def permit(collection, path, member, digest):
        if digest in raw:
            return "LABELLED_OR_HELD_SOURCE"
        if digest in blocked:
            return "EXCLUDED_ALIAS"
        return deny(collection, path, member, digest)

    def reject(digest, tile):
        if sha256(tile).digest() in tiles:
            return "LABELLED_OR_HELD_TILE"

    batches = stream.batches(library, batch=BATCH, start=writer.scanned["inventory"], permit=permit)
    writer.consume("inventory", plan["index"]["candidates"], batches, reject)
    with closing(intake._connect(index)) as db:
        seen = {r[0] for r in writer.db.execute("SELECT sha FROM images WHERE source='parquet'")}
        def allow_parquet(collection, path, member, digest):
            if digest in raw or db.execute("SELECT 1 FROM protected WHERE sha=?", (digest,)).fetchone():
                return "PROTECTED_OR_LABELLED"
            if collection in deny.skip or path in deny.skip:
                return "LOCAL_HOLD"
            if db.execute("SELECT 1 FROM candidates WHERE sha=?", (digest,)).fetchone() or digest in seen:
                return "DUPLICATE_RAW"
            return bull(collection, path, member, digest)

        def unique(digest, tile):
            if digest in seen:
                return "DUPLICATE_RAW"
            seen.add(digest)
            return reject(digest, tile)

        batches = parquet.batches(data, plan["parquet"], batch=BATCH, start=writer.scanned["parquet"], permit=allow_parquet)
        writer.consume("parquet", plan["parquet"]["rows"], batches, unique)
    if intake._snapshot(index) != stamp:
        raise ValueError("Library changed while reading")


def build(output, plan, bull=None):
    expected = sha(output / "plan.json")
    stage, folder = output / ".building", output / "pool"
    if base._verified(folder, REQUIRED, expected):
        return
    stage.mkdir(exist_ok=True, mode=0o700)
    if stage.is_symlink() or any(p.is_symlink() or not p.is_file() or p.stat().st_nlink != 1 for p in stage.iterdir()):
        raise ValueError("Unexpected object in the staging area")
    library = Path(plan["library"]) if plan["library"] else None
    root = Path(plan["root"])
    data = base._library(root, library)
    splits, info = cohort.load(root, data, plan["sources"]["selected"], Path(plan["archive"]), plan["panel"])
    print(f"Labelled development panels · {len(info['names'])} alphabets", flush=True)
    store_labels(stage, splits, info)
    with closing(sqlite3.connect(stage / "index.sqlite3")) as db, (stage / "tiles.u8").open("a+b") as file:
        writer = Writer(stage, db, file, expected)
        writer.consume("labelled", sum(info["counts"]["train"].values()),
                       labelled(splits, info, writer.scanned["labelled"]), lambda *_: None)
        if library:
            _extras(writer, plan, library, data, splits, info, bull)
        writer.finish(info)
    if sha(output / "plan.json") != expected or plan != base.read_plan(output, expected):
        raise ValueError("Plan changed during intake")
    base._publish(stage, folder, REQUIRED, expected, dict(device="cpu"))


def mmap(folder):
    count = json.loads((folder / "counts.json").read_bytes())["total"]
    if count <= 0 or (folder / "tiles.u8").stat().st_size != SIZE*count:
        raise ValueError("Damaged tile store")
    return np.memmap(folder / "tiles.u8", mode="r", dtype=np.uint8, shape=(count, SIZE))
