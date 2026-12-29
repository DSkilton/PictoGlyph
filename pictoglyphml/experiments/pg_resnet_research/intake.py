"""P132 · Reuse the verified P125 inputs and add only separately reviewed archives."""
from collections import Counter
from contextlib import closing
from hashlib import sha256
from itertools import islice
import csv
import json
from pathlib import Path
import re
import sqlite3

import numpy as np

from ..pg_extended_research.common import json_write, sha, verify
from ..pg_full_library import bullinger, pool, scope, stream
from ..pg_image_library import cohort, intake, workflow

REQUIRED = {"tiles.u8", "index.sqlite3", "counts.json", "coverage.csv", "audit.json"}
GENERATED = re.compile(r"(?:^|/)(?:manifests|triage-results)(?:/|$)|(?:^|[ /_.-])contact[-_ ]?sheets?(?:[ /_.-]|$)", re.I)
ORIGINAL = ("labelled", "inventory", "parquet")


def _coverage(folder, counts):
    checked, retained, exclusions, holds = Counter(), Counter(), Counter(), Counter()
    with (folder / "coverage.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            n, source, reason = int(row["images"]), row["source"], row["decision"]
            if n < 1 or source not in ORIGINAL or row["included"] != str(int(reason in pool.GOOD)):
                raise ValueError("Invalid P125 coverage")
            checked[source] += n
            if reason in pool.GOOD:
                retained[source] += n
            else:
                exclusions[reason] += n
            if reason == "LOCAL_HOLD":
                holds[row["collection"]] += n
    if checked != Counter(counts["scanned"]) or retained != Counter(counts["kept"]) or retained.total() != counts["total"]:
        raise ValueError("P125 coverage and counts disagree")
    if counts["kept"]["labelled"] != sum(counts["labelled"]["train"].values()):
        raise ValueError("P125 labelled training count disagrees with the supervised panel")
    return dict(prior_exclusions=dict(exclusions), prior_held_collections=dict(holds), prior_holds=holds.total())


def _copy(folder, writer, counts):
    """Replay only previously retained records. Keep labelled rows in their original order."""
    pixels = pool.mmap(folder)
    offset = 0
    with closing(intake._connect(folder / "index.sqlite3")) as db:
        if db.execute("SELECT count(*) FROM images").fetchone()[0] != len(pixels):
            raise ValueError("P125 provenance and tile count disagree")
        for src in ORIGINAL:
            expected = counts["kept"].get(src, 0)
            start = offset + writer.scanned[src]
            end = offset + expected
            cursor = db.execute("SELECT * FROM images WHERE i>=? AND i<? ORDER BY i", (start, end))
            while records := cursor.fetchmany(pool.BATCH):
                batch = []
                for i, actual, n, digest, collection, path, member in records:
                    if i != start or src != actual:
                        raise ValueError("Unexpected P125 record order")
                    start += 1
                    if GENERATED.search("/".join((collection, path or "", member or ""))):
                        if src == "labelled":
                            raise ValueError("Unexpected generated input in supervised training")
                        decision, tile = "GENERATED_OR_MANIFEST", None
                    else:
                        decision, tile = "PASS", pixels[i].tobytes()
                    batch.append((n, digest, collection, path, member, decision, tile))
                writer.write(src, batch, lambda *_: None)
            if start != end:
                raise ValueError("Incomplete P125 stream")
            offset = end
            print(f"P132 · {src} · {expected:,} previously retained rows checked", flush=True)


def _review(library, original, plan):
    path = Path(plan["scope"])
    if original.get("decisions") and path.samefile(original["decisions"]):
        raise ValueError("Use a separate P132 scope file")
    verify(intake._plain(path), plan["scope_sha256"])
    update = scope.review(library, path)
    prior = original["scope"]
    if update["sha256"] != plan["scope_sha256"] or update["ledger"] != prior["ledger"]:
        raise ValueError("The new scope or original ledger changed")
    decisions = dict(prior["decisions"])
    approved = []
    for name, row in update["decisions"].items():
        if decisions.get(name, {}).get("action") != "HOLD":
            raise ValueError(f"Only previously held paths can be reviewed here: {name}")
        if row["action"] == "LOCAL_TRAIN_AND_SCORE":
            approved.append(name)
            decisions[name] = row
    if not approved:
        raise ValueError("No newly reviewed archive. Omit the optional scope for the standard study.")
    return dict(ledger=prior["ledger"], decisions=decisions), sorted(approved)


def _label_guard(root, library, original, folder):
    """P125 did not retain raw calibration or validation file hashes in its tile index."""
    data = workflow._library(root, library)
    archive, manifest = Path(original["archive"]), original["sources"]
    pins = workflow.sources(root, archive, library, None, manifest["selected"], offline=True)["pins"]
    if pins != manifest["pins"]:
        raise ValueError("Label source pins changed")
    splits, info = cohort.load(root, data, manifest["selected"], archive, original["panel"])
    saved, metadata = pool.load_labels(folder)
    if info["tokens"] != metadata["tokens"] or list(info["names"]) != list(metadata["names"]):
        raise ValueError("Label vocabulary changed")
    raw, tiles = set(), set()
    for part in cohort.SPLITS:
        for key in info["names"]:
            x, y = splits[part][key]
            a, b = saved[part][key]
            if not np.array_equal(x, a) or not np.array_equal(y, b):
                raise ValueError("Label panels changed")
            raw.update(r["sha256"] for r in info["records"][part][key])
            tiles.update(sha256(tile).digest() for tile in x)
    return data, raw, tiles


def _aliases(db, gate):
    query = """SELECT o.collection,o.path,o.member,o.sha,o.blocked FROM occurrences o
               JOIN candidates c ON o.sha=c.sha WHERE o.n<>c.n"""
    return {digest for group, path, member, digest, blocked in db.execute(query)
            if blocked or GENERATED.search("/".join((group, path, member))) or gate(group, path, member, digest)}


def _candidates(db, approved, start, permit):
    query = """SELECT o.n,c.sha,o.collection,o.path,o.member,o.bytes,q.status,o.sha,o.blocked,p.sha,q.n,
                      EXISTS(SELECT 1 FROM occurrences a WHERE a.path=o.path AND a.member=o.member AND a.n<>o.n)
               FROM occurrences o CROSS JOIN candidates c ON c.n=o.n
               LEFT JOIN protected p ON p.sha=c.sha LEFT JOIN qa q ON q.sha=c.sha
               WHERE o.path=? ORDER BY o.member,o.n LIMIT -1 OFFSET ?"""
    for name, count in approved:
        if start >= count:
            start -= count
            continue
        for row in db.execute(query, (name, start)):
            yield (*row[:7], stream._reason(row, permit))
        start = 0


def _expand(folder, writer, original, plan):
    library = Path(original["library"])
    config = library / "configuration.json"
    index = library / "library.sqlite3"
    before = intake._snapshot(index)
    verify(config, original["sources"]["pins"]["configuration"])
    revised, names = _review(library, original, plan)
    verify(index, original["index"]["sha256"])
    bull = bullinger.prepare(library)
    if bull.summary != original["bullinger"]:
        raise ValueError("Bullinger source partitions changed")
    if any(name.startswith(bullinger.SOURCE + "/") for name in names) and bull.summary["status"] != "READY":
        raise ValueError("Bullinger training partitions unavailable")
    gate = scope.Gate(revised, bull)
    data, raw, tiles = _label_guard(Path(plan["root"]), library, original, folder)
    with closing(intake._connect(index)) as db:
        aliases = _aliases(db, gate)

        def permit(group, path, member, digest):
            if GENERATED.search("/".join((group, path, member))):
                return "GENERATED_OR_MANIFEST"
            if digest in raw:
                return "LABELLED_OR_HELD_SOURCE"
            if digest in aliases:
                return "EXCLUDED_ALIAS"
            return gate(group, path, member, digest)

        def reject(digest, tile):
            if sha256(tile).digest() in tiles:
                return "LABELLED_OR_HELD_TILE"

        query = "SELECT count(*) FROM occurrences o JOIN candidates c ON c.n=o.n WHERE o.path=?"
        approved = [(name, db.execute(query, (name,)).fetchone()[0]) for name in names]
        if any(count == 0 for _, count in approved):
            raise ValueError("No inventory candidates for a newly reviewed path")
        expected = sum(n for _, n in approved)
        rows = _candidates(db, approved, writer.scanned["reviewed"], permit)
        with closing(stream._results(data, rows)) as results:
            def batches():
                while block := list(islice(results, pool.BATCH)):
                    if before != intake._snapshot(index):
                        raise ValueError("Library changed during expansion")
                    yield block
            writer.consume("reviewed", expected, batches(), reject)
    verify(config, original["sources"]["pins"]["configuration"])
    verify(Path(plan["scope"]), plan["scope_sha256"])
    if before != intake._snapshot(index):
        raise ValueError("Library changed during expansion")
    return dict(approved)


def build(source: Path, output: Path, plan: dict) -> dict:
    """Called under the study lock after verifying the prior plan and pool receipts."""
    folder, stage, dest = source / "pool", output / ".building-p132", output / "pool"
    if output.resolve(strict=True) != output or dest.exists() or dest.is_symlink():
        raise ValueError("Use a private study with no published P132 pool")
    expected, prior = sha(output / "plan.json"), sha(source / "plan.json")
    original, counts = intake._read(source / "plan.json"), intake._read(folder / "counts.json")
    plan = json.loads(json.dumps(plan, default=str))
    if (original["reserved_test_evaluated"] is not False or counts["reserved_test_evaluated"] is not False
            or original["root"] != plan["root"] or intake._read(output / "plan.json") != plan
            or plan.get("source_sha256", prior) != prior or plan.get("source", str(source)) != str(source)):
        raise ValueError("Expected matching development plans")
    audit = _coverage(folder, counts)
    stage.mkdir(mode=0o700, exist_ok=True)
    allowed = REQUIRED | {"index.sqlite3-journal", "audit.json.tmp", "counts.json.tmp"}
    if stage.is_symlink() or any(p.name not in allowed or p.is_symlink() or not p.is_file() or p.stat().st_nlink != 1
                                 for p in stage.iterdir()):
        raise ValueError("Unexpected object in P132 staging")
    with closing(sqlite3.connect(stage / "index.sqlite3")) as db, (stage / "tiles.u8").open("a+b") as file:
        writer = pool.Writer(stage, db, file, sha256((expected + prior).encode()).hexdigest())
        _copy(folder, writer, counts)
        approved = _expand(folder, writer, original, plan) if plan.get("scope") else {}
        additions = dict(db.execute("SELECT path,count(*) FROM images WHERE source='reviewed' GROUP BY path")) if approved else {}
        writer.finish(dict(counts=counts["labelled"]))
    new = intake._read(stage / "counts.json")
    added = new["kept"].get("reviewed", 0)
    removed = counts["total"] + added - new["total"]
    if (new["kept"]["labelled"] != counts["kept"]["labelled"] or removed < 0 or added != sum(additions.values())
            or additions.keys() != approved.keys()):
        raise ValueError("Incomplete P132 intake or empty expansion. Inspect staging coverage before retry.")
    prior_decisions = original.get("scope", {}).get("decisions", {})
    held_paths = sorted(name for name, row in prior_decisions.items() if row["action"] == "HOLD" and name not in approved)
    audit.update(new, plan_sha256=expected, source_plan_sha256=prior, source_total=counts["total"], held_paths=held_paths,
                 added=added, removed=removed, reviewed_candidates=approved, reviewed_added=additions,
                 bullinger=original.get("bullinger", {}))
    json_write(stage / "audit.json", audit)
    verify(output / "plan.json", expected)
    verify(source / "plan.json", prior)
    stage.rename(dest)
    print(f"P132 · {removed:,} removed · {added:,} added · {new['total']:,} tiles per pass", flush=True)
    return audit
