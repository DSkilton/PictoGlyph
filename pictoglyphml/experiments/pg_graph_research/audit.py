"""Read P99 without mutation, audit connectivity and build a restricted ordered projection."""
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from ..pg_extended_research.common import json_write, sha, verify
from . import panels

INDEX = "occurrences.sqlite3"
AUDIT = "connectivity.json"


def _file(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular file at {path}")
    return path


def registry(folder):
    if not folder.is_dir() or folder.resolve() != folder:
        raise ValueError("Choose the original P99 directory containing registry.sqlite3")
    path = folder / "registry.sqlite3"
    if any(Path(str(path)+ext).exists() for ext in ("-wal", "-shm", "-journal")):
        raise ValueError("Expected a closed P99 snapshot")
    hashes = json.loads(_file(folder / "checksums.json").read_bytes())
    for name in ("registry.sqlite3", "manifest.json"):
        verify(_file(folder / name), hashes[name])
    info = json.loads((folder / "manifest.json").read_bytes())
    for item in (info, info["catalogues"]):
        if item.get("reserved_test_evaluated") is not False or item.get("training_approved") is not False:
            raise ValueError("Expected a reference-only P99 graph")
    if info.get("schema") != 1:
        raise ValueError("Unknown graph schema")
    return info, dict(credit="P99 cumulative reference graph", registry=hashes[path.name],
                      manifest=hashes["manifest.json"], checksums=sha(folder / "checksums.json"))


def census(db, info):
    db.execute("PRAGMA trusted_schema=OFF")
    if db.execute("PRAGMA quick_check").fetchone()[0] != "ok" or db.execute("PRAGMA foreign_key_check").fetchone():
        raise ValueError("P99 failed integrity checks")
    if {k: json.loads(v) for k, v in db.execute("SELECT key,value FROM manifest")} != info:
        raise ValueError("P99 manifest and graph disagree")
    kinds = dict(db.execute("SELECT n,kind FROM node"))
    parents = {i: i for i in kinds}
    sizes = dict.fromkeys(kinds, 1)
    touched, observed = set(), set()
    relations = Counter()

    def find(n):
        while parents[n] != n:
            parents[n] = parents[parents[n]]
            n = parents[n]
        return n

    for a, relation, b in db.execute("SELECT a,relation,b FROM edge"):
        if a not in kinds or b not in kinds:
            raise ValueError("Missing graph endpoint")
        relations[relation] += 1
        if relation == "contains_sign" and kinds[a] == "object" and kinds[b] == "sign":
            observed.add(b)
        touched.add(a)
        touched.add(b)
        u, v = find(a), find(b)
        if u != v:
            if sizes[u] < sizes[v]:
                u, v = v, u
            parents[v] = u
            sizes[u] += sizes.pop(v)
    if len(kinds) != info["node"] or relations.total() != info["edge"] or Counter(kinds.values()) != info["types"]:
        raise ValueError("Inconsistent P99 counts")
    isolation = Counter(k for i, k in kinds.items() if i not in touched)
    return dict(nodes=len(kinds), edges=relations.total(), components=len(sizes),
                largest_components=sorted(sizes.values(), reverse=True)[:10], isolated=isolation.total(),
                isolated_by_type=dict(isolation), types=info["types"], relations=dict(relations.most_common()),
                sign_nodes_with_object_edges=len(observed), verified_runs=info["run"],
                sources=info["provenance"], bridges=info["bridges"],
                snapshot_bridges=info.get("snapshot", {}).get("bridges"),
                interpretation="Weak connectivity across all relations includes inventory and study links. "
                               "Only reconciled development occurrences enter sign models.")


def inputs(root, graph, folder, build=False):
    base = root / "post-submission"
    info, stamps = registry(graph)
    sources = panels.files(base, info["catalogues"])
    archive = Path(sources["rosetta"]["archive"])
    if build:
        print("Checking P99 connectivity and source-specific sign counts", flush=True)
        with closing(sqlite3.connect((graph / "registry.sqlite3").as_uri()+"?mode=ro&immutable=1", uri=True)) as db:
            report = census(db, info)
            report["panels"] = panels.project(db, folder / INDEX, base, sources)
        report.update(registry_sha256=stamps["registry"], reserved_test_evaluated=False)
        if registry(graph)[1] != stamps or panels.files(base, info["catalogues"]) != sources:
            raise ValueError("Inputs changed while reading the graph")
        print(f"{report['nodes']:,} nodes · {report['edges']:,} edges · {report['components']:,} components", flush=True)
        json_write(folder / AUDIT, report)
    sources["graph"] = dict(stamps, audit=sha(_file(folder / AUDIT)), occurrences=sha(_file(folder / INDEX)))
    return archive, sources


def verify_outputs(output, plan):
    stamps = plan["sources"]["graph"]
    verify(_file(output / AUDIT), stamps["audit"])
    verify(_file(output / INDEX), stamps["occurrences"])
