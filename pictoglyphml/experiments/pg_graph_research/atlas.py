"""Publish a new local copy of the P99 atlas with traceable, review-only proposals."""
from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from ..pg_cumulative import registry, store
from ..pg_extended_research.common import sha, json_write
from . import audit, evidence, study


def _attach(g, output, results, digest):
    origin = f"Graph discovery · {digest[:8]}"
    count = 0
    for phase, text, links, attrs in evidence.proposals(output, results):
        fit = f"plan:{digest}:{phase}-full"
        identity = registry._tag([phase, links, attrs])
        uid = "proposal:" + digest + ":" + identity
        if uid in g.ids or any(key not in g.ids for _, key in links):
            raise ValueError("Duplicated proposal or missing P99 endpoint")
        g.node(uid, "proposal", text, origin, phase=phase, arm="full", status="development only",
               scope="Candidate relationship for review. No meaning, translation or lineage inferred.",
               training_approved=False, **attrs)
        g.edge(fit, "nominated", uid, origin)
        if phase == "P113":
            g.edge(f"plan:{digest}:P107-full", "screened", uid, origin)
        for relation, target in links:
            g.edge(uid, relation, target, origin)
        count += 1
    return count


def export(output, destination):
    plan = study.read_plan(output)
    study.check_plan(plan)
    if (destination.parent != output.parent or destination.is_relative_to(study.ROOT)
            or destination.exists() or destination.is_symlink() or destination.resolve() != destination
            or destination.name in study.previous.PROTECTED | {"catalogues-v1"}):
        raise ValueError("Use a fresh atlas directory next to the study")
    source = Path(plan["graph"])
    info, identity = audit.registry(source)
    if any(plan["sources"]["graph"][k] != v for k, v in identity.items()):
        raise ValueError("Restore the original P99 snapshot")
    audit.verify_outputs(output, plan)
    digest = sha(output / "plan.json")
    results = study.saved(output, plan)
    if len(results) != len(plan["phases"]) * len(plan["arms"]):
        raise ValueError("Complete the 32 runs before exporting the atlas")
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp)
        g = store.Graph(stage / "registry.sqlite3")
        try:
            with closing(sqlite3.connect((source/"registry.sqlite3").as_uri()+"?mode=ro&immutable=1", uri=True)) as db:
                db.backup(g.db)
            g.ids = dict(g.db.execute("SELECT uid,n FROM node"))
            g.sources = dict(g.db.execute("SELECT label,s FROM provenance"))
            if "plan:"+digest in g.ids:
                raise ValueError("This study is already in the graph")
            g.db.execute("DELETE FROM manifest")
            registry._register(g, output)
            count = _attach(g, output, results, digest)
            info.setdefault("discoveries", []).append(dict(plan=digest, proposals=count, parent=identity["registry"],
                                                           training_approved=False, reserved_test_evaluated=False))
            g.finish(info)
            registry.render(g, stage / "index.html", info)
        finally:
            g.db.close()
        json_write(stage / "manifest.json", info)
        json_write(stage / "checksums.json", {p.name: sha(p) for p in stage.iterdir()})
        if audit.registry(source)[1] != identity or study.saved(output, plan) != results:
            raise ValueError("Graph or source changed during export")
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        stage.rename(destination)
    print(f"{count} review proposals · {info['node']:,} nodes · {info['edge']:,} edges · {destination / 'index.html'}")
