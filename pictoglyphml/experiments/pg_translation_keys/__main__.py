"""Create a new local graph and a portable reference explorer."""

import argparse
import hashlib
import json
import shutil
import sqlite3
from collections import Counter
from pathlib import Path

from .graph import CATALOGUE, build_graph
from .snapshot import write_snapshot


def export(output, database=None, sha256=None):
    graph = build_graph()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    try:
        stats = write_snapshot(output / "knowledge-graph.sqlite3", graph, database, sha256)
        nodes = graph["nodes"]
        summary = {
            "scope": "reference_only", "training_approved": False, "reserved_test_evaluated": False,
            "catalogue_sha256": hashlib.sha256(CATALOGUE.read_bytes()).hexdigest(),
            "base_sha256": sha256, "snapshot": stats,
            "reference_nodes": dict(Counter(n["type"] for n in nodes)),
            "reference_edges": len(graph["edges"]),
            "focus_scripts": [n["label"] for n in nodes if n["details"].get("focus")],
            "artefacts": dict(Counter(n["details"]["category"] for n in nodes if n["type"] == "artefact")),
        }
        for name, content in (("graph.json", graph), ("summary.json", summary)):
            (output / name).write_text(json.dumps(content, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        template = Path(__file__).with_name("explorer.html").read_text(encoding="utf-8")
        payload = json.dumps(graph, ensure_ascii=True, separators=(",", ":")).replace("<", "\\u003c")
        (output / "index.html").write_text(template.replace("__GRAPH_PAYLOAD__", payload), encoding="utf-8")
    except BaseException:
        shutil.rmtree(output)
        raise
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory")
    parser.add_argument("--database", type=Path, help="Stable PictoGlyph SQLite export to copy and extend")
    parser.add_argument("--sha256", help="Expected SHA-256 of the existing export")
    args = parser.parse_args()
    try:
        summary = export(args.output, args.database, args.sha256)
    except (ValueError, OSError, sqlite3.Error) as exc:
        parser.error(str(exc))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Reference explorer · {args.output / 'index.html'}")
    print(f"SQLite snapshot · {args.output / 'knowledge-graph.sqlite3'}")


if __name__ == "__main__":
    main()
