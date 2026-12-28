"""Build an offline 3D atlas. No server, model updates or queue changes."""
import argparse
from pathlib import Path
import sys

from . import builder


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, help="Scan completed graphs in the research root's post-submission directory")
    p.add_argument("--include", action="append", type=Path, default=[], help="Graph JSON or Rosetta summary.json")
    p.add_argument("--sqlite", action="append", type=Path, default=[], help="Opt in to a read-only bounded SQLite excerpt")
    p.add_argument("--search", default="", help="Initial search for SQLite exports")
    p.add_argument("--limit", type=int, default=1200, help="Maximum SQLite links per excerpt")
    p.add_argument("--discover", action="store_true", help="Run the offline Linear A pair discovery pilot on the pinned cache")
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    if args.output.exists() or args.output.is_symlink():
        p.error("Choose a fresh atlas filename")
    if args.discover and not args.root:
        p.error("--discover requires --root")
    graphs = []
    if args.root:
        for path in builder.series(args.root):
            try:
                graphs.extend(builder.from_file(path, checked=True))
            except (ValueError, KeyError, TypeError, OSError, AttributeError, IndexError) as error:
                print(f"Skipped {path} · {error}", file=sys.stderr)
    for path in args.include:
        graphs.extend(builder.from_file(path))
    if args.discover:
        from .leads import discover
        graphs.append(dict(discover(args.root / "post-submission/discovery-cache-v1"), category="Discovery", badge="Pilot"))
    for path in args.sqlite:
        from .sqlite_export import export
        graphs.append(dict(export(path, limit=args.limit, search=args.search), category="Local", badge="Excerpt", origin=path.parent.name))
    graphs = builder.unique_graphs([builder.reference(), *graphs])
    graphs.sort(key=lambda g: ({"Research": 0, "Discovery": 1, "Rosetta": 2, "Reference": 3, "Local": 4}.get(g["category"], 4),
                               {"P91–P98": 0, "P91 + P98": 0, "P83–P90": 1}.get(g.get("badge"), 2)))
    for graph in graphs:
        print(f'{graph["title"]} · {len(graph["nodes"]):,} nodes · {len(graph["edges"]):,} edges')
    builder.write(args.output, graphs)
    print(f"Offline atlas · {args.output}")


if __name__ == "__main__":
    main()
