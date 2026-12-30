"""Record development evidence without changing any reader, gate or training set."""
import argparse
import json
import os
from pathlib import Path

from . import ledger


def browse(db, output):
    entries = []
    for row in db.execute("SELECT * FROM evidence ORDER BY kind DESC, study, job, corpus, method"):
        item = dict(row)
        source = Path(item["origin"])
        item["origin"] = source.name if item["kind"] == "aggregate" else source.parent.parent.name
        item["detail"] = json.loads(item["detail"])
        entries.append(item)
    if not entries:
        raise ValueError("Import completed results first")
    votes = [dict(row) for row in db.execute("SELECT * FROM votes")]
    data = json.dumps(dict(entries=entries, votes=votes), separators=(",", ":"), allow_nan=False)
    template = Path(__file__).with_name("browse.html").read_text(encoding="utf-8")
    with Path(output).open("x", encoding="utf-8") as f:
        f.write(template.replace("{{DATA}}", data.replace("<", r"\u003c")))
    return len(entries)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True, type=Path)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("import").add_argument("sources", nargs="+", type=Path)
    commands.add_parser("browse").add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with ledger.connect(args.db, write=args.action == "import") as db:
        if args.action == "import":
            count = sum(ledger.ingest(db, p) for p in args.sources)
            print(f"{count:,} new comparisons · {args.db}")
        else:
            count = browse(db, args.output)
            print(f"{count:,} comparisons · {args.output}")


if __name__ == "__main__":
    main()
