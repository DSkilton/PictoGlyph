"""Run the PictoGlyph P27–P30 Rosetta studies in a new directory."""

import argparse
import os
from pathlib import Path

from .study import execute
from .report import render


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--keys", type=Path, help="Check an existing translation-key export")
    parser.add_argument("--archive", type=Path, help="Verified local Ugarit ZIP instead of the pinned download")
    parser.add_argument("--tei", type=Path, help="Verified local Berlin XML instead of the pinned download")
    args = parser.parse_args()
    os.umask(0o077)
    data = execute(args.output, args.keys, args.archive, args.tei)
    render(args.output / "index.html", data)
    for row in data["comparisons"]:
        print(f"{row['phase']} {row['direction']}  {row['n']:4d} queries   selected {row['selected_mean']:.2%}"
              f"   full {row['full']:.2%}   vs {row['control']} {row['gain_pp']:+.2f} pp")
    print("P29 · Rosetta neighbours", data["P29"]["rosetta"]["combined"]["all"]["neighbours"])
    for name, result in data["P30"].items():
        print("P30", name, "closest", result["closest_pairs"], "matched totals", result["matched_counts"]["wins"])
    print("Report", args.output / "index.html")


if __name__ == "__main__":
    main()
