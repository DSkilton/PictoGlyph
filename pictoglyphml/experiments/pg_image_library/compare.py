"""Print the paired results from a verified image lab run."""
import argparse
import csv
import json
from pathlib import Path

from . import workflow


def _pct(value):
    return "—" if value is None else f"{float(value):.2%}"


def compare(output):
    plan = workflow.load_plan(output)
    if not workflow.completed(output):
        return workflow.status(output)
    arms = json.loads((output / "result/summary.json").read_bytes())["arms"]
    left, right = arms["selected"], arms["full"]
    print(f"Images · {left['n_train']:,} selected · {right['n_train']:,} full · {right['context']['image']['n']:,} validation")
    print(f"{'Method':<24} {'Selected':>9} {'Full':>9} {'Top 3':>9} {'Equal group':>12} {'Fixed':>8} {'Broken':>8}")
    for name in right["methods"]:
        a, b = left["metrics"][name], right["metrics"][name]
        print(f"{name:<24} {_pct(a['top1']):>9} {_pct(b['top1']):>9} {_pct(b['top3']):>9} "
              f"{_pct(b['equal_script_top1']):>12} {b['fixed']:>8,} {b['broken']:>8,}")
    print("Fixed and broken compare against the standard CNN. Known uses the true alphabet.")
    print(f"Full router top 1 {_pct(right['diagnostics']['script_top1'])} · top 2 {_pct(right['diagnostics']['script_top2'])}")
    print(f"\nCompanion tests · selected {left['chosen']} · full {right['chosen']}")
    print(f"{'Condition':<24} {'Selected':>9} {'Full':>9} {'Top 3':>9} {'Full count':>12}")
    for name, b in right["context"].items():
        if b["n"]:
            print(f"{name:<24} {_pct(left['context'][name]['top1']):>9} {_pct(b['top1']):>9} {_pct(b['top3']):>9} {b['n']:>12,}")
    if plan["sequence"]:
        print(f"\n{'Sequence method':<24} {'Selected':>9} {'Full':>9} {'Top 3':>9} {'Gaps':>12}")
        with (output / "sequence/summary.csv").open(newline="") as stream:
            seq = {(r["method"], r["arm"]): r for r in csv.DictReader(stream) if r["corpus"] == "all"}
        for (name, arm), b in seq.items():
            if arm == "full":
                print(f"{name:<24} {_pct(seq[name,'selected']['top1']):>9} {_pct(b['top1']):>9} "
                      f"{_pct(b['top3']):>9} {int(b['n']):>12,}")
    print(f"\nReader · {output / 'result/index.html'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    compare(args.output.resolve())
