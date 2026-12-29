"""Replay just the P146 statistical controls on the original ten streams, locally on CPU."""
import argparse
import os
from pathlib import Path

from pictoglyphml.experiments.pg_context_learning.study import check_mount
from pictoglyphml.experiments.pg_extended_research.common import csv_write
from pictoglyphml.experiments.pg_experts import evidence, experiment, panels
from pictoglyphml.experiments.pg_unified import ranking, sources


def experts(panel):
    scores = experiment._statistical(panel)
    return {name: scores[name] for name in experiment.EXPERTS[:3]}


def evaluate(records, arm):
    inner, final = panels.split(records, arm)
    data = panels.prepare(inner)
    gate = evidence.fit_gate([(experts(p), p["validation"][1].numpy()) for p in data.values()])
    for name, panel in panels.prepare(final).items():
        scores = experts(panel)
        mixtures = evidence.route(gate, scores)
        target = panel["validation"][1].numpy()
        row = dict(arm=arm, corpus=name, n=len(target), parents=len(set(panel["parents"])), unseen=int((target < 0).sum()))
        scores.update({key: value[0] for key, value in mixtures.items()})
        for method, probs in scores.items():
            row[method] = round(float(100 * ranking.credit(probs, target).mean()), 4)
        yield row


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error("Choose a fresh CSV")
    root = Path(os.environ.get("PICTOGLYPH_RESEARCH_ROOT", "/srv/research/PictoGlyph/research")).absolute()
    check_mount(root)
    records, info = sources.from_cache(root)
    if info["reserved_test_evaluated"] is not False or info["rows_sha256"] != panels.fingerprint(records):
        raise ValueError("Expected the ten verified development streams")
    print(info["rows_sha256"], flush=True)
    rows = [r for arm in ("selected", "full") for r in evaluate(records, arm)]
    csv_write(args.output, rows, list(rows[0]))
    print(args.output)


if __name__ == "__main__":
    main()
