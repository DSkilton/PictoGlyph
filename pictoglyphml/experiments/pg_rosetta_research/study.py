"""Execute the four development studies and retain paired, auditable evidence."""

import csv
import hashlib
import json
from pathlib import Path
from statistics import fmean

from ..pg_translation_keys.graph import CATALOGUE, build_graph
from . import align, blind, context, corpus, signs, structure


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_keys(folder):
    expected = digest(CATALOGUE)
    if folder is None:
        return {"mode": "bundled_reference", "catalogue_sha256": expected}
    folder = Path(folder)
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    if summary.get("catalogue_sha256") != expected or summary.get("scope") != "reference_only":
        raise ValueError("Unexpected translation-key reference catalogue")
    if json.loads((folder / "graph.json").read_text(encoding="utf-8")) != build_graph():
        raise ValueError("Reference graph does not match the catalogue")
    return {"mode": "matched_reference_export", "catalogue_sha256": expected,
            "reference_sha256": digest(folder / "graph.json"), "bridges_reported": summary["snapshot"]["bridges"]}


def csv_file(path, rows):
    fields = dict.fromkeys(key for row in rows for key in row)
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fields))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: "'" + v if isinstance(v, str) and v.startswith(("=", "+", "-", "@")) else v for k, v in row.items()})


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def summarize(results):
    rows = []
    for phase, baseline in (("P27", "position"), ("P28", "length")):
        for direction, arms in results.items():
            full = arms["full"][phase]
            small = [arms[key][phase]["combined"] for key in align.ARMS if key != "full"]
            rows.append({"phase": phase, "direction": direction, "n": full["n"], "control": baseline,
                         "control_top1": full[baseline], "random": full["random"], "shuffled": full["shuffled"],
                         "selected_mean": fmean(small), "lexicon_only": full["lexicon"], "full": full["combined"],
                         "gain_pp": 100*(full["combined"]-full[baseline]),
                         "full_minus_selected_pp": 100*(full["combined"]-fmean(small))})
    return rows


def name_diagnostic(dataset, predictions):
    """Post-hoc audit only. These strings play no role in fitting or ranking."""
    form = "Ptlwmyꜣs"
    a, b = dataset.texts["D"], dataset.texts["G"]
    total = sum(dataset.forms["D"][i] == form for s in a.keys() & b.keys() for i in a[s])
    rows = []
    for row in predictions:
        if row["arm"] != "full" or row["direction"] != "DG":
            continue
        s, pos = row["section"], row["index"]
        if dataset.forms["D"][a[s][pos]] == form:
            rows.append({field: row.get(field) for field in ("section", "index", "position", "combined", "predicted_form")})
    return {"source": form, "total": total, "scorable": len(rows), "rows": rows,
            "correct": sum(r["combined"] for r in rows), "control": sum(r["position"] for r in rows)}


def execute(output, keys=None, archive=None, tei=None):
    reference = check_keys(keys)
    output = Path(output)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    print("Verifying the 47 Ugarit sections and Berlin TEI edition", flush=True)
    raw, primary, inclusive = corpus.load(archive)
    (output / "ugarit.zip").write_bytes(raw)
    xml = signs.load(tei)
    (output / "berlin.xml").write_bytes(xml)
    print("P27 and P28 · Learning from paired sections with the word links hidden", flush=True)
    results, predictions = align.run(primary)
    table = summarize(results)
    for phase, rows in predictions.items():
        csv_file(output / (phase + "-predictions.csv"), rows)
    csv_file(output / "summary.csv", table)
    print("P27 · Checking repeated signs against the hidden cartouche boundaries", flush=True)
    patterns = signs.run(xml, raw, primary)
    print("P29 · Comparing the multilingual witnesses by context", flush=True)
    metadata = context.run()
    csv_file(output / "P29-context.csv", [{k: v for k, v in row.items() if k != "without_same_series"}
                                          for row in metadata["results"]])
    print("P30 · Removing script names, shared spellings and ordering", flush=True)
    variants = {"primary": primary.texts, "brackets_included": inclusive.texts, "dot_joined": corpus.joined_texts(raw)}
    recovery = {name: blind.run(texts) for name, texts in variants.items()}
    graphs = {name: structure.run(texts) for name, texts in variants.items()}
    data = {"status": "COMPLETED_DEVELOPMENT", "reference": reference, "training_release_created": False,
            "reserved_test_evaluated": False, "streams": corpus.STREAMS,
            "inputs": {"revision": corpus.REVISION, "archive": corpus.URL, "archive_sha256": digest(output/"ugarit.zip"),
                       "xml_sha256": corpus.XML_SHA256, "tei": signs.URL, "tei_sha256": signs.SHA256},
            "corpus": primary.audit, "inclusive": inclusive.audit, "comparisons": table,
            "name_example": name_diagnostic(primary, predictions["P27"]),
            "alignment": results, "overlap_graphs": graphs, "signs": patterns, "P29": metadata, "P30": recovery}
    save(output / "summary.json", data)
    return data
