"""Independent, development-only replay from the pinned P27–P30 inputs."""

from pathlib import Path
from statistics import fmean

from ..pg_rosetta_research import corpus, signs
from ..pg_rosetta_research.study import csv_file, digest, save
from . import diagnostics, evaluate, model, sources


def comparison(rows, controls):
    results = []
    for direction in ("DG", "GD"):
        main = [r for r in rows if r["direction"] == direction and r["cohort"] == "kom-all"]
        full = {r["method"]: r for r in main if r["arm"] == "full"}
        selected = [r["top1"] for r in main if r["arm"] != "full" and r["method"] == "combined"]
        score = full["combined"]
        length, null = full["length"]["top1"], controls[direction]
        results.append({"direction": direction, "n": score["n"], "chance": score["chance"],
                        "length": length, "shuffled_mean": null["mean_shuffled"], "literal": full["literal"]["top1"],
                        "lexical": full["lexical"]["top1"], "selected_mean": fmean(selected),
                        "full": score["top1"], "gain_pp": 100*(score["top1"]-length),
                        "full_top3": score["top3"], "full_mrr": score["rr"],
                        "linked": full["linked"]["top1"], "linked_top3": full["linked"]["top3"]})
    return results


def run(rosetta, cache, output, offline=False):
    output = Path(output)
    if output.exists() or output.resolve() in {Path(rosetta).resolve(), Path(cache).resolve()}:
        raise FileExistsError(f"Choose a fresh output directory: {output}")
    training, xml = sources.rosetta(rosetta)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    print("CPU · Fitting on Rosetta only and freezing both directions", flush=True)
    frozen = model.freeze(training)
    manifest = {"revision": corpus.REVISION, "xml_sha256": corpus.XML_SHA256, "tei_sha256": signs.SHA256,
                "models": [{"direction": f.direction, "arm": f.arm, "sections": f.train, "shuffles": f.shift,
                            "weights_and_inputs_sha256": f.fingerprint} for f in frozen]}
    save(output/"training.json", manifest)
    print("Verifying Canopus sources and the two Greek witnesses", flush=True)
    clauses, evidence = sources.load(Path(cache), offline)
    common = [c for c in clauses if "tanis" in c.greek]
    if len(common) != 39:
        raise ValueError("Expected 39 paired witness windows")
    arms, details, controls, words = [], [], {}, []
    spec = sources.read_table("probes.csv")
    if len({(s["id"], int(s["d_index"]), int(s["g_offset"])) for s in spec}) != len(spec):
        raise ValueError("Duplicate word probe")
    for f in frozen:
        for cohort in (("kom-all", "kom-common", "tanis-common") if f.arm == "full" else ("kom-all",)):
            rows, predictions, ctrl = evaluate.evaluate(f, clauses, cohort)
            arms.extend(rows)
            details.extend(predictions)
            if ctrl:
                controls[f.direction] = ctrl
                words.extend(evaluate.probes(f, clauses, spec))
    ids = next(f.train for f in frozen if f.arm == "full")
    runs = diagnostics.shared_runs(training, ids, clauses)
    audit = [{**c.evidence, "greek_length": len(c.greek["kom"]), "demotic_length": len(c.demotic),
              "greek_run": runs[c.key]["G"], "demotic_run": runs[c.key]["D"]} for c in clauses]
    summary = comparison(arms, controls)
    stats = {"status": "COMPLETED_DEVELOPMENT", "scope": "provisional local research only",
             "specialist_verified": False, "reserved_test_evaluated": False, "training_release_created": False,
             "device": "cpu", "gpu_queue_used": False, "training_sha256": digest(output/"training.json"),
             "sources": sources.FILES, "greek_metadata": evidence,
             "panels_sha256": {n: digest(sources.BASE/n) for n in ("passages.csv", "probes.csv", "snippets.json")},
             "n_sections": len(ids), "n_matched": len(common),
             "n_identical": sum(c.greek["kom"] == c.greek["tanis"] for c in common),
             "comparison": summary, "controls": controls, "runs": diagnostics.sensitivity(runs, details),
             "signs": diagnostics.sign_check(xml),
             "words": {d: word_summary([w for w in words if w["direction"] == d]) for d in controls}}
    for name, records in (("summary", summary), ("by-arm", arms), ("predictions", details), ("word-probes", words),
                          ("audit", audit), ("phrase-overlap", stats["runs"])):
        csv_file(output/(name+".csv"), records)
    from .report import render
    (output/"index.html").write_text(render(stats, audit, arms, details, words), encoding="utf-8")
    save(output/"summary.json", stats)
    for r in summary:
        print(f'{r["direction"]} · {r["n"]} passages · length {r["length"]:.2%} · selected {r["selected_mean"]:.2%} · '
              f'full {r["full"]:.2%} · top 3 {r["full_top3"]:.2%} · linked {r["linked"]:.2%}')
    print("Provisional local report", output/"index.html")
    return stats


def word_summary(rows):
    return {"n": len(rows), "abstentions": sum(int(r["abstain"]) for r in rows),
            **{m: fmean(r[m] for r in rows) for m in ("position_top1", "lexical_top1", "combined_top1")}}
