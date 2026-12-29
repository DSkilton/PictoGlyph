"""Publish verified development scores, paired contrasts and reusable checkpoint locations."""
from collections import defaultdict
from html import escape
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from ..pg_extended_research.common import csv_write, json_write, sha
from ..pg_full_library.report import CSS

JOB = "job arm recipe seed passes".split()
SUMMARY = JOB + "phase dataset method n top1 top3 equal_script_top1 control_top1 gain_pp oracle chosen fixed broken unseen coverage links_used context_status".split()
MODELS = JOB + "chosen path sha256 reused reader_reused epochs exposures n_train reader_path reader_sha256".split()
PAIRS = "comparison arm seed job control_job phase dataset method n top1 control_top1 gain_pp top3_gain_pp equal_script_gain_pp".split()
ORACLES = {"known", "oracle"}


def _pct(value):
    return "—" if value is None else f"{value:.2%}"


def _gain(value):
    tone = "up" if value > 0 else "down" if value < 0 else ""
    return f'<b class="{tone}">{value:+.3f} pp</b>'


def _table(headers, body):
    headings = "".join(f'<th scope="col">{title}</th>' for title in headers)
    rows = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in body)
    if not rows:
        return "<p>Awaiting verified results.</p>"
    return f'<div class="scroll"><table><thead><tr>{headings}</tr></thead><tbody>{rows}</tbody></table></div>'


def _collect(output, plan, results):
    summary, models = [], []
    for name, job in plan["jobs"].items():
        if name not in results:
            continue
        result = results[name]
        context = dict(job=name, **{k: job[k] for k in JOB[1:]})
        chosen = result.get("calibration", {}).get("chosen", "")
        if result.get("reserved_test_evaluated") or chosen in ORACLES:
            raise ValueError("Expected development results and a deployable calibration choice")
        sequence = job["recipe"] == "sequence"
        reader = output / name / ("sequence.pt" if sequence else "vision.pt")
        if sequence:
            source = Path(plan["previous"]) / "sequence/model.pt" if plan.get("previous") else ""
            fit = dict(path=source, sha256=result["p123_sha256"], reused=True)
        else:
            fit = dict(result["fit"])
            fit["path"] = Path(fit["path"]) / "model.pt"
        models.append(dict(context, **fit, chosen=chosen, reader_path=reader, reader_reused=result.get("reader_reused"),
                           reader_sha256=result.get("reader_sha256") or sha(reader)))
        for row in result["rows"]:
            if row["n"] <= 0 or not 0 <= row["top1"] <= 1:
                raise ValueError("Invalid validation score")
            for k in ("top3", "equal_script_top1", "control_top1"):
                if row.get(k) is not None and not 0 <= row[k] <= 1:
                    raise ValueError(f"Invalid {k}")
            control = row.get("control_top1")
            gain = None if control is None else 100 * (row["top1"] - control)
            summary.append(dict(context, **row, oracle=int(row["method"] in ORACLES), chosen=chosen, gain_pp=gain,
                                context_status=result.get("context_status")))
    return summary, models


def _pairs(summary):
    by_arm = {}
    for row in summary:
        if row["dataset"] != "images" or row["oracle"]:
            continue
        key = row["arm"], row["recipe"], row["seed"], row["phase"], row["method"]
        if key in by_arm:
            raise ValueError("Duplicate comparison arm")
        by_arm[key] = row
    for (arm, recipe, seed, phase, method), row in by_arm.items():
        controls = []
        if recipe == "library":
            controls.extend((arm, k, "library_vs_" + k) for k in ("labels", "matched"))
        if recipe in ("legacy", "deep") and seed == 119:
            controls.append((arm, "library", recipe + "_vs_library"))
        if arm == "full" and recipe in ("labels", "library"):
            controls.append(("selected", recipe, recipe + "_full_vs_selected"))
        for other, base, comparison in controls:
            control = by_arm.get((other, base, seed, phase, method))
            if not control:
                continue
            if row["n"] != control["n"]:
                raise ValueError("Unpaired validation panels")
            def difference(k):
                if row.get(k) is not None and control.get(k) is not None:
                    return 100 * (row[k] - control[k])
            yield dict(comparison=comparison, arm=arm, seed=seed, job=row["job"], control_job=control["job"],
                       phase=phase, dataset="images", method=method, n=row["n"], top1=row["top1"],
                       control_top1=control["top1"], gain_pp=difference("top1"), top3_gain_pp=difference("top3"),
                       equal_script_gain_pp=difference("equal_script_top1"))


def _contrasts(pairs):
    groups = defaultdict(list)
    for row in pairs:
        if row["phase"] in ("P133", "P139"):
            groups[row["comparison"], row["arm"], row["method"]].append(row)
    records = []
    for (comparison, arm, method), items in groups.items():
        deltas = [r["gain_pp"] for r in items]
        records.append([comparison.replace("_", " "), arm, method, len(items),
                        _pct(mean(r["control_top1"] for r in items)), _pct(mean(r["top1"] for r in items)),
                        _gain(mean(deltas)), f"{sum(x > 0 for x in deltas)} / {len(items)}"])
    return _table(["Comparison", "Arm", "Reader", "Seeds", "Control", "Top 1", "Mean change", "Wins"], records)


def _images(rows):
    readers, detail = [], defaultdict(list)
    for r in rows:
        if r["phase"] == "P138" or r["oracle"]:
            continue
        score = [f'{r["n"]:,}', _pct(r["top1"]), _pct(r.get("top3")), _pct(r.get("equal_script_top1"))]
        if r["phase"] == "P139" and r["dataset"] == "images":
            readers.append([escape(r["job"]), escape(r["chosen"]), *score, r.get("fixed", "—"), r.get("broken", "—"),
                            escape(r["context_status"] or "—")])
        detail[r["job"]].append([escape(r["phase"]), escape(r["dataset"]), escape(r["method"]), *score,
                                 _pct(r.get("coverage"))])
    main = _table(["Job", "Chosen method", "Images", "Top 1", "Top 3", "Equal alphabet", "Fixed", "Broken", "P137"], readers)
    headers = ["Stage", "Panel", "Method", "Cases", "Top 1", "Top 3", "Equal alphabet", "Coverage"]
    if not detail:
        return main
    pages = "".join(f"<details><summary>{escape(job)}</summary>{_table(headers, body)}</details>"
                    for job, body in detail.items())
    return main + f"<details><summary>Explore routing, retrieval and ordered crops by job</summary>{pages}</details>"


def _gaps(rows, results):
    body = []
    for r in rows:
        if r["phase"] == "P138" and r["dataset"].endswith("/all") and not r["oracle"]:
            body.append([escape(r["dataset"].split("/")[0]), escape(r["method"]), f'{r["n"]:,}', _pct(r["top1"]),
                         _pct(r.get("top3")), _pct(r.get("equal_script_top1")),
                         _gain(r["gain_pp"]) if r["gain_pp"] is not None else "—"])
    pooled = _table(["Arm", "Method", "Gaps", "Top 1", "Top 3", "Equal stream", "vs control"], body)
    intervals = [[escape(arm), escape(key.replace("_", " ")), f"{lo:+.3f} to {hi:+.3f} pp"]
                 for arm, stats in results.get("P138", {}).get("intervals_pp", {}).items()
                 for key, (lo, hi) in stats["all"].items()]
    return pooled + (_table(["Arm", "Contrast", "95% parent bootstrap interval"], intervals) if intervals else "")


def _alphabet_changes(results, pairs):
    indexes = {name: {(r["dataset"], r["method"]): r for r in result.get("alphabets", [])}
               for name, result in results.items()}
    for pair in pairs:
        if pair["method"] not in {"backbone", "chosen"}:
            continue
        main, base = pair["job"], pair["control_job"]
        def method(job):
            return results[job]["calibration"]["chosen"] if pair["method"] == "chosen" else "shared"
        m1, m2 = method(main), method(base)
        for (script, reader), row in indexes[main].items():
            if reader != m1:
                continue
            control = indexes[base][script, m2]
            if row["n"] != control["n"]:
                raise ValueError("Different per-alphabet validation panels")
            yield dict(pair, dataset=script, n=row["n"], top1=row["top1"], control_top1=control["top1"],
                       gain_pp=100 * (row["top1"] - control["top1"]),
                       top3_gain_pp=100 * (row["top3"] - control["top3"]), equal_script_gain_pp=None)


def _alphabet_table(changes):
    groups = defaultdict(list)
    for row in changes:
        if row["arm"] == "full" and row["method"] == "backbone" and row["comparison"] == "library_vs_matched":
            groups[row["dataset"]].append(row)
    rows = []
    for name, group in groups.items():
        delta = mean(r["gain_pp"] for r in group)
        rows.append((delta, [escape(name), f"{group[0]['n']:,}", _pct(mean(r["control_top1"] for r in group)),
                            _pct(mean(r["top1"] for r in group)), _gain(delta),
                            f"{sum(r['gain_pp'] > 0 for r in group)} / {len(group)}"]))
    return _table(["Alphabet", "Images", "Repeated crops", "Library", "Mean change", "Wins"],
                  [row for _, row in sorted(rows, reverse=True)])


def _page(audit, results, status, rows, pairs, changes):
    stats = [(audit["source_total"], "Original tiles"), (audit["removed"], "Removed"),
             (audit["added"], "Added"), (audit["total"], "P132 full pool per pass")]
    cards = "".join(f"<div><b>{n:,}</b>{text}</div>" for n, text in stats)
    pending = ", ".join(map(escape, status["pending"]))
    awaiting = f"<p>Pending · {pending}</p>" if pending else ""
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>PictoGlyph · ResNet and context</title><style>{CSS}
progress{{width:100%;accent-color:var(--green);height:10px}}details p{{overflow-wrap:anywhere}}
</style></head><body><main>
<header><div class="brand">PictoGlyph</div><nav><a href="summary.csv">All scores</a>
<a href="paired-gains.csv">Paired gains</a><a href="models.csv">Model files</a></nav></header>
<div class="tag">P132–P139 · Development</div><h1>Reading images and filling gaps</h1>
<p>{status["completed"]} of {status["planned"]} jobs verified</p>
<progress aria-label="Verified jobs" max="{status["planned"]}" value="{status["completed"]}"></progress>
{awaiting}<div class="stats">{cards}</div>
<section><h2>What changed with training?</h2>
<p>Labels uses supervision alone. Library adds a pass over the image pool. Matched repeats training crops for the same
number of exposures. Deep runs four passes. Legacy replays the earlier P128 model.</p>
<p>Gains subtract the second condition from the first within each seed. Wins count positive changes.
The table updates as pairs finish. The CSV breaks each comparison down by seed and method.</p>{_contrasts(pairs)}</section>
<section><h2>Which alphabets benefited?</h2>
<p>Full ResNet-18 with one library pass compared with an equal number of repeated labelled crops.
Wins count seeds with higher accuracy.</p>
<details><summary>Compare individual alphabets</summary>{_alphabet_table(changes)}</details>
<a href="alphabet-gains.csv">Per-seed changes for all paired runs</a></section>
<section><h2>Which reader did calibration choose?</h2>
<p>Each choice was fixed before validation. Fixed and broken compare the chosen reader with its shared classifier.
Equal alphabet gives each alphabet one vote. The known-alphabet oracle appears only in the CSV.
P137 checks whether preceding crops help where genuine reading order survives.</p>{_images(rows)}</section>
<section><h2>Can context recover a missing sign?</h2><p>P138 pools gaps across ten streams.
Counts use frequency as a control. GRU uses left counts, BiGRU and the blend use two-sided counts.
Metadata variants use the plain blend. Each stream also has its own scores in the CSV.</p>{_gaps(rows, results)}</section>
<footer>Local development validation · Changes in percentage points · Reserved tests untouched</footer>
</main></body></html>"""


def render(output: Path, plan: dict, results: dict, audit: dict) -> None:
    jobs = plan["jobs"]
    if not jobs or results.keys() - jobs.keys() or audit.get("reserved_test_evaluated"):
        raise ValueError("Expected planned development jobs")
    rows, models = _collect(output, plan, results)
    pairs = list(_pairs(rows))
    changes = list(_alphabet_changes(results, pairs))
    pending = [name for name in jobs if name not in results]
    progress = dict(status="IN_PROGRESS" if pending else "COMPLETED_DEVELOPMENT", planned=len(jobs),
                    completed=len(results), pending=pending, reserved_test_evaluated=False)
    with TemporaryDirectory(dir=output) as temp:
        stage = Path(temp)
        csv_write(stage / "summary.csv", rows, SUMMARY)
        csv_write(stage / "models.csv", models, MODELS)
        csv_write(stage / "paired-gains.csv", pairs, PAIRS)
        csv_write(stage / "alphabet-gains.csv", changes, PAIRS)
        json_write(stage / "progress.json", progress)
        (stage / "index.html").write_text(_page(audit, results, progress, rows, pairs, changes), encoding="utf8")
        for name in ("summary.csv", "models.csv", "paired-gains.csv", "alphabet-gains.csv", "index.html", "progress.json"):
            (stage / name).replace(output / name)
