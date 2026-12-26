"""Turn the saved word rankings and additive image scores into private, offline examples."""
import json
from html import escape

import numpy as np


def _table(headers, rows):
    header = "".join(f"<th>{escape(title)}</th>" for title in headers)
    values = ["<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in row) + "</tr>" for row in rows]
    return f"<div><table><thead><tr>{header}</tr></thead><tbody>{''.join(values)}</tbody></table></div>"


def _words(path):
    records = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    yield "<h2>Which word did the model choose?</h2>"
    yield ("<p>Each model receives the matching passage. The proposed word and gloss are for scoring only. "
           "Numbers in brackets give zero-based positions. Tied options share credit. An empty choice means abstention.</p>")
    for direction, title in (("DG", "Demotic Egyptian to Ancient Greek"), ("GD", "Ancient Greek to Demotic Egyptian")):
        rows = {}
        for r in records:
            if r["direction"] != direction:
                continue
            key = (r["id"], r["label"], r["query"], r["expected"], r["g_offset"] if direction == "DG" else r["d_index"])
            rows.setdefault(key, {})[r["method"]] = r
        yield f"<h3>{title}</h3>"
        if not rows:
            yield "<p>No probes available.</p>"
            continue
        def choice(record):
            return " / ".join(f"{w} [{i}]" for i, w in record["predictions"]) or "—"
        body = [[key, label, query, f"{target} [{offset}]", choice(r["position"]), choice(r["linked"]),
                 choice(r["subword"]), choice(r["subword_position"]), f"{r['subword_position']['top1']:.2f}"]
                for (key, label, query, target, offset), r in rows.items()]
        yield _table(["Passage", "Gloss", "Input", "Proposed", "Position", "Word links", "Subword",
                      "Subword + position", "Combined credit"], body)


def _examples(archive, metadata):
    names = archive["classes"]
    target = archive["targets"]
    truth = archive["truth"]
    winners = archive["combined"]
    image = archive["image"][:, 0]
    base = archive["image_neighbours"][:, 0] if "image_neighbours" in archive else image
    with_meta, no_meta = winners[:, 0] == truth, base == truth
    parts = metadata["contribution_order"]
    votes = np.stack([archive[k] for k in parts], axis=-1)
    totals = archive["total_logit"]
    if not np.allclose(votes.sum(-1), totals, rtol=1e-5, atol=1e-4):
        raise ValueError("P33 feature votes do not reproduce combined scores")
    ids = archive["ids"]
    vocabulary = metadata["metadata_vocabulary"]
    fields = archive["catalogue_ids"]
    adjacent = archive["adjacent"]
    controls = "image and visible neighbours" if len(adjacent) else "image"
    yield (f"<p>Adding catalogue metadata to {controls} fixed <b>{(with_meta & ~no_meta).sum():,}</b> "
           f"and broke <b>{(~with_meta & no_meta).sum():,}</b> of {len(truth):,} predictions. "
           "Each section shows at most the first five qualifying cases in evaluation order.</p>")
    for title, mask in (("Metadata corrected the answer", with_meta & ~no_meta),
                        ("Metadata changed a correct answer", ~with_meta & no_meta),
                        ("The model still missed", ~with_meta & ~no_meta)):
        yield f"<h3>{title} · {mask.sum():,}</h3>"
        for i in np.flatnonzero(mask)[:5]:
            context = ", ".join(f"{vocabulary[j][0]} = {vocabulary[j][1]}" for j in fields[i] if j)
            neighbours = " · ".join(adjacent[i]) if len(adjacent) else "unknown order"
            summary = f"{ids[i]} · image {names[image[i]]} · before metadata {names[base[i]]} · combined {names[winners[i, 0]]} · reference {target[i]}"
            body = [[names[c], *(f"{v:+.3f}" for v in votes[i, j]), f"{totals[i, j]:+.3f}"] for j, c in enumerate(winners[i])]
            headers = [k.removesuffix("_vote").replace("_", " ") for k in parts]
            yield (f"<details><summary>{escape(summary)}</summary><p>Neighbours · {escape(neighbours)}<br>"
                   f"Known fields · {escape(context or 'none')}</p>{_table(['Candidate', *headers, 'Total'], body)}</details>")


def write(stage, phase, arm):
    if phase not in ("P32", "P33"):
        return
    doc = ["""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>PictoGlyph · Evidence</title><style>
body{font:16px/1.55 system-ui;color:#17374a;margin:2rem auto;padding:0 1rem;max-width:76rem;background:#f6f8fa}
h2{margin-top:2rem;border-top:2px solid #187368;padding-top:1rem}a,summary{color:#08635a}
div{overflow:auto}table{border-collapse:collapse;background:white;width:100%;font-variant-numeric:tabular-nums}
td,th{font-size:.93rem;text-align:left;white-space:nowrap;padding:.55rem;border-bottom:1px solid #d1e2e3}
th{background:#dcebec}details{padding:.6rem;background:white;margin:.35rem 0}summary{cursor:pointer}
</style><main><a href="../index.html">Back to comparisons</a>""", f"<h1>{escape(phase)} · {escape(arm)}</h1>"]
    if phase == "P32":
        doc.extend(_words(stage / "word-probes.jsonl"))
    else:
        doc.append("<p>Scores are additive logits, rounded for display. Larger totals rank higher. A zero vote may reflect "
                   "missing or unseen evidence. These contributions describe this model’s decision, without establishing causation.</p>")
        for path in sorted(stage.glob("*.npz")):
            doc.append(f"<h2>{escape(path.stem)}</h2>")
            with np.load(path, allow_pickle=False) as archive:
                doc.extend(_examples(archive, json.loads(path.with_suffix(".json").read_text())))
    (stage / "evidence.html").write_text("\n".join(doc) + "</main></html>", encoding="utf8")
