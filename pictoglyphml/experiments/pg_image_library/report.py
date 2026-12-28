"""Export a private, self-contained visual reader and paired comparison tables."""
import base64
import hashlib
import json
from pathlib import Path

import numpy as np

from ..pg_extended_research.common import csv_write, json_write

HERE = Path(__file__).resolve().parent


def _read(folder, name):
    return json.loads((folder / (name + ".json")).read_bytes())


def provenance(splits, info, stage):
    samples, panel = [], hashlib.sha256()
    with (stage / "gallery.jsonl").open("x", encoding="utf-8") as stream:
        for key, tokens in info["tokens"].items():
            tiles, labels = splits["train"][key]
            refs = [[] for _ in tokens]
            for row, tile, label in zip(info["records"]["train"][key], tiles, labels, strict=True):
                stream.write(json.dumps(dict(row, route=key, token=tokens[label]), ensure_ascii=False) + "\n")
                if len(refs[label]) < 2:
                    refs[label].append(base64.b64encode(tile.tobytes()).decode("ascii"))
            samples.extend(refs)
            for part in ("calibration", "validation"):
                x, y = splits[part][key]
                panel.update(json.dumps([part, key, tokens], ensure_ascii=False).encode())
                panel.update(x.tobytes())
                panel.update(y.tobytes())
                for row in info["records"][part][key]:
                    panel.update(json.dumps(row, sort_keys=True).encode())
    json_write(stage / "samples.json", samples)
    data = {k: v for k, v in info.items() if k != "records"}
    json_write(stage / "sources.json", dict(data, panel_sha256=panel.hexdigest()))


def predict(stage, image, script, method="chosen"):
    from . import model
    from .additional import _grey, _tile
    if image.stat().st_size > 8 * 1024**2:
        raise ValueError("Choose a single sign up to 8 MiB")
    tile = _tile(_grey(image.read_bytes()))
    if tile is None:
        raise ValueError("No visible ink")
    graph = _read(stage, "graph")
    use_residual = method in ("residual", "resnet18")
    reader = "known" if script else ("chosen" if use_residual else method)
    result = model.predict(stage, tile[None], method=reader, script=script)[0]
    if use_residual:
        from . import residual
        scores = residual.infer(stage, tile[None], resnet18=method == "resnet18")[0]
        result["candidates"] = [dict(script=graph["nodes"][i]["alphabet"], token=graph["nodes"][i]["token"], score=float(scores[i]))
                                for i in np.argsort(-scores, kind="stable")[:5]]
        result["note"] = "Residual scores are uncalibrated. Neighbours and router votes use the original shared encoder."
    result["method"] = method if not script else reader
    for candidate in result["candidates"]:
        candidate["reference"] = graph["scripts"].get(candidate["script"])
    wanted = {(n["script"], n["index"]): n for n in result["neighbours"]}
    counts = {}
    with (stage / "gallery.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            item = json.loads(line)
            key = item["route"]
            i = counts.get(key, 0)
            counts[key] = i + 1
            if match := wanted.pop((key, i), None):
                if match["token"] != item["token"]:
                    raise ValueError("Gallery identity mismatch")
                match["source"] = item
            if not wanted:
                break
    if wanted:
        raise ValueError("Incomplete gallery")
    result["scope"] = "Closed-set candidates. The graph supplies reference context only."
    return result


def build(output, stage, plan):
    from . import portable
    fits, rows, alphabet_rows = {}, [], []
    for a in ("selected", "full"):
        src = output / a
        m, sources = _read(src,"metrics"), _read(src,"sources")
        residual = _read(src, "residual")
        m["metrics"]["residual"] = residual
        m["methods"].insert(2, "residual")
        if plan.get("resnet18"):
            m["metrics"]["resnet18"] = _read(src, "resnet18")
            m["methods"].insert(3, "resnet18")
        m["context"] = _read(src,"context")
        m["panel_sha256"] = sources["panel_sha256"]
        fits[a] = m
        for key, value in m["metrics"].items():
            rows.append(dict(arm=a, method=key, baseline="scratch", **{k:v for k,v in value.items() if k != "by_script"}))
            for script, stats in value["by_script"].items():
                alphabet_rows.append(dict(arm=a, method=key, script=script, train=sources["counts"]["train"][script], **stats))
        for name, value in m["context"].items():
            delta = 100 * (value["fixed"] - value["broken"]) / value["n"] if value["n"] else None
            rows.append(dict(arm=a, method="P123_" + name, baseline=m["chosen"], gain_pp=delta, **value))
    if fits["selected"]["panel_sha256"] != fits["full"]["panel_sha256"]:
        raise ValueError("Selected and full must share all held-out examples and labels")
    csv_write(stage / "summary.csv", rows, "arm method baseline n top1 top3 equal_script_top1 fixed broken gain_pp".split())
    csv_write(stage / "alphabets.csv", alphabet_rows, "arm method script train n top1 top3 fixed broken gain_pp".split())
    summary = dict(arms=fits, device=plan["device"], skipped=plan["sources"]["skipped"], reserved_test_evaluated=False)
    json_write(stage / "summary.json", summary)
    live = portable.export(src)
    if live["order"] != fits["full"]["order"] or live["tokens"] != fits["full"]["tokens"]:
        raise ValueError("Residual and shared alphabets disagree")
    payload = dict(fits=fits, device=plan["device"], skipped=list(summary["skipped"]), credit=sources["credit"],
                   residual=live, sequence=_read(output / "sequence", "summary")["rows"] if plan.get("sequence") else [],
                   duplicates=sources["duplicate_tiles_removed"], **{k:_read(src, k) for k in ("model","graph","examples","samples")})
    data = json.dumps(payload, ensure_ascii=True, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    page = (HERE / "reader.html").read_text()
    for key in ("reader.css", "model.js", "residual.js", "reader.js"):
        page = page.replace("@@" + key + "@@", (HERE / key).read_text())
    (stage / "index.html").write_text(page.replace("@@data@@", data), encoding="utf8")
