"""Package anonymous weights and sparse development counts for local offline inference."""
import json
from pathlib import Path

import numpy as np

from .features import FIELDS
from .report import NAMES

HERE = Path(__file__).resolve().parent


def _net(state):
    return dict(weight=state["context.0.weight"].tolist(), bias=state["context.0.bias"].tolist(),
                output=state["context.2.weight"].flatten().tolist())


def _sparse(memory):
    counts, ids = memory["counts"].numpy(), memory["ids"]
    entries = []
    values = {field: [] for field in FIELDS}
    for key, index in ids.items():
        if key == "all":
            continue
        if key[0] in values:
            values[key[0]].append(key[1])
        row = counts[index]
        active = np.flatnonzero(row)
        entries.append([key, int(row.sum()), np.stack([active, row[active]], axis=1).flatten().tolist()])
    return dict(tokens=list(memory["vocab"]), frequency=counts[ids["all"]].tolist(),
                fields={k: sorted(v) for k, v in values.items()}, entries=entries)


def pack(bundle, summary, manifest):
    credits = [str(info["credit"]) for info in manifest["corpora"].values() if info and info.get("credit")]
    data = dict(shared=_net(bundle["shared"]), specialists={k: _net(v) for k, v in bundle["specialists"].items()},
                device=summary["device"], streams={}, credits=sorted(set(credits)))
    for name, table in bundle["memories"].items():
        examples = {q["task"]: dict(left=q["left"], right=q["right"]) for q in summary["examples"] if q["corpus"] == name}
        for context in examples.values():
            if not all(x in table["vocab"] for x in context["left"] + context["right"]):
                raise ValueError(f"No fully observed browser example in {name}")
        script, unit = bundle["scripts"][name]
        data["streams"][name] = dict(_sparse(table), label=NAMES[name], script=script, unit=unit,
                                     gates=bundle["gates"][name], examples=examples)
    return data


def render(bundle, summary, manifest):
    data = json.dumps(pack(bundle, summary, manifest), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    model = data.replace("&", r"\u0026").replace("<", r"\u003c").replace(">", r"\u003e")
    html = (HERE / "explorer.html").read_text(encoding="utf-8")
    predict = (HERE / "predict.js").read_text(encoding="utf-8")
    if html.count("<!--MODEL-->") != 1 or html.count("<!--PREDICT-->") != 1:
        raise ValueError("Invalid model browser template")
    return html.replace("<!--PREDICT-->", f"<script>{predict}</script>").replace(
        "<!--MODEL-->", f"<script>const model={model};</script>")
