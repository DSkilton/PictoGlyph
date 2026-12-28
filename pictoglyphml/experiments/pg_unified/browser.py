"""Build a local PictoGlyph browser from a verified P115 fit and optional visual studies."""
import argparse
import base64
import json
import os
from pathlib import Path
import tempfile

import torch

from . import engine, handwriting, vision, workflow
from ..pg_extended_research.common import json_write, sha

HERE = Path(__file__).parent


def exemplars(train, tokens):
    result = {}
    for key, (pixels, y) in train.items():
        result[key] = {}
        for i, label in enumerate(tokens[key]):
            images = pixels[y == i][:2]
            result[key][label] = [base64.b64encode(row.tobytes()).decode("ascii") for row in images]
    return result


def render(page, panels):
    if page.count("<!--VISION-->") != 1:
        raise ValueError("Unexpected sequence browser")
    text = json.dumps(panels, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    safe = text.replace("&", r"\u0026").replace("<", r"\u003c").replace(">", r"\u003e")
    scripts = [f"const vision={safe};"] + [(HERE / name).read_text(encoding="utf-8") for name in ("route.js", "image_ui.js")]
    return page.replace("<!--VISION-->", "".join(f"<script>{code}</script>" for code in scripts))


def build(output, destination, archive, fonts):
    if not (archive or fonts):
        raise ValueError("Specify --handwriting or --fonts or both")
    plan = workflow.load_plan(output)
    if not workflow.completed(output):
        raise ValueError("Wait for a verified sequence fit")
    if destination.exists() or destination.is_symlink() or destination.parent != output.parent or destination == output:
        raise ValueError("Use a fresh folder beside your study")
    if plan["environment"]["code"] != workflow.environment()["code"]:
        raise ValueError("Restore the code used for the original fit")
    result = output / "result"
    panels, sources = {}, {}
    torch.set_num_threads(2)
    for name, selected in (("handwriting", archive), ("rendered", fonts)):
        if not selected:
            continue
        print(f"Local CPU · {name}", flush=True)
        if name == "handwriting":
            splits, info = handwriting.load(archive)
        else:
            splits, info = vision.rendered(engine._load(result / "model.pt"), fonts)
        panel = vision.experiment(splits, info, epochs=40 if name == "handwriting" else 14)
        panel["references"] = exemplars(splits["train"], info["tokens"])
        panels[name] = panel
        sources[name] = dict(source=info, **{k: panel[k] for k in ("seed", "epochs", "weight", "threshold", "metrics")})
    if not workflow.completed(output):
        raise ValueError("Check the original fit")
    page = render((result / "explorer.html").read_text(encoding="utf-8"), panels)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp)
        (stage / "index.html").write_text(page, encoding="utf-8")
        json_write(stage / "vision.json", dict(experiments=sources, plan=sha(output / "plan.json"),
                                               browser=sha(stage / "index.html"), reserved_test_evaluated=False))
        stage.rename(destination)
    print(f"Interactive browser · {destination / 'index.html'}", flush=True)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("output", "destination", "handwriting", "fonts"):
        parser.add_argument("--" + key, type=Path, required=key in {"output", "destination"})
    args = parser.parse_args()
    if args.output.is_symlink() or args.destination.is_symlink():
        parser.error("Use real directories")
    build(args.output.resolve(), args.destination.resolve(), args.handwriting, args.fonts)


if __name__ == "__main__":
    main()
