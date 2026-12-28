"""Compile local, read-only source snapshots into a single offline document."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re

HERE = Path(__file__).parent
LIMIT = 24 * 1024 * 1024
TITLES = {"P75": "Sign hypotheses", "P83": "Linear A accounts", "P91": "Pattern discovery"}


def encode(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")


def read(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > LIMIT:
        raise ValueError(f"Expected a regular graph file of at most 24 MiB at {path}")
    return json.loads(path.read_bytes())


def validate(data):
    if not isinstance(data, dict) or data.get("reserved_test_evaluated",False) is not False:
        raise ValueError("Use development or reference data")
    if data.get("directed") is not None and type(data["directed"]) is not bool:
        raise ValueError("Invalid edge direction")
    nodes, edges = data.get("nodes"), data.get("edges")
    if not isinstance(nodes, list) or not isinstance(edges, list) or not 1 <= len(nodes) <= 25000 or len(edges) > 80000:
        raise ValueError("Expected 1–25,000 nodes and up to 80,000 links")
    ids = set()
    for n in nodes:
        if not isinstance(n, dict) or any(not isinstance(n.get(k), str) or not n[k].strip() for k in ("id", "label", "type")):
            raise ValueError("Each node needs a string id, label and type")
        if n.get("phase") is not None and not isinstance(n["phase"], str):
            raise ValueError("Invalid study phase")
        if n["id"] in ids:
            raise ValueError("Duplicate node ID")
        ids.add(n["id"])
    for e in edges:
        if not isinstance(e, dict) or e.get("source") not in ids or e.get("target") not in ids:
            raise ValueError("Unlinked endpoint")
        if e.get("directed") is not None and type(e["directed"]) is not bool:
            raise ValueError("Invalid edge direction")
        relation = e.get("relation", e.get("type"))
        if not isinstance(relation, str) or not relation.strip():
            raise ValueError("Invalid relation")
    return data


def _evidence(path, data):
    from ..pg_context_learning.study import read_plan, saved
    from ..pg_hypothesis_research import graph as hypotheses
    from ..pg_accounting_research import graph as accounts

    folder = path.parent
    plan = read_plan(folder)
    if not plan.get("phases"):
        raise ValueError("Study plan has no phases")
    code = plan["phases"][0]
    if not isinstance(code, str) or code not in TITLES or not data.get("plan_sha256"):
        raise ValueError("Unrecognised study plan")
    if code == "P91":
        from ..pg_pattern_research import study, graph as module
    elif code == "P83":
        from ..pg_accounting_research import study
    else:
        from ..pg_hypothesis_research import study
    if code == "P91":
        study.check_plan(plan)
    elif plan["phases"] != list(study.PHASES) or plan["arms"] != list(study.ARMS):
        raise ValueError("Expected the complete paired study design")
    results = saved(folder, plan)
    total = len(plan["phases"]) * len(plan["arms"])
    if len(results) != total:
        raise ValueError(f"Still running or incomplete ({len(results)}/{total})")
    expected = (folder / "plan.sha256").read_text().strip()
    if code != "P91":
        module = accounts if code == "P83" else hypotheses
    graph, _, _ = module.build(folder, results, expected)
    if graph != data:
        raise ValueError("Evidence graph differs from the checksummed study outputs")
    tag = code + (" + " if len(plan["phases"]) == 2 else "–") + plan["phases"][-1]
    device = "CPU" if plan["public_only"] else "GPU"
    name = folder.name if folder.name.startswith("p") else tag
    credits = sorted({v["credit"] for v in plan.get("sources", {}).values() if isinstance(v, dict) and v.get("credit")})
    return dict(data, credit=" · ".join(credits), title=TITLES[code], badge=tag, origin=f"{name} · {device}", category="Research",
                note=f"{total} verified {device} runs, including the three selected samples and full training. "
                     "A shared tablet can support more than one claim. These are exploratory observations.")


def from_file(path, *, checked=False):
    if path.is_symlink():
        raise ValueError("Use a regular file")
    path = path.resolve(strict=True)
    data = read(path)
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object")
    if path.name == "summary.json" and "overlap_graphs" in data:
        from .rosetta import from_summary
        if data.get("reserved_test_evaluated", False) is not False:
            raise ValueError("Expected a development study")
        return [dict(g, category="Rosetta", origin=path.parent.name) for g in from_summary(data)]
    validate(data)
    if path.name == "evidence-graph.json" and (path.parent / "plan.json").exists():
        return [_evidence(path, data)]
    if checked and path.name == "evidence-graph.json":
        raise ValueError("No study plan to verify")
    return [dict(data, title=data.get("title", path.parent.name), category="Local",
                 origin=path.parent.name, badge="JSON", verification="Source supplied separately")]


def reference():
    from ..pg_translation_keys.graph import build_graph, CATALOGUE
    return dict(build_graph(), title="Translation keys", badge="Catalogue", category="Reference", scope="reference_only",
                training_approved=False, catalogue_sha256=sha256(CATALOGUE.read_bytes()).hexdigest(),
                origin="PictoGlyph reference catalogue")


def series(root):
    base = root / "post-submission"
    if base.is_symlink() or not base.is_dir():
        raise ValueError("The research root needs an existing post-submission directory")
    for folder in sorted(base.iterdir(), reverse=True):
        if not folder.is_dir() or folder.is_symlink():
            continue
        if re.match(r"rosetta-\d", folder.name) and (folder / "summary.json").is_file():
            yield folder / "summary.json"
        for directory in (folder, *sorted(folder.glob("*/"))):
            if directory.is_symlink() or not directory.is_dir():
                continue
            for name in ("evidence-graph.json", "graph.json"):
                if (directory / name).is_file():
                    yield directory / name


def unique_graphs(graphs):
    unique, seen = [], set()
    for graph in graphs:
        validate(graph)
        fingerprint = sha256(encode([graph["nodes"], graph["edges"]]).encode()).hexdigest()
        if fingerprint not in seen:
            seen.add(fingerprint)
            unique.append(graph)
    if not unique:
        raise ValueError("No graphs supplied")
    return unique


def build(graphs):
    unique = unique_graphs(graphs)
    shell = (HERE / "index.html").read_text(encoding="utf-8")
    style = (HERE / "style.css").read_text(encoding="utf-8")
    javascript = "\n".join((HERE / f"{name}.js").read_text(encoding="utf-8") for name in ("model", "space", "app"))
    return shell.replace("/*STYLE*/", style).replace("/*APP*/", javascript).replace("/*GRAPHS*/", encode(unique))


def write(output, graphs):
    if output.suffix.lower() != ".html":
        raise ValueError("Choose a new .html file")
    content = build(graphs)
    fd = os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(content)
