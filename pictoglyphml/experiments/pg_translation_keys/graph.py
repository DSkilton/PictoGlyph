"""Compile source-backed reference data. A version keeps script and language paired."""

import json
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlparse


CATALOGUE = Path(__file__).with_name("catalogue.json")
NOTE = ("Reference evidence only. A shared text, script or language does not establish "
        "a sign translation, a common origin or permission to train.")


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate field or ID: {key}")
        result[key] = value
    return result


def load_catalogue():
    return json.loads(CATALOGUE.read_text(encoding="utf-8"), object_pairs_hook=_unique)


def build_graph(catalogue=None):
    data = load_catalogue() if catalogue is None else catalogue
    sources = data["sources"]
    nodes, edges = {}, {}
    attestations = defaultdict(set)

    def node(node_type, code, label, **details):
        key = f"{node_type}:{code}"
        if key in nodes or not label.strip():
            raise ValueError(f"Duplicate or empty node: {key}")
        nodes[key] = dict(id="pgkeys:" + key, type=node_type, label=label,
                          details=dict(details, training_approved=False, scope="reference"))
        return key

    def connect(a, relation, b, refs):
        key = (a, relation, b)
        if a not in nodes or b not in nodes or a == b or key in edges:
            raise ValueError(f"Invalid or duplicate relation: {key}")
        if not refs or set(refs) - sources.keys():
            raise ValueError(f"Missing evidence for {key}")
        urls = [sources[r]["url"] for r in sorted(set(refs))]
        edges[key] = dict(source=nodes[a]["id"], type=relation, target=nodes[b]["id"],
                          evidence=" | ".join(urls), status="reference", training_approved=False)

    def cite(key, refs):
        if not refs:
            raise ValueError(f"No sources for {key}")
        for ref in refs:
            connect(key, "documented_by", "source:" + ref, [ref])

    for code, source in sources.items():
        url = urlparse(source["url"])
        if url.scheme != "https" or not url.hostname:
            raise ValueError(f"Invalid source link: {code}")
        node("source", code, **source)

    for code, script in data["scripts"].items():
        key = node("script", code, **script, language_status="unassigned" if code == "indus" else "attested")
        cite(key, script["sources"])
    for code, label in data["languages"].items():
        node("language", code, label)

    for item in data["artefacts"]:
        parallel = item["category"] == "translation_key"
        if not parallel and item["category"] != "comparison":
            raise ValueError("Unknown evidence category")
        versions, refs = item["versions"], item["sources"]
        languages = {v["language"] for v in versions}
        if len(languages) < 2 or not languages <= data["languages"].keys():
            raise ValueError(f"Expected at least two documented languages for {item['id']}")
        key_type = "BILINGUAL_TEXT" if len(languages) == 2 else "MULTILINGUAL_TEXT"
        details = {k: v for k, v in item.items() if k not in {"id", "label", "versions"}}
        artefact = node("artefact", item["id"], item["label"], **details, catalogue_id=item["id"],
                        translation_key_type=key_type if parallel else None, sign_alignment="unreviewed")
        cite(artefact, refs)
        for order, version in enumerate(versions, 1):
            roles = {"version", "summary"} if parallel else {"related", "co_attested"}
            if version["role"] not in roles or version["script"] == "indus":
                raise ValueError(f"Invalid version role or unassigned script on {artefact}")
            key = node("version", f"{item['id']}:{order}", version["label"], order=order, role=version["role"])
            script, language = "script:" + version["script"], "language:" + version["language"]
            connect(artefact, "has_version" if parallel else "has_text", key, refs)
            connect(key, "written_in", script, refs)
            connect(key, "in_language", language, refs)
            attestations[(script, language)].update(refs)
        for code in sorted(languages):
            connect(artefact, "attests_language", "language:" + code, refs)
        for code in sorted({v["script"] for v in versions}):
            connect(artefact, "uses_script", "script:" + code, refs)

    for link in data["relations"]:
        a, rel, b = link["from"], link["relation"], link["to"]
        if rel == "writes":
            if a == "script:indus" or not a.startswith("script:") or not b.startswith("language:"):
                raise ValueError(f"Invalid language assignment on {a}")
            attestations[(a, b)].add(link["source"])
        else:
            connect(a, rel, b, [link["source"]])
    for (script, language), refs in sorted(attestations.items()):
        connect(script, "writes", language, refs)
    return {"title": "PictoGlyph · Translation keys", "note": NOTE,
            "nodes": list(nodes.values()), "edges": list(edges.values())}
