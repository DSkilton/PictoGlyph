"""Summarise frozen candidates without converting resemblance into a reading."""
import json
from collections import Counter

from ..pg_cumulative import catalogues as cat


def detail(folder, results, phase, arm="full"):
    key = phase + "-" + arm
    filename = phase.lower() + ".json"
    if filename not in results.get(key, {}).get("checksums", {}):
        return {}
    doc = json.loads((folder / key / filename).read_bytes())
    if doc["arm"] != arm or doc["reserved_test_evaluated"] is not False:
        raise ValueError(f"Unexpected scope in {key}")
    return doc


def sign(name, token):
    _, script, _, representation = cat.READERS[name]
    return cat._uid(script, cat._code(token) if representation in {"letter", "encoded sign"} else token)


def label(name):
    return cat.LABELS[cat.READERS[name][1]]


def describe(item):
    if item["kind"] == "pair":
        return " + ".join(item["signs"])
    if item["kind"] == "ordered":
        return (" → " if item["distance"] == 1 else " → … → ").join(item["signs"])
    return item["signs"][0] + " · " + item[item["kind"]]


def catalogue(name, item):
    if name != "linear-a" or item["kind"] != "ordered":
        return None
    labels = cat.aegean.key()
    if all(s in labels for s in item["signs"]):
        return ("-" if item["distance"] == 1 else "-…-").join(labels[s].upper() for s in item["signs"])


def patterns(folder, results, phase):
    def rows(arm):
        doc = detail(folder, results, phase, arm)
        for name, block in doc.get("scripts", {}).items():
            if block["status"] == "COMPLETE":
                for item in block["patterns"]:
                    yield name, item

    def key(name, item):
        return (name, item["kind"], tuple(item["signs"]), item.get("distance"), item.get(item["kind"]))

    nominated = Counter(key(name, item) for arm in cat.sources.ARMS if arm != "full" for name, item in rows(arm))
    for name, item in rows("full"):
        yield name, dict(item, selected_nominations=nominated[key(name, item)])


def proposals(folder, results):
    for phase in ("P113", "P109", "P110"):
        for name, item in patterns(folder, results, phase):
            outcome = "uncertain"
            if phase == "P113":
                if item["survives"]:
                    outcome = "survived challenges"
                elif item["against_evidence"]:
                    outcome = "challenged"
            elif max(item["p_max"], item["validation_p_max"]) <= .05:
                outcome = "above shuffled control"
            edges = [("sign_" + str(i+1), sign(name, s)) for i, s in enumerate(item["signs"])]
            for side in ("training", "validation"):
                edges.extend((side+"_witness", "object-"+cat.fingerprint([group])[:24]) for group in item[side+"_parents"])
            attrs = {k: v for k, v in item.items() if not k.endswith("_parents") and k not in ("sites", "challenge")}
            attrs["pattern_type"] = attrs.pop("kind")
            if hint := catalogue(name, item):
                attrs.update(catalogue=hint, label_source="Linear B catalogue comparison after scoring")
            if "challenge" in item:
                attrs.update({k:v for k,v in item["challenge"].items() if not k.endswith("_parents")})
            yield phase, describe(item), edges, dict(attrs, script=label(name), outcome=outcome)

    for pair in detail(folder, results, "P108").get("pairs", []):
        item = pair.get("top")
        if item:
            edges = [(side+"_sign", sign(pair[side], item[side+"_sign"])) for side in ("left", "right")]
            text = item["left_sign"] + " ↔ " + item["right_sign"]
            yield "P108", text, edges, dict(item, script=[label(pair[s]) for s in ("left", "right")],
                                           outcome="structural comparison only")
    for direction, data in detail(folder, results, "P111").get("directions", {}).items():
        item = data.get("top")
        if item:
            sides = ("source", "target")
            edges = [(side+"_form", item[side+"_uid"]) for side in sides]
            text = " → ".join(item[side+"_form"] for side in sides)
            outcome = {None:"no editorial judgement", 0:"editorial disagreement", 1:"editorial match"}[item["credit"]]
            scripts = [cat.LABELS[{"H":"egyptian-hieroglyphic", "D":"demotic", "G":"greek"}[c]] for c in direction]
            yield "P111", text, edges, dict(item, direction=direction, script=scripts, outcome=outcome)
