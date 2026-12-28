"""Build a display-only evidence graph from verified arms. No graph record is a training example."""
import json

from ..pg_integrated_research.design import fingerprint
from .study import PHASES


def load(output, results, phase, arm="full"):
    name = f"{phase}-{arm}"
    file = f"{phase.lower()}.json"
    if file in results.get(name, {}).get("checksums", {}):
        return json.loads((output / name / file).read_bytes())
    return {}


def candidates(output, results):
    audit = load(output, results, "P91")
    selected = [load(output, results, "P91", r["arm"]) for r in results.values()
                if r["phase"] == "P91" and r["arm"] != "full"]
    other = load(output, results, "P98").get("development")
    if not audit:
        return {}
    if other and other["hit_parents"] != audit["hit_parents"]:
        raise ValueError("P91 and P98 disagree about development coverage")
    locks = {tuple(r["signs"]):r for r in other["patterns"]} if other else {}
    for row in audit["patterns"]:
        row["selected"] = sum(any(p["signs"] == row["signs"] for p in a.get("patterns", [])) for a in selected)
        row["samples"] = len(selected)
        if other:
            check = locks[tuple(row["signs"])]
            if (check["parents"] != row["validation_parents"] or check["p_max"] != row["validation_p_max"]
                    or check["expected"] != row["validation_expected"]):
                raise ValueError("P91 and P98 use different witnesses or controls")
            row["opportunities"] = check["opportunities"]
    if other:
        audit["opportunity_parents"] = other["opportunity_parents"]
    return audit


def build(output, results, expected):
    nodes, edges = {}, []

    def add(key, kind, label, **attrs):
        node = dict(id=key, type=kind, label=label, **attrs)
        if nodes.setdefault(key, node) != node:
            raise ValueError("Conflicting graph identity")
        return key

    def link(source, target, relation):
        edges.append(dict(source=source, target=target, relation=relation))

    hub = add("study:discovery", "study", "Pattern discovery", replication="Awaiting independent objects")
    for phase in sorted({r["phase"] for r in results.values()}):
        sid = add("study:"+phase, "experiment", PHASES[phase], phase=phase)
        link(hub, sid, "includes")
        for r in results.get(phase+"-full", {}).get("rows", []):
            identity = [phase,r["dataset"],r["metric"],r["method"]]
            key = "measurement:"+fingerprint(identity)[:24]
            label = f'{r["dataset"].removeprefix("linear-a-")} · {r["method"]}'
            add(key, "measurement", label, phase=phase, **r)
            link(sid, key, "measures" if r.get("value") is not None else "awaits_data")

    audit = candidates(output, results)
    profiles = {tuple(p["signs"]):p for p in load(output,results,"P92").get("profiles", [])}
    for pat in audit.get("patterns", []):
        signs = pat["signs"]
        pid = ("pair:" if len(signs)==2 else "pattern:")+"linear-a:"+":".join(signs)
        stats = {k:v for k,v in pat.items() if k not in {"signs","training_parents","validation_parents"}}
        if tuple(signs) in profiles:
            stats["boundaries"] = profiles[tuple(signs)]["validation"]["boundaries"]
        add(pid,"pattern"," → ".join(signs),corpus="linear-a",phase="P91",**stats)
        link("study:P91",pid,"nominated")
        if "opportunities" in pat:
            link("study:P98",pid,"audited_development")
        for pos,sign in enumerate(signs,1):
            sid = add("sign:linear-a:"+sign,"sign",sign,corpus="linear-a",catalogue=audit["labels"].get(sign,sign))
            link(pid,sid,f"sign_{pos}")
        for part, field in (("train","training_parents"),("validation","validation_parents")):
            for g in pat[field]:
                oid = add("object-"+fingerprint([g])[:24],"object",g,split=part,site=audit["sites"].get(g),corpus="linear-a")
                link(pid,oid,"observed_in" if part=="train" else "recurred_in")
    add_ledger(load(output, results, "P95"), nodes, add, link)
    graph = dict(title="Pattern discovery", plan_sha256=expected, reserved_test_evaluated=False,
                 training_approved=False, scope="development", directed=True,
                 note="Full arm. The same development objects support P91 and P98. Order recurrence does not establish meaning.",
                 nodes=list(nodes.values()), edges=edges)
    return graph, [], []


def add_ledger(audit, nodes, add, link):
    spellings = {}
    for node in nodes.values():
        if node["type"] == "pattern":
            name = node["catalogue"].replace(" → ", "-")
            spellings.setdefault(name, []).append(node["id"])
    for case in audit.get("validation_search", []):
        if "marker" not in case:
            continue
        key = "rule:"+fingerprint([case["marker"],case["rule"]])[:24]
        add(key, "hypothesis", case["marker"]+" · "+case["rule"], phase="P95",
            status="Candidate only", **{k:case[k] for k in ("opportunities","hits","expected","p_max")})
        link("study:P95",key,"checks")
        matches = spellings.get(case["marker"], [])
        if len(matches)==1:
            link(key,matches[0],"same_catalogue_spelling")
        for item in audit["validation"]:
            if item["marker"] != case["marker"]:
                continue
            group, doc, row = item["group"], item["document"], str(item["row"])
            oid = "object-"+fingerprint([group])[:24]
            if oid not in nodes:
                add(oid,"object",group,split="validation",corpus="linear-a")
            if nodes[oid]["split"] != "validation":
                raise ValueError("Ledger crosses partitions")
            prediction = item["predictions"].get(case["rule"])
            state = "unavailable" if not prediction else "matches" if prediction["exact"] else "misses"
            cid = add("account:"+fingerprint([key,doc,row])[:24],"case",f"{doc} · {row} · {state}",phase="P95",
                      observed=item["observed"],inputs=item["inputs"],qualifier=item["qualifier"],**(prediction or {}))
            link(key,cid,state)
            link(cid,oid,"recorded_on")
