"""Link claims to counterexamples, shared tablets and pre-reveal records."""
import json
from collections import defaultdict

from ..pg_hypothesis_research.graph import RELATIONS, bind, _check, _groups, _key, _summary

FOLLOWUP = {
    "P83": "Freeze the boundary rule and check new tablets in an independent edition.",
    "P84": "Look for a recurring separate column with both totals readable on another object.",
    "P85": "Find independent equations with different fraction signs on opposite sides.",
    "P86": "Test actual damaged lists with separately attested missing amounts.",
    "P87": "Require both component lists to reconcile on another two-sided tablet.",
    "P88": "Check new documents with independent hand attributions, holding site constant.",
    "P89": "Test the same item labels in comparable genres and units at further sites.",
    "P90": "Freeze the ranked candidates before opening previously unseen documents.",
}


def _markers(audit, ranking, source, node, edges):
    fields = ("opaque_id", "rank", "training_n", "exact_objects", "recurrent")
    frozen = [{key: item[key] for key in fields} for item in audit["candidates"]]
    if frozen != ranking:
        raise ValueError("Revealed candidates disagree with frozen training ranks")
    for item in audit.get("candidates", []):
        if not item["recurrent"]:
            continue
        name = item["marker"]
        subject = node("subject", name, "linear-a", name, corpus="linear-a")
        candidate = node("candidate", name, source, str(item["opaque_id"]), rank=item["rank"],
                         training_objects=item["exact_objects"], opaque_id=item["opaque_id"])
        edges.update(((source, "shortlists", candidate), (candidate, "revealed_as", subject)))


def build(root, results, digest):
    nodes, edges = {}, set()
    cases, claims = defaultdict(list), {}
    splits = {}
    observations = []

    def node(kind, label, *identity, **details):
        uid = _key(kind, *identity) if identity else _key(kind, label)
        record = dict(id=uid, type=kind, label=label, **details)
        if nodes.setdefault(uid, record) != record:
            raise ValueError("Conflicting graph node")
        return uid

    for folder, result in sorted(results.items()):
        phase, arm = result["phase"], result["arm"]
        run = node("run", folder, phase=phase, arm=arm)
        files = result["checksums"]
        parents = json.loads((root / folder / "witnesses.json").read_bytes()) if "witnesses.json" in files else {}
        rankings = {}
        if "p90-blind.json" in files:
            rankings = json.loads((root / folder / "p90-blind.json").read_bytes())["ranking"]
        for filename, checksum in sorted(files.items()):
            if not filename.endswith(".json") or filename=="witnesses.json":
                continue
            path = root / folder / filename
            audit = json.loads(path.read_bytes())
            source = node("audit", folder+"/"+filename, sha256=checksum)
            edges.add((run,"produced",source))
            if phase == "P90" and filename != "p90-blind.json":
                rule = filename.removeprefix("p90-").removesuffix(".json")
                _markers(audit, rankings[rule], source, node, edges)
                edges.add((source, "reveals", node("audit", folder+"/p90-blind.json", sha256=files["p90-blind.json"])))
            for index, item in enumerate(audit.get("observations", [])):
                _check(item)
                names = _groups(item)
                split = item.get("split","validation")
                domain = parents[names[0]]["corpus"]
                subject = node("subject", item["subject"], domain, item["subject"], corpus=domain)
                hypothesis = node("claim", item["claim"], subject, phase, item["claim"], phase=phase,
                                  followup=FOLLOWUP[phase], scope="exploratory")
                edges.add((subject,"has_hypothesis",hypothesis))
                alt = node("alternative", item["alternative"])
                obs = node("observation", item["detail"], source, str(index), index=index, split=split)
                edges.update(((obs,item["relation"],hypothesis), (obs,"alternative",alt), (obs,"from",source)))
                for name in names:
                    record = parents[name]
                    if record["corpus"] != domain or record["split"] != split or splits.setdefault(name, split) != split:
                        raise ValueError("Conflicting object provenance")
                    parent = node("object", name, corpus=domain, split=split)
                    edges.add((obs,"on",parent))
                    for k,v in sorted(record["metadata"].items()):
                        tag = node("metadata", str(v), domain, k, str(v), field=k, corpus=domain)
                        edges.add((parent,k,tag))
                key = (hypothesis, arm)
                claims[key] = dict(id=hypothesis, phase=phase, arm=arm, corpus=domain,
                                   subject=item["subject"], claim=item["claim"])
                note = dict(id=obs, claim_id=hypothesis, phase=phase, arm=arm, corpus=domain,
                            split=split, groups=names, subject=item["subject"], claim=item["claim"],
                            relation=item["relation"], detail=item["detail"], alternative=item["alternative"],
                            source=folder+"/"+filename, index=index)
                observations.append(note)
                cases[key].append(note)
    summaries = [_summary(row, cases[key]) for key,row in claims.items()]
    for summary in summaries:
        conclusion = node("assessment", summary["confidence"], summary["id"], summary["arm"],
                          arm=summary["arm"], counts={k:summary[k] for k in (*RELATIONS, "mixed")})
        edges.add((conclusion, "assesses", summary["id"]))
        for case in cases[summary["id"], summary["arm"]]:
            if case["split"] == "validation":
                edges.add((conclusion, "uses", case["id"]))
    graph = dict(schema=1, plan_sha256=digest, scope="development hypotheses only", reserved_test_evaluated=False,
                 nodes=list(nodes.values()), edges=[dict(source=s, relation=r, target=t) for s,r,t in sorted(edges)])
    return graph, summaries, observations
