"""Local evidence graph. Shared witnesses retain a single object identity across arms."""
from collections import Counter, defaultdict
import json

from ..pg_context_learning.study import cohort
from ..pg_extended_research.common import json_write
from ..pg_integrated_research.design import fingerprint

RELATIONS = ("supports", "challenges", "inconclusive")
FOLLOWUP = {
    "P75": "Check boundaries, gaps and compatible units against an independent edition.",
    "P76": "Find another intact list and check its components before testing the closing amount.",
    "P77": "Hold out an entire archive and compare with category frequency before interpreting a parallel.",
    "P78": "Check the sign concordance and inspect previously unseen tablets.",
    "P79": "Test the fixed ending on new objects using the same length and endpoint controls.",
    "P80": "Freeze the frame and query another collection with unseen stems.",
    "P81": "Repeat selection on another archive with documented dates and material.",
    "P82": "Repeat in a different genre with independent annotations and report coverage.",
}


def _key(kind, *values):
    return kind + "-" + fingerprint(values)[:24]


def _groups(item):
    return list(dict.fromkeys([item["group"], *item.get("related_groups", [])]))


def _check(item):
    if any(not isinstance(item.get(k), str) or not item[k].strip() for k in
           ("subject","claim","detail","alternative","group")):
        raise ValueError("Incomplete evidence statement")
    if item.get("split","validation") not in ("train","validation") or item.get("relation") not in RELATIONS:
        raise ValueError("Invalid evidence partition or relation")
    if not isinstance(item.get("related_groups", []), list) or any(not isinstance(g, str) or not g.strip() for g in item.get("related_groups", [])):
        raise ValueError("Invalid witness list")


def bind(stage, data, arm):
    """Retain provenance just for graph witnesses and reject observations outside this run."""
    needed = {}
    for path in sorted(stage.glob("*.json")):
        for item in json.loads(path.read_bytes()).get("observations", []):
            _check(item)
            for group in _groups(item):
                split = item.get("split", "validation")
                if needed.setdefault(group, split) != split:
                    raise ValueError("Conflicting partitions for one object")
    if not needed:
        return
    parents = {}
    for name in sorted(data.keys() - {"cache"}):
        for split, rows in zip(("train","validation"), cohort(data, name, arm)):
            for row in rows:
                g = row["group"]
                if g not in needed:
                    continue
                if g in parents or split != needed[g]:
                    raise ValueError(f"Ambiguous witness or wrong split for {g}")
                meta = {k:v for k,v in row.get("meta",{}).items() if v}
                parents[g] = dict(corpus=name, split=split, metadata=meta)
    if needed.keys() != parents.keys():
        raise ValueError(f"Unverified graph witnesses {needed.keys()-parents.keys()}")
    json_write(stage / "witnesses.json", parents)


def _summary(claim, cases):
    by_parent = defaultdict(set)
    for case in cases:
        if case["split"] == "validation":
            for g in case["groups"]:
                by_parent[g].add(case["relation"])
    counts = Counter()
    for outcomes in by_parent.values():
        decisive = outcomes - {"inconclusive"}
        category = "mixed" if len(decisive) == 2 else next(iter(decisive), "inconclusive")
        counts[category] += 1
    positive, negative = counts["supports"], counts["challenges"]
    if not by_parent:
        confidence = "training evidence only"
    elif claim["phase"] == "P82" or (claim["phase"] == "P77" and claim["corpus"] == "linear-b"):
        confidence = "one pair comparison" if claim["phase"] == "P82" else "one form comparison"
    elif counts["mixed"] or (positive and negative):
        confidence = "mixed evidence"
    elif not positive and not negative:
        confidence = "insufficient evidence"
    elif negative:
        confidence = "counterevidence only"
    elif positive == 1:
        confidence = "single witness"
    else:
        confidence = "repeated observation"
    return dict(claim, confidence=confidence, validation_objects=len(by_parent),
                **{k:counts[k] for k in (*RELATIONS, "mixed")})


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
        for filename, checksum in sorted(files.items()):
            if not filename.endswith(".json") or filename=="witnesses.json":
                continue
            path = root / folder / filename
            audit = json.loads(path.read_bytes())
            source = node("audit", folder+"/"+filename, sha256=checksum)
            edges.add((run,"produced",source))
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
    graph = dict(schema=1, plan_sha256=digest, scope="development hypotheses only", reserved_test_evaluated=False,
                 nodes=list(nodes.values()), edges=[dict(source=s, relation=r, target=t) for s,r,t in sorted(edges)])
    return graph, summaries, observations
