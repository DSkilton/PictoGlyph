"""Read-only use of checksummed P97 development artifacts for a new two-sign context."""
import json

import numpy as np
import torch

from . import memory, study
from .replication import SIGN


def _read(path, ordered, lineage):
    with np.load(path, allow_pickle=False) as item:
        w = item["weights"]
        if (item["vocabulary"].tolist()!=ordered or str(item["schema"])!=memory.SCHEMA
                or str(item["lineage"])!=lineage or w.shape!=(2*len(ordered)+1,len(ordered))
                or w.dtype!=np.float64 or not np.isfinite(w).all()):
            raise ValueError("Memory does not match the training vocabulary or lineage")
        return ordered, torch.from_numpy(w)


def lookup(stage, checks, earlier, later, left, right):
    models = {}
    parent, bank = memory._reload(stage, earlier, checks["p97-parent.npz"], checks["p97-memory.json"], "cpu")
    models["frozen_parent"] = parent
    old = parent[0]
    new = sorted({s for c in later for s in c[3:]})
    union = sorted(set(old) | set(new))
    ordered = {"fresh":new, "checkpoint":old+sorted(set(new)-set(old)), "pooled":union}
    for key, vocab in ordered.items():
        path = stage / f"p97-{key}.npz"
        memory.verify(path, checks[path.name])
        lineage = memory._lineage(later if key=="fresh" else earlier+later)
        models[key] = _read(path,vocab,lineage)
    if left not in union and right not in union:
        return dict(status="NO_KNOWN_NEIGHBOURS", predictions={}, witnesses={})
    row = memory._predict(models,bank,[("query",0,1,left,right,None)],"cpu")[0]
    sources = bank.get((left,right),{})
    return dict(status="EXPLORATORY", predictions=row["predictions"], witnesses=dict(sources),
                unknown_neighbours=[s for s in (left,right) if s not in union],
                note="Tied top sign IDs. Witnesses give run, middle position and observed sign in earlier training only. No translation or new evaluation.")


def recall(output, arm, left, right):
    if not SIGN.fullmatch(left) or not SIGN.fullmatch(right):
        raise ValueError("Enter adjacent A or AB sign IDs, e.g. AB81")
    plan = study.read_plan(output)
    study.check_plan(plan)
    run = "P97-"+arm
    result = study.saved(output,plan).get(run)
    if not result or "p97-parent.npz" not in result["checksums"]:
        raise ValueError("This command requires a completed P97 memory fit from --scope all")
    data = study.frozen_data(output,arm)
    old,new,_,_ = memory._screen(*study.cohort(data,"linear-a",arm))
    result = lookup(output/run,result["checksums"],memory._cases(old),memory._cases(new),left,right)
    return json.dumps(dict(result,context=[left,"?",right],arm=arm,plan_sha256=study.sha(output/"plan.json")),indent=2)
