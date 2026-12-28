"""P100–P106. Controlled, read-only reuse of P97 Linear A sign models."""
from collections import defaultdict
from dataclasses import dataclass
import json
from statistics import fmean

import numpy as np
import torch

from ..pg_context_learning.study import ARMS, cohort
from ..pg_extended_research.common import json_write, verify
from ..pg_integrated_research.design import fingerprint
from ..pg_pattern_research import memory, recall

PRIMARY = {
    "P100": ("embedding", "exact"),
    "P101": ("site", "equal_vote"),
    "P102": ("confidence", "site"),
    "P103": ("replay", "checkpoint"),
    "P104": ("checkpoint", "permuted_transfer"),
    "P105": ("challenge", "site"),
    "P106": ("replay", "site"),
}
NEIGHBOURS, PERMUTATIONS = 5, 9
TOL = 1e-12


@dataclass
class Fit:
    models: dict
    labels: dict
    earlier: list
    later: list
    bank: dict


def _panel(cases):
    return fingerprint([repr((g, run, pos, [left,right], sign)) for g, run, pos, left, right, sign in cases])


def _load(data, arm, device):
    root = data["previous"]
    path = root / ("P97-" + arm)
    digest = (root / "plan.sha256").read_text().strip()
    verify(root / "plan.json", digest)
    receipt = (path / "results.sha256").read_text().strip()
    verify(path / "results.json", receipt)
    result = json.loads((path / "results.json").read_bytes())
    checks = result["checksums"]
    verify(path / "p97.json", checks["p97.json"])
    meta = json.loads((path / "p97.json").read_bytes())
    if (result["phase"] != "P97" or meta["arm"] != arm or result["arm"] != arm or result["plan_sha256"] != digest
            or result["reserved_test_evaluated"] is not False or meta["reserved_test_evaluated"] is not False
            or meta["schema"] != memory.SCHEMA or meta["status"] != "COMPLETE" or meta["old_site"] != memory.SITE):
        raise ValueError("Expected a completed P97 development arm bound to the original plan")
    old, new, panels, _ = memory._screen(*cohort(data, "linear-a", arm))
    earlier, later = memory._cases(old), memory._cases(new)
    if (meta["old_lineage"] != memory._lineage(earlier) or meta["new_lineage"] != memory._lineage(later)
            or [r["group"] for r in old] != meta["old_parents"] or [r["group"] for r in new] != meta["new_parents"]):
        raise ValueError("Current training parents do not match the P97 training lineage")
    questions = {side:memory._cases(rows) for side, rows in panels.items()}
    for side, cases in questions.items():
        expected = {r["eval_sha256"] for r in result["rows"] if r["dataset"] == "linear-a-memory-"+side}
        if not cases or expected != {_panel(cases)}:
            raise ValueError("Evaluation objects or sign questions differ from the original P97 panel")
    parent, bank = memory._reload(path, earlier, checks["p97-parent.npz"], checks["p97-memory.json"], device)
    models = {"frozen_parent": parent}
    vocab = sorted({s for case in later for s in case[3:]})
    joined = sorted(set(parent[0]) | set(vocab))
    expanded = parent[0] + sorted(set(vocab) - set(parent[0]))
    for method, names in (("fresh",vocab), ("checkpoint",expanded), ("pooled",joined)):
        file = path / f"p97-{method}.npz"
        verify(file, checks[file.name])
        source = memory._lineage(later if method == "fresh" else earlier + later)
        tokens, weights = recall._read(file, names, source)
        models[method] = tokens, weights.to(device)
    info = dict(parent_plan=digest, parent_receipt=receipt, train_old=len(old), train_new=len(new),
                old_lineage=meta["old_lineage"], new_lineage=meta["new_lineage"])
    return Fit(models, {s:i for i,s in enumerate(joined)}, earlier, later, bank), questions, info


def _replay(fit, device, stage):
    old = memory._batches(fit.earlier, 9701)
    new = memory._batches(fit.later, 9702)
    mixed = new + len(fit.earlier)
    mixed[:, ::4] = old[:, ::4]
    cases = fit.earlier + fit.later
    model = memory._fit(cases, mixed, device, fit.models["frozen_parent"])
    fit.models["replay"] = model
    path = stage / "replay.npz"
    checksum = memory._store(path, model, memory._lineage(cases))
    return dict(checkpoint=path.name, sha256=checksum, steps=len(mixed), batch=mixed.shape[1],
                earlier_examples=old[:, ::4].size, later_examples=mixed.size-old[:, ::4].size)


def _scramble(parent, seed):
    vocab, weights = parent
    if len(vocab)<2:
        raise ValueError("Transfer control requires at least two sign labels")
    order = np.random.default_rng(seed).permutation(len(vocab))
    perm = np.empty_like(order)
    perm[order] = np.roll(order, 1)
    return [vocab[i] for i in perm], weights


def _vectors(model, cases, device):
    vocab, weights = model
    x = memory._encode(cases, vocab, device)
    n = len(vocab)
    vectors = torch.cat([x[:, :n] @ weights[:n], x[:, n:2*n] @ weights[n:2*n]], dim=1)
    return torch.nn.functional.normalize(vectors, dim=1)


def _nearest(old, earlier, cases, device):
    """Cosine retrieval with a single vote per source parent, preserving ties at the cutoff."""
    train = _vectors(old, earlier, device)
    similarity = (_vectors(old, cases, device) @ train.T).cpu().numpy()
    groups = defaultdict(list)
    for i, entry in enumerate(earlier):
        groups[entry[0]].append(i)
    peaks = np.stack([similarity[:, ix].max(axis=1) for ix in groups.values()], axis=1)
    cutoff = np.sort(peaks, axis=1)[:, -min(NEIGHBOURS,len(groups))]
    owners = list(groups)
    for i, case in enumerate(cases):
        result = {}
        for j in np.flatnonzero((peaks[i] > TOL) & (peaks[i] >= cutoff[i] - TOL)):
            owner = owners[j]
            if owner == case[0]:
                raise ValueError("Self retrieval is invalid")
            result[owner] = [(earlier[k][1], earlier[k][2], earlier[k][-1]) for k in groups[owner]
                             if similarity[i,k] >= peaks[i,j] - TOL]
        yield result


def _votes(witnesses, labels):
    matrix = np.zeros((len(witnesses), len(labels)))
    for i, entries in enumerate(witnesses.values()):
        for _, _, token in entries:
            matrix[i,labels[token]] += 1/len(entries)
    return matrix


def _best(scores, names):
    return [names[i] for i in np.flatnonzero(scores >= scores.max() - TOL)]


def _challenge(scores, votes):
    """Change a vote only if the unique challenger survives removal of any one witness."""
    if len(votes)<2:
        return scores
    totals = votes.sum(axis=0,dtype=np.float64)
    best = int(totals.argmax())
    remainder = totals - votes
    threshold = remainder[:,best].copy()
    remainder[:,best] = -np.inf
    if np.all(threshold > remainder.max(axis=1) + TOL):
        return totals / len(votes)
    return scores


def _retrieve(fit, cases, base, device):
    methods = {"exact": base.copy(), "embedding": base.copy(), "checkpoint":base}
    traces = []
    retrieved = _nearest(fit.models["frozen_parent"], fit.earlier, cases, device)
    for i, (case, neighbours) in enumerate(zip(cases,retrieved,strict=True)):
        witnesses = {"exact":fit.bank.get(case[3:5],{}), "embedding":neighbours}
        for key, examples in witnesses.items():
            if examples:
                methods[key][i] = (1-memory.MIX)*base[i] + memory.MIX*_votes(examples,fit.labels).mean(axis=0)
        traces.append({key:dict(groups) for key,groups in witnesses.items()})
    return methods, traces


def _predict(phase, fit, cases, side, device):
    def scores(name):
        return memory._posterior(fit.models[name],cases,fit.labels,device)

    if any(c[-1] is not None for c in cases):
        raise ValueError("Prediction requires masked queries")
    if {c[0] for c in cases} & {c[0] for c in fit.earlier+fit.later}:
        raise ValueError("Training examples cannot be evaluation queries")
    traces = [{} for _ in cases]
    if phase == "P100":
        return _retrieve(fit,cases,scores("checkpoint"),device)
    if phase == "P103":
        return {key:scores(key) for key in ("replay", "checkpoint", "pooled")}, traces
    if phase == "P104":
        return {key:scores(key) for key in ("checkpoint", "fresh")}, traces
    old, new = scores("frozen_parent"), scores("fresh")
    route, reverse = (old,new) if side=="old" else (new,old)
    if phase == "P101":
        return dict(site=route,equal_vote=(old+new)/2,reversed_site=reverse,pooled=scores("pooled")), traces
    if phase == "P102":
        choose_old = old.max(axis=1) > new.max(axis=1) + TOL
        tied = np.abs(old.max(axis=1)-new.max(axis=1)) <= TOL
        confidence = np.where(choose_old[:,None],old,new)
        confidence[tied] = (old[tied]+new[tied])/2
        return dict(site=route,confidence=confidence,frozen_parent=old,fresh=new), traces
    if phase == "P105":
        robust, simple = route.copy(), route.copy()
        for i,case in enumerate(cases):
            parents = fit.bank.get(case[3:5],{})
            traces[i] = dict(parents)
            if parents:
                votes = _votes(parents,fit.labels)
                robust[i] = _challenge(route[i],votes)
                simple[i] = votes.mean(axis=0)
        return dict(site=route,challenge=robust,always_retrieve=simple), traces
    if phase == "P106":
        return dict(site=route,replay=scores("replay"),pooled=scores("pooled"),checkpoint=scores("checkpoint")), traces
    raise ValueError("Unknown study")


def _controls(fit, cases, device):
    batches = memory._batches(fit.later,9702)
    for i in range(PERMUTATIONS):
        parent = _scramble(fit.models["frozen_parent"], 10400+i)
        model = memory._fit(fit.later,batches,device,parent)
        yield memory._posterior(model,cases,fit.labels,device)


def _audit(phase, fit, questions, device):
    masked = {side:[(*c[:-1],None) for c in cases] for side,cases in questions.items()}
    names = list(fit.labels)
    predicted = {}
    for side, cases in masked.items():
        methods, traces = _predict(phase,fit,cases,side,device)
        predicted[side] = []
        for i,(group,run,pos,left,right,_) in enumerate(cases):
            choices = {k:_best(s[i],names) for k,s in methods.items()}
            predicted[side].append(dict(group=group,run=run,position=pos,context=[left,right],
                                        predictions=choices,sources=traces[i]))
    if phase == "P104":
        flat = [r for batch in predicted.values() for r in batch]
        controls = _controls(fit,[q for batch in masked.values() for q in batch],device)
        for matrix in controls:
            for item,scores in zip(flat,matrix,strict=True):
                item.setdefault("permuted_choices",[]).append(_best(scores,names))
    return predicted


def _credit(options, answer):
    return int(answer in options)/len(options)


def _contrast(a,b):
    diff = np.array(a) - np.array(b)
    interval = None
    if len(diff)>1:
        samples = np.random.default_rng(10601).choice(diff,(1999,len(diff))).mean(axis=1)
        interval = np.quantile(samples,[.025,.975]).tolist()
    return dict(delta=fmean(diff),interval=interval,improved=int(sum(diff>TOL)),declined=int(sum(diff<-TOL)))


def _score(phase, side, cases, audit, meta):
    method,control = PRIMARY[phase]
    by_parent = defaultdict(lambda:defaultdict(list))
    info = dict(queries=len(cases),contrasts={})
    if phase=="P100":
        info.update(exact_queries=sum(bool(r["sources"]["exact"]) for r in audit),
                    embedding_queries=sum(bool(r["sources"]["embedding"]) for r in audit))
    if phase=="P102":
        info.update(disagreements=0,route_better=0,confidence_better=0,neither_correct=0)
    if phase=="P105":
        info.update(challenged=0,changed=0,improved_queries=0,declined_queries=0)
    for case, row in zip(cases,audit,strict=True):
        choices = row["predictions"]
        target = row["target"] = case[-1]
        credits = {k:_credit(v,target) for k,v in choices.items()}
        if phase=="P104":
            credits[control] = fmean(_credit(v,target) for v in row["permuted_choices"])
        if phase=="P102" and choices["fresh"]!=choices["frozen_parent"]:
            info["disagreements"] += 1
            info["confidence_better"] += int(credits[method]>credits[control])
            info["route_better"] += int(credits[method]<credits[control])
            info["neither_correct"] += int(credits["fresh"]==credits["frozen_parent"]==0)
        if phase=="P105":
            info["challenged"] += int(bool(row["sources"]))
            info["changed"] += int(choices[method]!=choices[control])
            info["improved_queries"] += int(credits[method]>credits[control])
            info["declined_queries"] += int(credits[method]<credits[control])
        for name, score in credits.items():
            by_parent[name][case[0]].append(score)
    scores = {m:[fmean(values) for values in parent.values()] for m,parent in by_parent.items()}
    info.update(parents=len(scores[method]),equal_parent_top1={k:fmean(v) for k,v in scores.items()})
    info["contrasts"][method+"_minus_"+control] = _contrast(scores[method],scores[control])
    if phase=="P104":
        info["permutation_count"] = PERMUTATIONS
    if phase=="P106":
        for key in ("checkpoint", "pooled"):
            info["contrasts"][key+"_minus_site"] = _contrast(scores[key],scores["site"])
    rows = []
    digest = _panel(cases)
    training = meta["train_old"]+meta["train_new"]
    train_n = dict(frozen_parent=meta["train_old"],fresh=meta["train_new"],
                   site=meta["train_"+side],reversed_site=meta["train_new" if side=="old" else "train_old"])
    for name, parents in by_parent.items():
        row = dict(dataset="linear-a-memory-"+side,method=name,train_n=train_n.get(name,training),
                   eval_sha256=digest,status="COMPLETE")
        values = [v for records in parents.values() for v in records]
        rows.append(dict(row,metric="equal_parent_top1",n=info["parents"],value=fmean(scores[name]),
                         control=control if name==method else None))
        rows.append(dict(row,metric="top1",n=len(values),value=fmean(values)))
    return rows, info


def _retention(panels):
    contrasts = [panels[s]["contrasts"]["replay_minus_site"] for s in ("old","new")]
    minimum = min(d["delta"] for d in contrasts)
    return dict(worst_delta=minimum,point_non_regression=minimum>=-TOL,
                both_lower_bounds_nonnegative=all(x["interval"] is not None and x["interval"][0]>=0 for x in contrasts),
                promotion="Development only. No replacement authorised.")


def run(phase, data, arm, device, stage):
    if phase not in PRIMARY or arm not in ARMS:
        raise ValueError("Expected a cumulative learning phase and arm")
    fit, questions, meta = _load(data,arm,device)
    if phase in ("P103","P106"):
        meta["replay"] = _replay(fit,device,stage)
    audit = _audit(phase,fit,questions,device)
    rows, panels = [], {}
    with (stage/"predictions.jsonl").open("x",encoding="utf-8") as handle:
        for side,cases in questions.items():
            metrics, panels[side] = _score(phase,side,cases,audit[side],meta)
            rows.extend(metrics)
            for row in audit[side]:
                handle.write(json.dumps(dict(row,domain=side),ensure_ascii=False,allow_nan=False)+"\n")
    if phase=="P106":
        meta["retention"] = _retention(panels)
    json_write(stage/(phase.lower()+".json"),dict(meta,phase=phase,arm=arm,panels=panels,
               primary=PRIMARY[phase],reserved_test_evaluated=False,training_approved=False))
    return rows
