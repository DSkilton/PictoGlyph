"""P65. Predict the hidden sign, retain the votes and look for contrary examples."""
import json
from collections import Counter, defaultdict
from html import escape

import numpy as np

from ..pg_discovery_research.order import _cases
from ..pg_integrated_research.design import fingerprint
from .images import visual_votes
from .provenance import FIELDS


def _training(train):
    labels = sorted({x for row in train for x in row["tokens"]})
    ids = {k:i for i,k in enumerate(labels)}
    all_counts = np.zeros(len(ids))
    parents = np.zeros((len(train),len(ids)))
    after = np.zeros((len(ids),len(ids)))
    examples = defaultdict(lambda: defaultdict(set))
    for i,r in enumerate(train):
        counts = Counter(r["tokens"])
        for c,n in counts.items():
            all_counts[ids[c]] += n
            parents[i,ids[c]] = n / len(r["tokens"])
        for seq in r["sequences"]:
            for a,b in zip(seq,seq[1:]):
                after[ids[a],ids[b]] += 1
            for a,b,c in zip(seq, seq[1:], seq[2:]):
                examples[a,c][b].add(r["group"])
    return labels, ids, all_counts / all_counts.sum(), parents, after, examples


def _votes(train, val, cases, fitted):
    labels, ids, prior, parents, after, _ = fitted
    def transitions(matrix, col):
        values = np.log((matrix + prior) / (matrix.sum(1,keepdims=True) + 1) / prior)
        return np.vstack([values,np.zeros(len(ids))])[[ids.get(q[col],-1) for q in cases]]
    signs = {"left":transitions(after,3), "right":transitions(after.T,4)}
    votes = {}
    permutation = np.random.default_rng(6517).permutation(len(train))
    shuffled = np.zeros((len(cases),len(ids)))
    profiles = {r["group"]:r["meta"] for r in val}
    for field in FIELDS:
        values = [r["meta"].get(field) for r in train]
        if not any(values):
            continue
        keys = [profiles[r[0]].get(field) for r in cases]
        def score(index):
            hist = defaultdict(lambda:np.zeros(len(ids)))
            for j,k in enumerate(index):
                if values[k]:
                    hist[values[k]] += parents[j]
            scores = {}
            for key,v in hist.items():
                scores[key] = .5*np.log((v+5*prior)/(v.sum()+5)/prior)
            empty = np.zeros(len(ids))
            return np.stack([scores.get(k,empty) for k in keys])
        votes[field] = score(range(len(train)))
        shuffled += score(permutation)
    return signs, votes, shuffled


def _credit(scores, y):
    target = scores[np.arange(len(y)), y, None]
    better = (scores > target+1e-10).sum(1)
    ties = (abs(scores-target) <= 1e-10).sum(1)
    return [(y>=0)*np.clip((k-better)/ties,0,1) for k in (1,3)]


def _evidence(path, cases, labels, total, parts, examples, truth, base):
    samples = []
    emitted = Counter()
    with path.open('x',encoding='utf8') as f:
        for i,(group,run,pos,left,right,answer) in enumerate(cases):
            found = examples.get((left,right),{})
            options = np.argsort(-total[i],kind="stable")[:3]
            choices = []
            for index in options:
                token = labels[index]
                contrary = sorted({g for k,refs in found.items() if k != token for g in refs})
                supporting = sorted(found.get(token,()))
                choices.append(dict(sign=token, score=float(total[i,index]),
                                    votes={k:float(v[i,index]) for k,v in parts.items()},
                                    parallel_count=len(supporting), parallels=supporting[:4],
                                    counter_count=len(contrary), counterexamples=contrary[:4]))
            outcome = "improved" if truth[i]>base[i] else "declined" if truth[i]<base[i] else "unchanged"
            tied = int((abs(total[i]-total[i,options[0]])<=1e-10).sum())
            review = "tied" if tied>1 else "fewer than two supporting parents" if choices[0]["parallel_count"]<2 else "review parallels"
            record = dict(group=group, run=run, position=pos, left=left, right=right, hidden=answer, options=choices,
                          first_ties=tied, review=review, outcome=outcome, credit=float(truth[i]))
            print(json.dumps(record,ensure_ascii=False,allow_nan=False),file=f)
            if emitted[outcome] < 3:
                samples.append(record)
                emitted[outcome] += 1
    return samples


def _html(stage, name, samples):
    page = ['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
            '<title>P65 · Evidence</title><style>body{max-width:760px;margin:2rem auto;padding:0 1rem;color:#143b35;font:16px/1.55 system-ui}article{border-top:1px solid #b9d1c9}small{display:block;overflow-wrap:anywhere}strong{font-size:1.25em}h2{font-size:1.15em}</style>',
            f'<h1>{escape(name)} · P65</h1><p>First three available examples per outcome compared with the same model without metadata. The scores add up before rounding. A parallel has the same two neighbours. A counterexample has another sign between them. Display order breaks ties only for presentation. Images, where used, are simulations.</p>']
    for r in samples:
        page.append(f'<article><h2>{escape(r["outcome"])} · {escape(r["group"])} · {escape(r["left"])} ☐ {escape(r["right"])}</h2>')
        page.append(f'<p>Held sign {escape(r["hidden"])} · {escape(r["review"])}</p>')
        for c in r["options"]:
            detail = ' · '.join(f'{k} {v:+.2f}' for k,v in c["votes"].items())
            page.append(f'<p><strong>{escape(c["sign"])} &nbsp; {c["score"]:.2f}</strong><small>{escape(detail)}</small>')
            for field, count in (("parallels","parallel_count"),("counterexamples","counter_count")):
                page.append(f'<small>{c[count]} {field} · {escape(", ".join(c[field]))}</small>')
            page.append('</p>')
        page.append('</article>')
    (stage / (name+"-review.html")).write_text(''.join(page)+'</html>',encoding="utf8")


def p65(name, train, val, device, stage, cache):
    cases = _cases(val)
    dataset = name + "-evidence"
    if not cases:
        return [dict(dataset=dataset,metric="top1",method="combined",status="BLOCKED_DATA",value=None,
                     train_n=len(train),n=0,eval_sha256="",reason="No validation interior positions")]
    fitted = _training(train)
    labels, ids, prior, _, _, examples = fitted
    answers = [q[-1] for q in cases]
    keys = [f"{q[0]}:{q[1]}:{q[2]}" for q in cases]
    y = np.array([ids.get(a,-1) for a in answers])
    signs, votes, shuffled = _votes(train, val, cases, fitted)
    base = np.broadcast_to(np.log(prior),(len(y),len(ids)))
    seq = base + signs["left"] + signs["right"]
    meta = sum(votes.values(),np.zeros_like(seq))
    methods = dict(prior=base, neighbours=seq, metadata=base+meta, sequence_metadata=seq+meta)
    parts = dict(prior=base, **signs, **votes)
    visual = visual_votes(name, cache, train, val, labels, keys, answers, device)
    image_digest = "absent"
    n_images = 0
    if visual is not None:
        pixels, seen, image_digest = visual
        n_images = int(seen.sum())
        parts["shape"] = pixels
        methods.update(shape=base+pixels, shape_neighbours=seq+pixels)
    no_meta = methods.get("shape_neighbours",seq)
    methods.update(combined=no_meta+meta, shuffled_metadata=no_meta+shuffled)
    for field, values in votes.items():
        methods["omit_"+field] = methods["combined"] - values
    digest = fingerprint([repr(cases),repr([r["meta"] for r in val]),image_digest])
    _, groups, sizes = np.unique([q[0] for q in cases],return_inverse=True,return_counts=True)
    groups = groups.ravel()
    rows, first = [], {}
    for method,scores in methods.items():
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite evidence score")
        credit, third = _credit(scores,y)
        first[method] = credit
        values = dict(top1=credit.mean(),top3=third.mean(),equal_group_top1=(np.bincount(groups,weights=credit)/sizes).mean())
        for metric,value in values.items():
            rows.append(dict(dataset=dataset,metric=metric,method=method,value=float(value),n=len(y),train_n=len(train),
                             eval_sha256=digest, known=int((y>=0).sum()), synthetic_crops=n_images))
    ref = first.get("shape_neighbours",first["neighbours"])
    samples = _evidence(stage / (name+"-evidence.jsonl"),cases,labels,methods["combined"],parts,examples,first["combined"],ref)
    _html(stage,name,samples)
    return rows
