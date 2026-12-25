"""P19 feature effects, P20 a conditional probability mixture, P26 conflicts."""
import json
from math import comb

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax

from ..pg_integrated_research import design, reasoning

FIELDS = ('period', 'region', 'material', 'graph')
EXPERTS = {0:'sequence', 1:'period', 2:'region', 4:'material', 7:'catalogue', 8:'graph', 15:'catalogue_graph'}
COVARIATES = ('intercept', 'pair_frequency', 'sequence_margin', 'period_known', 'region_known', 'material_known',
              'period_disagrees', 'region_disagrees', 'material_disagrees', 'catalogue_disagrees',
              'graph_disagrees', 'catalogue_graph_disagrees')


def _queries(rows):
    return [(i,j,k,s[k-1],s[k],s[k+1]) for i,r in enumerate(rows)
            for j,s in enumerate(r['sequences']) for k in range(1,len(s)-1)]


def _switch(row, mask):
    return dict(row, date_min=row.get('date_min') if mask & 1 else None,
                region=row.get('region') if mask & 2 else '', material=row.get('material') if mask & 4 else '')


def _panel(model, rows, qs, audit):
    group = np.array([q[0] for q in qs])
    y = np.array([model.index.get(q[4],-1) for q in qs])
    local, graph = np.stack([model.local(q[3],q[5]) for q in qs], axis=1)
    model.local.cache_clear()
    pair_n = np.array([np.sum(model.counts.get(('pair',(q[3],q[5])),0)) for q in qs])
    known = np.array([[any(key[0] == field and key in model.counts for key in reasoning.fields(r))
                       for field in FIELDS[:3]] for r in rows])[group]
    graph_term = .25*np.log(graph/model.prior)
    scores, choices = {}, {}
    for mask in range(16) if audit else EXPERTS:
        meta = np.stack([model.metadata(_switch(r,mask)) for r in rows])[group]
        z = np.log(local) + .35*np.log(meta/model.prior)
        if mask & 8:
            z += graph_term
        choices[mask] = z.argmax(1)
        if mask in EXPERTS:
            scores[mask] = softmax(z,axis=1)
    probs = np.stack([scores[m] for m in EXPERTS],axis=1)
    best = np.partition(local,-2,axis=1)[:,-2:]
    disagree = np.column_stack([choices[m] != choices[0] for m in EXPERTS if m != 0])
    features = np.column_stack([np.ones(len(qs)), np.log1p(pair_n)/5., best[:,1]-best[:,0], known, disagree])
    return y, features, probs, choices, group


def _learn(x, correct):
    def objective(flat):
        w = flat.reshape(x.shape[1],-1)
        gate = softmax(x @ w,axis=1)
        prob = np.sum(gate*correct,axis=1)
        cost = -np.log(prob).mean() + .001*np.sum(w*w)
        gradient = x.T @ (gate * (1-correct/prob[:,None])) / len(x) + .002*w
        return cost, gradient.ravel()
    opt = minimize(objective,np.zeros(x.shape[1]*correct.shape[1]),jac=True,method='L-BFGS-B')
    if not opt.success:
        raise RuntimeError(opt.message)
    return opt.x.reshape(x.shape[1],-1)


def fit_gate(train, seed):
    if any(r['split']!='train' for r in train) or len({r['group'] for r in train}) != len(train):
        raise ValueError('Only distinct training groups can fit a gate')
    ordered = sorted(train,key=lambda r: design.fingerprint(['p20',str(seed),r['group']]))
    nfold = min(5,len(train))
    xs, ps = [], []
    for fold in range(nfold):
        bank = [r for i,r in enumerate(ordered) if i % nfold != fold]
        held = ordered[fold::nfold]
        qs = _queries(held)
        if not qs or not bank:
            continue
        model = reasoning.Evidence(bank,seed)
        if len(model.labels)<2:
            continue
        y,x,p,_,_ = _panel(model,held,qs,False)
        ok = np.flatnonzero(y >= 0)
        if len(ok):
            xs.append(x[ok])
            ps.append(p[ok,:,y[ok]])
    if len(xs)<2:
        return None
    x,correct = np.vstack(xs),np.vstack(ps)
    return _learn(x,correct), _learn(x[:,:1],correct), len(x), len(xs)


def _difference(y, ref, pred):
    good, old = pred == y, ref == y
    return dict(top1=float(good.mean()), fixed=int((good & ~old).sum()), broken=int((old & ~good).sum()),
                changed=int((pred!=ref).sum()))


def _attribution(y, choices, fields=FIELDS):
    count, size = len(fields), 2**len(fields)
    hit = np.array([choices[i]==y for i in range(16)],dtype=float)
    effects = {}
    for i,key in enumerate(fields):
        bit = 1 << i
        marginal = sum((hit[m+bit]-hit[m])/(count*comb(count-1,m.bit_count())) for m in range(size) if not m & bit)
        effects[key] = dict(mean_pp=float(100*marginal.mean()), mean_absolute_pp=float(100*np.abs(marginal).mean()),
                            added_alone=_difference(y,choices[0],choices[bit]),
                            added_last=_difference(y,choices[size-1-bit],choices[size-1]))
    if not np.isclose(sum(d['mean_pp'] for d in effects.values()),100*(hit[size-1]-hit[0]).mean()):
        raise ValueError('Field effects do not reconcile')
    return effects


def _paired(y, ref, pred, group, seed):
    sizes = np.bincount(group)
    delta = (pred==y).astype(float)-(ref==y)
    change = np.bincount(group,weights=delta)[sizes>0] / sizes[sizes>0]
    rng = np.random.default_rng(seed)
    means = [rng.choice(change,(100,len(change))).mean(1) for _ in range(20)]
    return dict(equal_group_delta_pp=float(100*change.mean()), groups=len(change),
                equal_group_ci95_pp=(100*np.quantile(np.concatenate(means),[.025,.975])).tolist())


def _rankings(output, model, val, qs, probs, components, weights, choices, truth, order, conflict, accepted):
    with (output/'readings.jsonl').open('w',encoding='utf8') as stream:
        for n,(g,j,k,left,t,right) in enumerate(qs):
            row = val[g]
            candidates = []
            for idx in order[n]:
                sign = model.labels[idx]
                witnesses = model.witness.get((left,right,sign),[])
                candidates.append(dict(sign=sign, mixture_score=float(probs[n,idx]), training_examples=witnesses,
                                       contributions=(components[n,:,idx] * weights[n]).round(8).tolist()))
            record = dict(group=row['group'],segment=j,position=k,visible=[left,right],
                          context=[f for f in reasoning.fields(row) if f in model.counts],
                          source_id=row.get('sequence_ids',[row['group']]*len(row['sequences']))[j],
                          conflict=bool(conflict[n]),suggest=bool(accepted[n]),
                          switches=[model.labels[choices[i][n]] for i in range(16)],
                          experts={name:dict(weight=round(float(w),6),pick=model.labels[choices[m][n]])
                                   for (m,name),w in zip(EXPERTS.items(),weights[n],strict=True)},
                          ranked=candidates,recorded=t,supported=bool(truth[n]>=0))
            print(json.dumps(record,ensure_ascii=False,allow_nan=False),file=stream)


def run(train,val,seed,output):
    if len({r['group'] for r in train+val}) != len(train)+len(val) or any(
            r['split'] != side or not r.get('ordered') for side,rows in [('train',train),('validation',val)] for r in rows):
        raise ValueError('Disjoint ordered development groups required')
    qs = _queries(val)
    model = reasoning.Evidence(train,seed)
    if not qs or len(model.labels)<2:
        return {k:design.blocked('Insufficient ordered segments or training signs') for k in ('P19','P20','P26')}
    y,x,p,choices,groups = _panel(model,val,qs,True)
    common = dict(status='COMPLETE',n=len(qs),supported=int((y>=0).sum()),
                  validation_keys_sha256=design.fingerprint([f"{val[g]['group']}:{j}:{k}" for g,j,k,*_ in qs]))
    scores = {name:_difference(y,choices[0],choices[m]) for m,name in EXPERTS.items()}
    p19 = dict(common, metric='catalogue_top1', value=scores['catalogue']['top1'], baseline=scores['sequence']['top1'],
               fields=_attribution(y,choices,FIELDS[:3]), with_graph=_attribution(y,choices),
               ablations=scores, available=dict(zip(FIELDS[:3],x[:,3:6].sum(0).astype(int).tolist())),
               mask_bits=FIELDS, all_switches=[_difference(y,choices[0],choices[i]) for i in range(16)],
               note='Catalogue vs neighbours. Exact Shapley effects on correctness for the three catalogue fields, repeated with graph as a fourth input.')
    fitted = fit_gate(train,seed)
    if fitted is None:
        stop = design.blocked('Insufficient training folds with supported signs')
        return dict(P19=p19,P20=stop,P26=stop)
    w,fixed,n,folds = fitted
    weights = softmax(x@w,axis=1)
    mixture = np.einsum('ne,nec->nc',weights,p)
    order = np.argsort(-mixture,axis=1,kind='stable')[:,:3]
    pick = order[:,0]
    baseline = choices[7]
    controls = {'gate':pick,'sequence':choices[0],'catalogue':baseline,'equal':p.mean(1).argmax(1),
                'constant':np.einsum('e,nec->nc',softmax(fixed[0]),p).argmax(1)}
    p20 = dict(common,metric='mixture_top1',value=float((pick==y).mean()),baseline=float((baseline==y).mean()),
               training_cases=n,folds=folds,features=COVARIATES,experts=list(EXPERTS.values()),coefficients=w.tolist(),
               mean_weights=weights.mean(0).tolist(),static_weights=softmax(fixed[0]).tolist(),
               ablations={k:_difference(y,baseline,v) for k,v in controls.items()},**_paired(y,baseline,pick,groups,seed),
               note='Conditional softmax gate vs catalogue. Mixture weights fit only on out-of-fold training predictions.')
    voters = np.stack([choices[m] for m in EXPERTS],axis=1)
    correct = voters == y[:,None]
    p20['oracle_top1'] = float(correct.any(1).mean())
    p20['unique_correct'] = dict(zip(EXPERTS.values(),(correct & (correct.sum(1,keepdims=True)==1)).sum(0).tolist()))
    conflict = np.any(x[:,6:]!=0,axis=1)
    confidence = mixture.max(axis=1)
    accepted = (~conflict) & (confidence>=.5)
    top3 = (order == y[:,None]).any(1)
    ref = (np.argsort(-p[:,0],axis=1,kind='stable')[:,:3]==y[:,None]).any(1)
    def panel(mask):
        return dict(n=int(mask.sum()), top1=float((pick[mask]==y[mask]).mean()) if mask.any() else None,
                    mistakes=int((pick[mask]!=y[mask]).sum()))
    p26 = dict(common,metric='alternative_top3',value=float(top3.mean()),baseline=float(ref.mean()),
               conflict=panel(conflict), agreement=panel(~conflict), suggested=panel(accepted), review=panel(~accepted),
               coverage=float(accepted.mean()), contribution_order=list(EXPERTS.values()), alternate_recoveries=int((top3 & (pick!=y)).sum()),
               note='Ranked top three vs neighbour top three. Review disagreement or mixture score below 0.5. Scores are uncalibrated.')
    _rankings(output,model,val,qs,mixture,p,weights,choices,y,order,conflict,accepted)
    return dict(P19=p19,P20=p20,P26=p26)
