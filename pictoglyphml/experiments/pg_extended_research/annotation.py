from __future__ import annotations

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.semi_supervised import LabelSpreading, LabelPropagation
from sklearn.metrics import f1_score

from .common import csv_write, json_write, read_csv, verify
from .geometry import representatives


def review_labels(rows, file, digest):
    verify(file,digest)
    by_id={r['id']:r for r in rows}
    result={}
    for r in read_csv(file):
        if r.get('decision','').strip().lower() != 'confirmed':
            continue
        identity=r.get('id','')
        if identity not in by_id or r.get('sha256','').lower()!=by_id[identity]['sha256']:
            raise ValueError(f'Confirmed review missing from training cohort or checksum differs: {identity}')
        if not r.get('reviewer','').strip() or not r.get('evidence','').strip() or not r.get('reviewed_label','').strip():
            raise ValueError(f'Confirmation requires reviewer, evidence and label: {identity}')
        if identity in result:
            raise ValueError('Repeated confirmed review; resolve competing assertions first.')
        result[identity]=r['reviewed_label'].strip()
    return result


def seeds(rows, x, budget, seed):
    if budget<2 or budget>=len(rows):
        raise ValueError('Review budget must be at least 2 and below training count.')
    labelled=[i for i,r in enumerate(rows) if r['label']]
    if len(labelled)<budget:
        raise ValueError('Simulated review needs enough known training labels.')
    indices=np.array(labelled)
    c=MiniBatchKMeans(n_clusters=budget,init='k-means++',n_init=5,random_state=seed,batch_size=min(4096,len(indices))).fit_predict(x[indices])
    reps=representatives(x[indices],c,per_cluster=1,max_total=budget)
    a=[int(indices[i]) for i,_,_ in reps]
    if len(a)<budget:
        a+=list(np.random.default_rng(seed+17).choice(sorted(set(labelled)-set(a)),budget-len(a),replace=False))
    b=np.random.default_rng(seed+1).choice(labelled,budget,replace=False).tolist()
    return {'representative':{rows[i]['id']:rows[i]['label'] for i in a},'random':{rows[i]['id']:rows[i]['label'] for i in b}}


def evaluate_candidates(rows, labels, probs, threshold):
    probs=np.asarray(probs,dtype=np.float64).copy()
    probs[~np.isfinite(probs).all(axis=1)]=0
    choice=np.argmax(probs,axis=1)
    confidence=probs[np.arange(len(probs)),choice]
    predicted=np.array(labels)[choice]
    true=np.array([r['label'] for r in rows])
    eligible=true!=''
    accepted=(confidence>=threshold)&(probs.sum(axis=1)>0)
    supported=eligible&np.isin(true,labels)
    denom=int(eligible.sum()); count=int((eligible&accepted).sum())
    return predicted,confidence,accepted,{'labelled_queries':denom,'supported_queries':int(supported.sum()),'accepted_labelled':count,'coverage_labelled':count/denom if denom else None,'accuracy_among_accepted_labelled':float(np.mean(predicted[eligible&accepted]==true[eligible&accepted])) if count else None,'all_labelled_accuracy_counting_abstentions_as_errors':float(np.mean((accepted&(predicted==true))[eligible])) if denom else None,'macro_f1_accepted':float(f1_score(true[eligible&accepted],predicted[eligible&accepted],average='macro',zero_division=0)) if count else None}


def propagate(out,tr,va,ref,query,args):
    if len(ref)>args.max_graph:
        raise ValueError('Graph cohort exceeds configured bound; reduce --max-train.')
    if args.reviews:
        if not args.reviews_sha256:
            raise ValueError('Review CSV checksum required.')
        review_sets={'reviewed':review_labels(tr,args.reviews,args.reviews_sha256)}
    else:
        if not args.simulated_review:
            raise ValueError('Provide a verified review CSV or explicitly select simulated review.')
        review_sets=seeds(tr,ref,args.review_budget,args.seed)
    reports=[]
    for arm,review in review_sets.items():
        vocab=sorted(set(review.values()))
        if len(vocab)<2:
            reports.append({'arm':arm,'status':'INSUFFICIENT_SEED_CLASSES','seed_labels':len(review)})
            continue
        lookup={l:i for i,l in enumerate(vocab)}
        y=np.array([lookup[review[r['id']]] if r['id'] in review else -1 for r in tr])
        for method in ('spreading','propagation'):
            cls=LabelSpreading if method=='spreading' else LabelPropagation
            options=dict(kernel='knn',n_neighbors=min(args.neighbours,len(ref)-1),max_iter=args.graph_iterations,n_jobs=args.cpu_threads)
            model=cls(**options).fit(ref,y)
            distributions=model.predict_proba(query)
            predicted,confidence,accepted,stats=evaluate_candidates(va,vocab,distributions,args.threshold)
            p=out/f'{arm}-{method}';p.mkdir()
            stats.update(arm=arm,method=method,seed_labels=len(review),seed_classes=len(vocab),threshold=args.threshold,iterations=int(model.n_iter_),simulated_review=not bool(args.reviews))
            json_write(p/'metrics.json',stats)
            reports.append(stats)
            csv_write(p/'seed_labels.csv',[{'id':r['id'],'sha256':r['sha256'],'label':review[r['id']],'basis':'confirmed_review' if args.reviews else 'simulation_from_catalogue_label'} for r in tr if r['id'] in review],['id','sha256','label','basis'])
            csv_write(p/'validation_predictions.csv',[{'id':r['id'],'sha256':r['sha256'],'expected':r['label'],'candidate':label if accept else '', 'score':float(score),'accepted':bool(accept),'training_approved':False} for r,label,score,accept in zip(va,predicted,confidence,accepted)],['id','sha256','expected','candidate','score','accepted','training_approved'])
            if args.reviews:
                unknown=np.flatnonzero(y<0)
                if len(unknown):
                    pred,conf,acc,_=evaluate_candidates([tr[i] for i in unknown],vocab,model.label_distributions_[unknown],args.threshold)
                    csv_write(p/'candidate_assertions.csv',[{'id':tr[i]['id'],'sha256':tr[i]['sha256'],'candidate_label':l if a else '', 'score':float(s),'status':'UNREVIEWED_CANDIDATE' if a else 'ABSTAIN','training_approved':False,'historical_relationship_verified':False} for i,l,s,a in zip(unknown,pred,conf,acc)],['id','sha256','candidate_label','score','status','training_approved','historical_relationship_verified'])
    json_write(out/'label_propagation_metrics.json',reports)
    return reports
