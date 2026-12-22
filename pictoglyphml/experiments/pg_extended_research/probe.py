from __future__ import annotations

import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, balanced_accuracy_score

from .common import csv_write, json_write
from .geometry import retrieval


def probe(out,tr,va,ref,query,args):
    eligible=np.array([bool(r['label']) for r in tr])
    labels=np.array([r['label'] for r in tr])
    truth=np.array([r['label'] for r in va])
    if len(set(labels[eligible]))<2:
        raise ValueError('At least two known training classes are required.')
    if args.max_iterations<1 or len(set(args.regularisation))!=len(args.regularisation):
        raise ValueError('Use distinct regularisation settings and a positive iteration budget.')
    report=[]
    for c in args.regularisation:
        start=time.perf_counter()
        model=LogisticRegression(C=c,max_iter=args.max_iterations,random_state=args.seed)
        model.fit(ref[eligible],labels[eligible])
        probs=model.predict_proba(query)
        ranking=model.classes_[np.argsort(-probs,axis=1,kind='stable')]
        matches=(ranking==truth[:,None]) & (truth[:,None]!='')
        rank=np.where(matches.any(axis=1),matches.argmax(axis=1)+1,0)
        supported=rank>0
        metrics={'C':c,'queries':len(rank),'supported':int(supported.sum()),'top1':float(np.mean(rank==1)),'top5':float(np.mean((rank>0)&(rank<=5))),'top10':float(np.mean((rank>0)&(rank<=10))),'mrr':float(np.mean(np.divide(1.,rank,out=np.zeros(len(rank)),where=rank>0))),'macro_f1_supported':float(f1_score(truth[supported],ranking[supported,0],average='macro',zero_division=0)) if supported.any() else None,'balanced_accuracy_supported':float(balanced_accuracy_score(truth[supported],ranking[supported,0])) if supported.any() else None,'seconds':time.perf_counter()-start,'iterations':int(model.n_iter_.max())}
        report.append(metrics)
        csv_write(out/f'probe-C{c:g}-predictions.csv',[{'id':r['id'],'expected':r['label'],'candidate':p,'rank':int(n)} for r,p,n in zip(va,ranking[:,0],rank)],['id','expected','candidate','rank'])
    json_write(out/'probe_metrics.json',{'profile':args.profile,'nearest_neighbour':retrieval(ref,query,tr,va),'linear_probe':report,'note':'Fixed cached representations; train-fitted logistic classifier, validation-only evaluation. Pair identical cohorts across encoders. No fine-tuning or reserved test.'})
    return report
