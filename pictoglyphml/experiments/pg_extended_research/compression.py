from __future__ import annotations

import numpy as np

from .common import json_write, normalise
from .geometry import compare_geometry, pairwise_ranking, retrieval


def compress(out,tr,va,ref,query,args):
    baseline=pairwise_ranking(ref,query)
    report=[]
    for kind in ('float32','float16','int8'):
        scale=None
        if kind=='int8':
            scale=np.maximum(np.max(np.abs(ref),axis=0)/127,1e-10).astype(np.float32)
            a=np.clip(np.rint(ref/scale),-127,127).astype(np.int8)
            b=np.clip(np.rint(query/scale),-127,127).astype(np.int8)
            np.save(out/'int8_scale.npy',scale,allow_pickle=False)
        else:
            a=ref.astype(kind);b=query.astype(kind)
        np.save(out/f'{kind}_train.npy',a,allow_pickle=False)
        np.save(out/f'{kind}_validation.npy',b,allow_pickle=False)
        da=a.astype('float32')*(scale if scale is not None else 1)
        db=b.astype('float32')*(scale if scale is not None else 1)
        da,db=normalise(da),normalise(db)
        report.append({'format':kind,'raw_vector_bytes':a.nbytes+b.nbytes+(scale.nbytes if scale is not None else 0),**compare_geometry(ref,query,da,db,baseline,args.seed),**retrieval(da,db,tr,va)})
    json_write(out/'compression_metrics.json',report)
    return report
