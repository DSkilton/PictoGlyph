"""Allowlisted research feature encoding; identifiers and catalogue labels never enter vectors."""
import numpy as np
from . import pg_observations as o

# Free text, human names, sign IDs and operational fields are deliberately not encoded.
# Trade-route assertions are audited but not encoded in this version.
CAT=tuple(f for f in o.CATEGORICAL if f!='trade_routes')
NUM=o.NUMERIC


def value(meta,field):
    a=meta.get(field,{})
    if a.get('status') not in ('VERIFIED','SOURCE_RECORDED'):return None
    v=a.get('value')
    if field in CAT:
        return v.strip() if isinstance(v,str) and v.strip() else None
    if type(v) not in (int,float) or not np.isfinite(v):return None
    if field=='latitude' and not -90<=v<=90:return None
    if field=='longitude' and not -180<=v<=180:return None
    return float(v)


class MetadataEncoder:
    def __init__(self,metadata):
        self.vocab={f:sorted({v for m in metadata if (v:=value(m,f)) is not None}) for f in CAT}
        self.stats={}
        for f in NUM:
            vals=[v for m in metadata if (v:=value(m,f)) is not None]
            if vals:self.stats[f]=[float(np.mean(vals)),max(float(np.std(vals)),1.0)]
        self.dimension=sum(len(v)+1 for v in self.vocab.values() if v)+2*len(self.stats) or 1

    def transform(self,meta):
        out=[]
        for f,vs in self.vocab.items():
            if vs:
                v=value(meta,f);out.extend([float(v==x) for x in vs]);out.append(float(v in vs))
        for f,(mean,scale) in self.stats.items():
            v=value(meta,f);out.extend([0. if v is None else float(np.clip((v-mean)/scale,-10,10)),float(v is not None)])
        return np.asarray(out or [0.],dtype=np.float32)

    def profile(self):return {'vocabulary':self.vocab,'numeric_mean_scale':self.stats,'dimension':self.dimension}


def layout(obs,sign):
    # Relative to the bounding extent of the inscription, not whole artefact dimensions.
    boxes=np.asarray([s['bbox'] for s in obs['occurrences']],dtype=np.float32)
    lo=boxes[:,:2].min(0);hi=boxes[:,2:].max(0);scale=np.maximum(hi-lo,1)
    b=np.asarray(sign['bbox'],dtype=np.float32)
    return np.concatenate(((b[:2]+b[2:])/2/scale-lo/scale,(b[2:]-b[:2])/scale)).astype(np.float32)


def fit(observations):
    return MetadataEncoder([r['metadata'] for r in observations]),MetadataEncoder([s['metadata'] for r in observations for s in r['occurrences']])


def arrays(obs,vectors,shared,individual):
    x=np.stack([vectors[s['occurrence_id']] for s in obs['occurrences']])
    m=np.stack([np.concatenate((individual.transform(s['metadata']),layout(obs,s))) for s in obs['occurrences']])
    return x,m,shared.transform(obs['metadata'])


def pooled(x):
    v=x.mean(0) if x.ndim==2 else x;return v/max(np.linalg.norm(v),1e-12)
