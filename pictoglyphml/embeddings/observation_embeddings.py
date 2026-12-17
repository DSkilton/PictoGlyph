"""Encode eligible source sign crops, preserving observation revision and source coordinates."""
from __future__ import annotations
import argparse
import io
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from PIL import Image
from pictoglyphml.experiments import research_common as c
from pictoglyphml.experiments import observations as o

MODEL = 'google/siglip2-base-patch16-naflex'
REVISION = 'b53b807d3a2d5e2b3911292f2d69e5341cdc064c'


def eligible(observations):
    return [r for r in observations if r['geometry_eligible'] and r['partition'] != 'test']


def normalise(x):
    x=np.asarray(x,dtype=np.float32)
    if x.ndim!=2 or not np.isfinite(x).all() or np.any(np.linalg.norm(x,axis=1)==0):
        raise ValueError('Invalid image embedding')
    return x/np.linalg.norm(x,axis=1,keepdims=True)


class SiglipEncoder:
    def __init__(self, device):
        from transformers import AutoProcessor, Siglip2Model
        self.device=torch.device(device)
        self.processor=AutoProcessor.from_pretrained(MODEL,revision=REVISION)
        self.model=Siglip2Model.from_pretrained(MODEL,revision=REVISION,torch_dtype=torch.float16 if self.device.type=='cuda' else torch.float32).to(self.device).eval()

    def __call__(self, images):
        inputs={k:v.to(self.device) for k,v in self.processor(images=images,return_tensors='pt').items()}
        with torch.inference_mode():
            result=self.model.get_image_features(**inputs)
            result=result if torch.is_tensor(result) else result.pooler_output
        return normalise(result.float().cpu().numpy())


def encode(observations, encoder, output, batch_size, image_root):
    output=Path(output); root=Path(image_root).resolve()
    grouped=defaultdict(list)
    for obs in eligible(observations):
        grouped[obs['source_image']['image_path']].append(obs)
    if not grouped: raise ValueError('No geometrically eligible reference, validation or provisional observations')
    ids,vectors,records=[],[],[]
    for path, obs_group in sorted(grouped.items()):
        source=Path(path).resolve(strict=True)
        if not source.is_relative_to(root): raise ValueError(f'Source outside allowed image root: {source}')
        expected={r['source_image']['image_sha256'] for r in obs_group}
        if expected!={c.sha(source)}: raise ValueError(f'Source image checksum mismatch: {source}')
        with Image.open(source) as im:
            if im.width*im.height>100_000_000: raise ValueError(f'Image exceeds pixel cap: {source}')
            if im.getexif().get(274,1)!=1: raise ValueError('Source orientation needs review')
            im=im.convert('RGB')
            pending=[]
            for obs in obs_group:
                if im.size!=(int(obs['source_image']['width']),int(obs['source_image']['height'])): raise ValueError('Source dimensions changed')
                for sign in obs['occurrences']:
                    crop=im.crop(sign['bbox']); raw=io.BytesIO();crop.save(raw,format='PNG')
                    import hashlib
                    checksum=hashlib.sha256(raw.getvalue()).hexdigest()
                    pending.append((sign['occurrence_id'],crop,{'occurrence_id':sign['occurrence_id'],'observation_id':obs['observation_id'],'observation_revision':obs['revision_sha256'],'source_image_sha256':obs['source_image']['image_sha256'],'bbox':sign['bbox'],'crop_png_sha256':checksum}))
                    if len(pending)>=batch_size:
                        flush(pending,encoder,ids,vectors,records);pending=[]
            if pending: flush(pending,encoder,ids,vectors,records)
        print(f'Encoded {len(ids)} sign crops',flush=True)
    if len(set(ids))!=len(ids): raise ValueError('Repeated occurrence IDs')
    np.savez_compressed(output/'sign_vectors.npz',occurrence_id=np.asarray(ids),vectors=np.vstack(vectors))
    with (output/'crop_evidence.jsonl').open('x',encoding='utf-8') as f:
        for r in records:f.write(json.dumps(r)+'\n')
    return len(ids)


def flush(pending,encoder,ids,vectors,records):
    z=normalise(encoder([p[1] for p in pending]))
    if len(z)!=len(pending): raise ValueError('Encoder returned wrong number of vectors')
    ids.extend(p[0] for p in pending); vectors.append(z); records.extend(p[2] for p in pending)


def load(directory, export):
    directory=Path(directory); observations, manifest=o.load_export(export)
    profile=json.loads((directory/'embedding_profile.json').read_text())
    if profile['observations_sha256']!=manifest['observations_sha256'] or profile['vectors_sha256']!=c.sha(directory/'sign_vectors.npz') or profile['evidence_sha256']!=c.sha(directory/'crop_evidence.jsonl'):
        raise ValueError('Embedding profile does not match immutable observation export')
    with np.load(directory/'sign_vectors.npz',allow_pickle=False) as f:
        ids=f['occurrence_id'].tolist(); matrix=normalise(f['vectors'])
    wanted={s['occurrence_id']:(r,s) for r in eligible(observations) for s in r['occurrences']}
    if len(ids)!=len(matrix) or len(set(ids))!=len(ids) or set(ids)!=set(wanted): raise ValueError('Missing or unexpected sign embeddings')
    records=[json.loads(l) for l in (directory/'crop_evidence.jsonl').read_text().splitlines()]
    if len(records)!=len(ids) or {r['occurrence_id'] for r in records}!=set(ids): raise ValueError('Invalid crop evidence membership')
    for r in records:
        obs,sign=wanted[r['occurrence_id']]
        if r['observation_revision']!=obs['revision_sha256'] or r['source_image_sha256']!=obs['source_image']['image_sha256'] or r['bbox']!=sign['bbox']: raise ValueError('Crop evidence mismatch')
    parts={}
    for r in records:
        obs,_=wanted[r['occurrence_id']]; part=obs['partition']; h=r['crop_png_sha256']
        if part!='unassigned' and parts.setdefault(h,part)!=part: raise ValueError('Exact crop crosses partitions')
    return eligible(observations),dict(zip(ids,matrix)),profile


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--observations',type=Path,required=True);p.add_argument('--image-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='auto');p.add_argument('--batch-size',type=int,default=16)
    a=p.parse_args()
    if a.batch_size<1:p.error('Invalid batch size')
    obs,m=o.load_export(a.observations)
    device=a.device if a.device!='auto' else 'cuda' if torch.cuda.is_available() else 'cpu'
    a.output.mkdir(parents=True,exist_ok=False)
    n=encode(obs,SiglipEncoder(device),a.output,a.batch_size,a.image_root)
    import transformers
    c.write_json(a.output/'embedding_profile.json',{'model':MODEL,'revision':REVISION,'preprocessing':'original source-coordinate RGB crop, frozen SigLIP2 processor, L2 normalized pooled feature','observations_sha256':m['observations_sha256'],'vectors_sha256':c.sha(a.output/'sign_vectors.npz'),'evidence_sha256':c.sha(a.output/'crop_evidence.jsonl'),'implementation_sha256':c.sha(__file__),'torch':str(torch.__version__),'transformers':transformers.__version__,'device':device,'count':n,'test_vectors_excluded':True})

if __name__=='__main__':main()
