"""Freeze the selected MMM consistency models and evaluate the reserved source-document split."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from . import pg_augmentation_training as t
from . import pg_image_augmentation as a
from . import pg_multiple_prototypes as p
from . import pg_observation_learning as l
from . import pg_research_common as c
from . import pg_symbol_sets as h

SEEDS = (17,42,73)
SUPPORT = 10
MODALITIES = ('visual','fused')
GALLERY = 'pooled_gallery'


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def model_for(data, checkpoint, modality):
    state = torch.load(checkpoint,map_location=data.device,weights_only=True)
    expected = {'mode':'gated' if modality=='fused' else 'visual','classes':data.classes,'image_dim':data.x.shape[1],'metadata_dim':data.m.shape[1],'neighbour_dim':0}
    if any(state.get(k)!=v for k,v in expected.items()):
        raise ValueError('Checkpoint architecture or class mapping mismatch')
    model = l.ModalityFusionEncoder(state['image_dim'],state['metadata_dim'],0,len(data.classes),state['mode'],state['dimension']).to(data.device).eval().requires_grad_(False)
    model.load_state_dict(state['model'])
    return model


def prepare(cache, training, device, seeds=SEEDS, support=SUPPORT):
    data=c.load(SimpleNamespace(cache=cache,dataset=None,device=device))
    supports,matrices,previous,hashes=p.verify_inputs(data,training,seeds,[support])
    common=[i for i,name in enumerate(data.classes) if name in load_json(training/'configuration.json')['common_cohort_classes']]
    models={}; galleries={}
    for seed in seeds:
        groups=[(label,None,supports[seed][label][:support]) for label in range(len(data.classes))]
        for modality in MODALITIES:
            folder=training/f'seed-{seed}'/f'{modality}_consistency'; checkpoint=folder/'model.pt'
            model=model_for(data,checkpoint,modality)
            z=torch.as_tensor(matrices[seed,modality,GALLERY],device=data.device)
            scores,proto=p.score_groups(data,z,groups)
            p.verify_baseline(p.evaluate(data,scores,common),previous,seed,modality,GALLERY,support)
            with torch.no_grad():
                val=t.forward(model,data.x[data.n:],data.m[data.n:],data.m[data.n:].ne(0).any(1))['combined']
            if not torch.allclose(val,z[data.n:],atol=2e-5,rtol=2e-5):
                raise ValueError('Checkpoint does not reproduce saved validation vectors')
            proto_path=folder/GALLERY/f'support-{support}'/'symbol_embeddings.npz'
            with np.load(proto_path,allow_pickle=False) as saved:
                expected_rows=np.asarray([i for _,_,members in groups for i in members]); expected_classes=np.asarray([label for label,_,members in groups for _ in members])
                if saved['classes'].tolist()!=data.classes or not np.array_equal(saved['support_rows'],expected_rows) or not np.array_equal(saved['support_class'],expected_classes):
                    raise ValueError('Saved prototype membership differs')
                if not np.allclose(saved['vectors'],proto.cpu().numpy(),atol=2e-5,rtol=2e-5):
                    raise ValueError('Saved prototypes differ')
                galleries[seed,modality]=torch.as_tensor(saved['vectors'].copy(),device=data.device)
            hashes[str(checkpoint.relative_to(training))]=c.sha(checkpoint); hashes[str(proto_path.relative_to(training))]=c.sha(proto_path)
            models[seed,modality]=model
    rows,_vectors,_info=c.mmm_source(cache)
    test=sorted((r for r in rows if r['partition']=='test'),key=lambda r:r['sha256'])
    if not test:
        raise ValueError('No eligible reserved MMM test rows')
    return data,test,models,galleries,hashes


def specification(cache,data,test,hashes,seeds,support):
    import platform
    return {'status':'FROZEN_MMM_EVALUATION_PROTOCOL','training_approved':False,'seeds':list(seeds),'support':support,'modalities':list(MODALITIES),'gallery':GALLERY,'query':'original RGB only; reference-fitted metadata vocabulary; source style only where available','reference':data.n,'validation':len(data.rows)-data.n,'reserved_queries':len(test),'reserved_source_components':len({r['document_component'] for r in test}),'classes':data.classes,'metadata_vocabulary':data.info['metadata_vocabulary'],'split_sha256':c.sha(cache/'split.csv'),'embedding_profile_sha256':c.sha(cache/'embedding_profile.json'),'training_files':hashes,'implementation':{m.__name__:c.sha(m.__file__) for m in (a,c,h,l,p,t)},'evaluator_sha256':c.sha(__file__),'device':str(data.device),'torch':str(torch.__version__),'numpy':np.__version__,'python':platform.python_version(),'note':'Fixed visual and fused consistency models, pooled single prototypes, all three seeds. Source-document-disjoint reserved MMM rows, not independently verified artefact-disjoint or previously unseen to all earlier experiments. No tuning on reserved results.'}


def freeze(cache,training,output,device,seeds=SEEDS,support=SUPPORT):
    data,test,_,_,hashes=prepare(cache,training,device,seeds,support)
    output=Path(output)
    if output.exists(): raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    spec=specification(cache,data,test,hashes,seeds,support); c.write_json(output,spec)
    return spec


class QueryLocator(a.SourceLocator):
    def locate(self,row):
        if row['partition'] not in ('validation','test'): raise ValueError('Expected query partition')
        value=row.get('relative_path') or row.get('image_path') or row.get('path')
        if not value: raise ValueError('Missing query path')
        rel=Path(value.replace('\\','/'))
        if '..' in rel.parts: raise ValueError('Unsafe source path')
        found=self.verified([rel] if rel.is_absolute() else [root/rel for root in self.roots],row['sha256'])
        if found: return found
        if self.index is None:
            self.index=defaultdict(list)
            for root in self.roots[1:] or self.roots:
                for path in root.rglob('*'):
                    if path.is_file(): self.index[path.name].append(path)
        found=self.verified(self.index.get(rel.name,[]),row['sha256'])
        if found is None: raise ValueError(f'Cannot locate checksum-matched query {value}')
        return found


def encode_queries(rows,locator,encoder,batch_size):
    vectors=[]
    for start in range(0,len(rows),batch_size):
        images=[]
        for row in rows[start:start+batch_size]:
            path=locator.locate(row)
            with Image.open(path) as image:
                if image.getexif().get(274,1)!=1 or image.width*image.height>100_000_000: raise ValueError('Query orientation or pixel cap')
                images.append(image.convert('RGB'))
        z=a.normalise(encoder(images))
        if len(z)!=len(images): raise ValueError('Encoder row count mismatch')
        vectors.append(z)
        print(f'Encoded {min(start+batch_size,len(rows))}/{len(rows)} {rows[0]["partition"]} queries',flush=True)
    return np.vstack(vectors)


def metadata(data,rows):
    columns=[]
    for field,vocab in data.info['metadata_vocabulary'].items():
        values=np.asarray([row.get(field,'').strip() for row in rows]); columns.append((values[:,None]==np.asarray(vocab)[None,:]).astype(np.float32))
    return torch.as_tensor(np.concatenate(columns,1) if columns else np.zeros((len(rows),1),np.float32),device=data.device)


def evaluate(cache,training,frozen,output,image_root,device,batch_size=16,encoder=None):
    if batch_size<1: raise ValueError('Invalid batch size')
    spec=load_json(frozen); seeds=spec['seeds']; support=spec['support']
    data,test,models,galleries,hashes=prepare(cache,training,device,seeds,support)
    if spec!=specification(cache,data,test,hashes,seeds,support): raise ValueError('Frozen protocol or inputs changed')
    locator=QueryLocator(image_root)
    if encoder is None: encoder=a.FrozenImageEncoder(data.info,device)
    check_ids=np.linspace(data.n,len(data.rows)-1,min(32,len(data.rows)-data.n),dtype=int)
    check=encode_queries([data.rows[i] for i in check_ids],locator,encoder,batch_size)
    agreement=(check*data.x[check_ids].cpu().numpy()).sum(1)
    if float(agreement.min())<.9999: raise ValueError('Fresh image encoder does not reproduce development vectors; stop before test encoding')
    output=Path(output); output.mkdir(parents=True,exist_ok=False)
    c.write_json(output/'input_validation.json',{'freeze_sha256':c.sha(frozen),'development_reencoding_min_cosine':float(agreement.min()),'development_reencoding_mean_cosine':float(agreement.mean()),'development_reencoding_rows':len(check_ids),'batch_size':batch_size})
    raw=encode_queries(test,locator,encoder,batch_size); x=torch.as_tensor(raw,device=data.device); m=metadata(data,test)
    labels=[f"{r['script']}::{r['symbol_code']}" for r in test]; lookup={name:i for i,name in enumerate(data.classes)}; targets=torch.as_tensor([lookup.get(label,-1) for label in labels],device=data.device)
    results={}; metrics=[]
    for seed in seeds:
        results[str(seed)]={}
        for modality in MODALITIES:
            with torch.no_grad():
                model=models[seed,modality]; z=torch.cat([t.forward(model,x[i:i+batch_size],m[i:i+batch_size],m[i:i+batch_size].ne(0).any(1))['combined'] for i in range(0,len(test),batch_size)])
                scores=z@galleries[seed,modality].T
            result=h.conservative_metrics(scores,targets,list(range(len(data.classes))),labels)
            results[str(seed)][modality]=result;metrics.append(dict(seed=seed,modality=modality,**result))
            supported=targets>=0; safe=targets.clamp(min=0); correct=scores.gather(1,safe[:,None]); ranks=torch.where(supported,(scores>=correct-1e-7).sum(1),0).cpu().tolist()
            best=scores.argmax(1).cpu().tolist()
            with (output/f'seed-{seed}-{modality}-ranks.csv').open('x',newline='',encoding='utf-8') as stream:
                writer=csv.writer(stream);writer.writerow(['sha256','document_component','source_label','predicted','rank']);writer.writerows((r['sha256'],r['document_component'],label,data.classes[b],rank) for r,label,b,rank in zip(test,labels,best,ranks))
    aggregate={mod:{metric:float(np.mean([results[str(seed)][mod][metric] for seed in seeds])) for metric in ('top_1','top_5','top_10','mrr','macro_top_1')} for mod in MODALITIES}
    with (output/'metrics.csv').open('x',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(metrics[0]));writer.writeheader();writer.writerows(metrics)
    result={'status':'FROZEN_RESERVED_MMM_EVALUATION','training_approved':False,'freeze_sha256':c.sha(frozen),'reserved_queries':len(test),'source_components':spec['reserved_source_components'],'per_seed':results,'mean_across_seeds':aggregate,'notes':[spec['note'],'Unsupported classes count as misses. Conservative ranking counts tied scores against the target. Same queries across seeds; not independent replications. Freshly encoded original test crops; no new augmentation or training. No additional historical metadata claims. Near duplicates and actual artefact independence not independently verified.']}
    c.write_json(output/'summary.json',result);return result


def main():
    parser=argparse.ArgumentParser(description=__doc__); commands=parser.add_subparsers(dest='command',required=True)
    for name in ('freeze','evaluate'):
        q=commands.add_parser(name);q.add_argument('--cache',type=Path,required=True);q.add_argument('--training',type=Path,required=True);q.add_argument('--output',type=Path,required=True);q.add_argument('--device',default='cuda')
        if name=='evaluate':q.add_argument('--frozen',type=Path,required=True);q.add_argument('--image-root',type=Path,required=True);q.add_argument('--batch-size',type=int,default=16)
    args=parser.parse_args()
    result=freeze(args.cache,args.training,args.output,args.device) if args.command=='freeze' else evaluate(args.cache,args.training,args.frozen,args.output,args.image_root,args.device,args.batch_size)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
