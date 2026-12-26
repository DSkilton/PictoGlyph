"""Freeze a completed development run, then score its fixed models on reserved observations."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from . import observations as o
from pictoglyphml.embeddings import observation_embeddings as e
from . import observation_features as f
from . import observation_learning as l
from . import research_common as c
from . import release as r

MODELS={'visual':'visual','context':'context','joint_mean':'joint'}


def read_json(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def fingerprints(run, seeds):
    paths=[run/'configuration.json',run/'vector_index.json',run/'summary.json']
    for seed in seeds:
        for name in MODELS: paths.extend([run/f'seed-{seed}'/name/'best.pt',run/f'seed-{seed}'/name/'result.json'])
    return {str(p.relative_to(run)):c.sha(p) for p in paths}


def freeze(run, release, embeddings, output):
    config=read_json(run/'configuration.json');args=config['arguments'];seeds=args['seeds']
    if args.get('fixed_budget') or args.get('baseline_only'): raise ValueError('Expected a completed early-stopped learned development run')
    obs,vectors,profile=e.load(embeddings,release);index=read_json(run/'vector_index.json')
    all_obs,manifest=o.load_export(release)
    if not manifest.get('review_gate_passed') or any(x['grouping_status']!='REVIEWED' for x in all_obs): raise ValueError('Use a reviewed release')
    if profile!=config['profile'] or config['relevance_sha256']!=c.sha(release/'development_relevance.csv'): raise ValueError('Development input fingerprints do not match')
    expected=sorted(obs,key=lambda x:(x['partition']!='reference',x['observation_id']))
    if [(x['observation_id'],x['revision_sha256'],x['partition']) for x in index]!=[(x['observation_id'],x['revision_sha256'],x['partition']) for x in expected]: raise ValueError('Development vector order or revisions mismatch')
    rel=l.validate_relevance(expected,c.read_csv(release/'development_relevance.csv'))
    if any(x['relevance']!=rel[x['observation_id']] for x in index): raise ValueError('Development relevance mismatch')
    for name, path in (('observation_features.py', Path(f.__file__)), ('observation_learning.py', Path(l.__file__)), ('embeddings/observation_embeddings.py', Path(e.__file__))):
        if config['implementation_sha256'].get(name)!=c.sha(path): raise ValueError(f'Development code changed: {name}')
    payload={'release_sha256':c.sha(release/'manifest.json'),'development_profile_sha256':c.sha(embeddings/'embedding_profile.json'),'test_relevance_sha256':c.sha(release/'test_relevance.csv'),'run_files':fingerprints(run,seeds),'seeds':seeds,'late_weight':args['late_weight'],'evaluation_code_sha256':c.sha(__file__),'note':'All listed seeds and three models frozen before test scoring; no model selection on test.'}
    if Path(output).exists(): raise FileExistsError(output)
    c.write_json(output,payload);return payload


def evaluate(run, release, embeddings, frozen, output, image_root, device, batch_size, encoder=None):
    spec=read_json(frozen);config=read_json(run/'configuration.json')
    if spec['evaluation_code_sha256']!=c.sha(__file__) or spec['run_files']!=fingerprints(run,spec['seeds']) or spec['release_sha256']!=c.sha(release/'manifest.json') or spec['development_profile_sha256']!=c.sha(embeddings/'embedding_profile.json') or spec['test_relevance_sha256']!=c.sha(release/'test_relevance.csv'): raise ValueError('Frozen evaluation fingerprint changed')
    for name, path in (('observation_features.py', Path(f.__file__)), ('observation_learning.py', Path(l.__file__)), ('embeddings/observation_embeddings.py', Path(e.__file__))):
        if config['implementation_sha256'].get(name)!=c.sha(path): raise ValueError(f'Development code changed: {name}')
    dev,dev_vectors,profile=e.load(embeddings,release);all_obs,manifest=o.load_export(release)
    if not manifest.get('review_gate_passed'): raise ValueError('Release review gate required')
    ref=sorted([x for x in dev if x['partition']=='reference'],key=lambda x:x['observation_id']);test=sorted([x for x in all_obs if x['partition']=='test'],key=lambda x:x['observation_id'])
    if not ref or not test or any(not x['geometry_eligible'] or x['grouping_status']!='REVIEWED' for x in test): raise ValueError('Missing reviewed test observations')
    ref_rel={x['observation_id']:x['parallel_group'] for x in c.read_csv(release/'development_relevance.csv')}
    test_rel={}
    for x in c.read_csv(release/'test_relevance.csv'):
        if x['observation_id'] in test_rel or not all(x.get(k,'').strip() for k in r.REL_FIELDS): raise ValueError('Duplicate or incomplete held-out relevance')
        test_rel[x['observation_id']]=x['parallel_group']
    if set(test_rel)!={x['observation_id'] for x in test}: raise ValueError('Test relevance membership mismatch')
    shared,individual=f.fit(ref)
    if shared.profile()!=config['shared_encoder'] or individual.profile()!=config['individual_encoder']: raise ValueError('Reference feature fit differs from frozen configuration')
    if encoder is None:
        import transformers
        if profile.get('model')!=e.MODEL or profile.get('revision')!=e.REVISION or profile.get('transformers')!=transformers.__version__ or profile.get('torch')!=str(torch.__version__) or torch.device(device).type!=torch.device(profile['device']).type: raise ValueError('Use the same frozen visual model, package versions and device type as development')
        encoder=e.SiglipEncoder(device)
    output=r.fresh(output,release,embeddings,run,image_root);te=output/'test_embeddings';te.mkdir()
    # Only in-memory selection for the existing crop encoder; original test partition/revisions remain frozen.
    e.encode([dict(x,partition='unassigned') for x in test],encoder,te,batch_size,image_root)
    evidence=list(r.jsonl(te/'crop_evidence.jsonl'));dev_hashes={x['crop_png_sha256'] for x in r.jsonl(embeddings/'crop_evidence.jsonl')}
    if any(x['crop_png_sha256'] in dev_hashes for x in evidence): raise ValueError('Exact held-out crop appears in development; stop evaluation')
    with np.load(te/'sign_vectors.npz',allow_pickle=False) as z: test_vectors=dict(zip(z['occurrence_id'].tolist(),e.normalise(z['vectors'])))
    c.write_json(te/'embedding_profile.json',{'source_release_sha256':spec['release_sha256'],'frozen_development_profile':profile,'vectors_sha256':c.sha(te/'sign_vectors.npz'),'evidence_sha256':c.sha(te/'crop_evidence.jsonl'),'test_only':True})
    obs=ref+test;groups=[ref_rel[x['observation_id']] for x in ref]+[test_rel[x['observation_id']] for x in test];n=len(ref)
    data=[f.arrays(x,dev_vectors if i<n else test_vectors,shared,individual) for i,x in enumerate(obs)]
    baseline={};raw={k:l.raw_vectors(data,k) for k in ('visual','metadata','layout','context')};scores={k:z[n:]@z[:n].T for k,z in raw.items()};w=spec['late_weight'];scores['late_raw']=(1-w)*scores['visual']+w*scores['context']
    for k,s in scores.items():
        baseline[k]=l.ranking(s,groups[:n],groups[n:]);l.record_rankings(output/f'baseline_{k}_rankings.jsonl',s,obs,groups,n)
    c.write_json(output/'baseline.json',baseline);results=[]
    for seed in spec['seeds']:
        directory=output/f'seed-{seed}';directory.mkdir();result={};scores={}
        for name,mode in MODELS.items():
            x,m,s=data[0];model=l.ObservationEncoder(x.shape[1],m.shape[1],len(s),len(set(groups[:n])),mode).to(device)
            model.load_state_dict(torch.load(run/f'seed-{seed}'/name/'best.pt',map_location=device,weights_only=True)['model']);z=l.infer(model,data,device,batch_size);scores[name]=z[n:]@z[:n].T
        scores['late']=(1-w)*scores['visual']+w*scores['context']
        for name,s in scores.items():
            result[name]=l.ranking(s,groups[:n],groups[n:]);l.record_rankings(directory/f'{name}_rankings.jsonl',s,obs,groups,n)
        c.write_json(directory/'comparison.json',result);results.append(result)
    c.summarise(output,results);c.write_json(output/'evaluation_manifest.json',{'freeze_sha256':c.sha(frozen),'reference':n,'test':len(test),'baseline':baseline,'note':'Held-out evaluation of fixed models; do not select or retune using these scores.'});return results


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    for name in ('freeze','evaluate'):
        q=sub.add_parser(name)
        for field in ('run','release','embeddings','output'):q.add_argument('--'+field,type=Path,required=True)
        if name=='evaluate':
            q.add_argument('--frozen',type=Path,required=True);q.add_argument('--image-root',type=Path,required=True);q.add_argument('--device',default='cpu');q.add_argument('--batch-size',type=int,default=16)
    a=p.parse_args()
    if a.command=='freeze':freeze(a.run,a.release,a.embeddings,a.output)
    else:evaluate(a.run,a.release,a.embeddings,a.frozen,a.output,a.image_root,a.device,a.batch_size)

if __name__=='__main__':main()
