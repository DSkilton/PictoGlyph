"""Prepare explicit cohort review, and execute/queue the full development-only experiment plan."""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
from .research_story import read, dump, sha, freeze, verify_bundle
from .story_job import build


def template(snapshot, output):
    s=read(snapshot);records=s['records'];out=Path(output);out.mkdir(parents=True,exist_ok=False)
    with (out/'review-candidates.csv').open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['observation_id','revision','group','label','reviewer','evidence','source_sha256','crop_sha256','recorded_assertions']);w.writeheader()
        for r in records:
            w.writerow({'observation_id':r['id'],'revision':r['revision'],'group':'','label':'','reviewer':'','evidence':'','source_sha256':r['source_sha256'],'crop_sha256':r['crop_sha256'],'recorded_assertions':json.dumps(r.get('metadata_assertions',[]),ensure_ascii=False)})
    dump(out/'training-approval-TEMPLATE.json',{'training_approved':False,'groups_reviewed':False,'reserved_mmm_excluded':False,'reviewer':'','evidence':'','snapshot_sha256':sha(snapshot),'reviewed_sha256':'FILL_AFTER_REVIEW'})
    return {'status':'REVIEW_REQUIRED','observations':len(records),'note':'Review exact sign identities, rights for learning, and globally scoped groups; remove excluded rows. Do not treat unverified source labels as identities.'}


def plan(augmentation=False, optimizer_sweep=False):
    jobs=[('visual','learned_visual',False,'adamw',.001),('direct','direct_fusion',False,'adamw',.001),('gated','learned_fused',False,'adamw',.001)]
    if augmentation: jobs.extend([('gated-aug','learned_fused',True,'adamw',.001),('shuffled-aug','shuffled_context',True,'adamw',.001)])
    else:jobs.append(('shuffled','shuffled_context',False,'adamw',.001))
    if optimizer_sweep:
        for opt in ('adamw','adam','sgd','momentum','rmsprop'):
            for lr in (.0003,.001,.003):
                if opt=='adamw' and lr==.001:continue
                jobs.append((f'gated-opt-{opt}-{lr:g}','learned_fused',augmentation,opt,lr))
    return jobs


def prepare(split, output, device='cuda:0', epochs=40, augmentation=None, augmentation_approval=None, optimizer_sweep=False):
    report=verify_bundle(split)
    if report.get('kind')=='DEVELOPMENT_JOB':raise ValueError('Expected original frozen split')
    if report.get('unsupported',{}).get('validation',0):print('Warning: validation has unsupported classes; report them, do not silently exclude.')
    if bool(augmentation)!=bool(augmentation_approval):raise ValueError('Both augmentation vectors and approval are required')
    out=Path(output);out.mkdir(parents=True,exist_ok=False);jobs=[]
    for name,arm,aug,opt,lr in plan(bool(augmentation),optimizer_sweep):
        path=out/'jobs'/name;build(split,path,arm,device,epochs,augmentation if aug else None,augmentation_approval if aug else None,opt,lr);jobs.append({'name':name,'path':str(path.resolve()),'arm':arm,'augmentation':aug,'optimizer':opt,'learning_rate':lr})
    result={'status':'FROZEN_DEVELOPMENT_PLAN','split_summary_sha256':sha(Path(split)/'summary.json'),'jobs':jobs,'augmentation_available':bool(augmentation),'optimizer_sweep':optimizer_sweep};dump(out/'plan.json',result);return result


def execute(plan_path, queue=False):
    from .story_queue import run
    p=Path(plan_path);plan=read(p);result=[]
    if plan['status']!='FROZEN_DEVELOPMENT_PLAN':raise ValueError('Wrong plan')
    if queue:
        from .register_story_queue import register
        register(Path(__file__).with_name('experiment_registry.py'))
        from .experiment_queue import ExperimentQueue
        q=ExperimentQueue()
        previous={(j['kind'],j['spec']['inputs'].get('source')):j for j in q.list() if j['status'] in ('QUEUED','RUNNING','SUCCEEDED')}
    for j in plan['jobs']:
        path=Path(j['path']);bundle=verify_bundle(path)
        if bundle['parent_split_summary_sha256']!=plan['split_summary_sha256']:raise ValueError('Plan split mismatch')
        if queue:
            old=previous.get(('observation-learning',str(path.resolve())))
            item=old or q.submit('observation-learning',{'source':str(path)})
            result.append({'name':j['name'],'job_id':item['id'],'results':str(Path(item['directory'])/'results')})
        else:
            target=p.parent/'results'/j['name']
            if target.exists():raise FileExistsError(f'Existing result: {target}; inspect before rerunning')
            target.parent.mkdir(parents=True,exist_ok=True);run(path,target);result.append({'name':j['name'],'results':str(target.resolve())})
        print(result[-1],flush=True)
    dump(p.parent/'run-locations.json',result);return result


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='action',required=True)
    t=sub.add_parser('template');t.add_argument('--snapshot',type=Path,required=True);t.add_argument('--output',type=Path,required=True)
    f=sub.add_parser('freeze');
    for name in ('snapshot','reviewed','approval','output'):f.add_argument('--'+name,type=Path,required=True)
    q=sub.add_parser('plan');q.add_argument('--split',type=Path,required=True);q.add_argument('--output',type=Path,required=True);q.add_argument('--device',default='cuda:0');q.add_argument('--epochs',type=int,default=40);q.add_argument('--augmentation',type=Path);q.add_argument('--augmentation-approval',type=Path);q.add_argument('--optimizer-sweep',action='store_true')
    r=sub.add_parser('execute');r.add_argument('--plan',type=Path,required=True);r.add_argument('--queue',action='store_true');a=p.parse_args()
    if a.action=='template':result=template(a.snapshot,a.output)
    elif a.action=='freeze':result=freeze(a.snapshot,a.reviewed,a.approval,a.output)
    elif a.action=='plan':result=prepare(a.split,a.output,a.device,a.epochs,a.augmentation,a.augmentation_approval,a.optimizer_sweep)
    else:result=execute(a.plan,a.queue)
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
