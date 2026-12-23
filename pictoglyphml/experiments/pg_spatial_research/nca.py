from __future__ import annotations

import argparse
import fcntl
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

from ..pg_extended_research.common import json_write, load_release, sampled, sha


def plan(args):
    out=args.output.resolve()
    if out.is_relative_to(args.manifest.resolve().parent) or out.is_relative_to(args.image_root.resolve()):
        raise ValueError('Output must be separate from release data.')
    if not args.image_root.is_dir() or not args.gpu_lock.is_file():
        raise ValueError('Existing image root and shared GPU lock required.')
    rows=load_release(args.manifest,args.release_sha256)
    cohort={p:[{k:r[k] for k in ('id','group','partition','sha256','image_path')} for r in sampled([r for r in rows if r['partition']==p],limit,seed)]
            for p,limit,seed in [('train',args.max_train,2026),('validation',args.max_validation,2027)]}
    out.mkdir(parents=True,exist_ok=False)
    json_write(out/'cohort.json',cohort)
    jobs=[{'name':f'{model}-steps{steps}-s{seed}','model':model,'steps':steps,'seed':seed}
          for model,steps in [('cnn',1),('grid',8),('nca',8),('nca',16)] for seed in (17,42,73)]
    settings={k:str(v.resolve()) if isinstance(v,Path) else v for k,v in vars(args).items() if k not in ('command','output')}
    code={p.name:sha(p) for p in sorted(Path(__file__).parent.glob('*.py'))}
    json_write(out/'plan.json',{'jobs':jobs,'settings':settings,'code':code,'cohort_sha256':sha(out/'cohort.json'),
                                'counts':{p:len(rs) for p,rs in cohort.items()},'reserved_excluded':sum(r['partition']=='test' for r in rows),
                                'reserved_test_evaluated':False})
    print(f'{len(jobs)} planned restoration runs; cohort {len(cohort["train"]):,} train, {len(cohort["validation"]):,} validation',flush=True)


def state(out,name):
    p=out/name
    if not p.exists():
        return 'PENDING'
    if not (p/'status.json').exists():
        return 'INCOMPLETE'
    result=json.loads((p/'status.json').read_text())['status']
    if result=='COMPLETED':
        summary=json.loads((p/'summary.json').read_text())
        if summary.get('status')!='COMPLETED_DEVELOPMENT' or summary.get('reserved_test_evaluated') is not False:
            return 'INCOMPLETE'
    return result


def status(out):
    plan=json.loads((out/'plan.json').read_text())
    rows=[{'name':j['name'],'status':state(out,j['name'])} for j in plan['jobs']]
    return {'counts':dict(Counter(r['status'] for r in rows)),'jobs':rows,'reserved_test_evaluated':False}


def acquire(lock,pause):
    while not pause.exists():
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            time.sleep(10)
    return False


def run(args):
    out=args.output.resolve()
    payload=json.loads((out/'plan.json').read_text())
    pause=out/'PAUSE'
    with (out/'.queue.lock').open('a') as queue:
        fcntl.flock(queue,fcntl.LOCK_EX|fcntl.LOCK_NB)
        after=args.after_queue.resolve() if args.after_queue else None
        if after:
            if after==out or not (after/'plan.json').is_file():
                raise ValueError('Invalid predecessor queue')
            from ..pg_extended_research.marathon import status as marathon_status
            print('Waiting for full Hiragana marathon to complete',flush=True)
            with (after/'.queue.lock').open('a') as wait:
                if not acquire(wait,pause):
                    return
                summary=marathon_status(after)['counts']
                if set(summary)!={'COMPLETED'}:
                    raise RuntimeError(f'Predecessor not completed: {summary}. Resume it before starting restoration.')
        gpu=Path(payload['settings']['gpu_lock'])
        if not gpu.is_file():
            raise ValueError('Shared GPU lock disappeared')
        with gpu.open('a') as lock:
            if args.device.startswith('cuda') and not acquire(lock,pause):
                return
            started=0
            for job in payload['jobs']:
                if pause.exists() or (args.limit is not None and started>=args.limit):
                    break
                current=state(out,job['name'])
                if current=='COMPLETED':
                    continue
                if current not in ('PENDING','PAUSED'):
                    raise RuntimeError(f'Inspect {job["name"]}: {current}')
                cmd=[sys.executable,'-B','-u','-m','pictoglyphml.experiments.pg_spatial_research.restore',
                     '--plan',str(out/'plan.json'),'--job',job['name'],'--device',args.device]
                if current=='PAUSED':
                    cmd.append('--resume')
                print(job['name'],current,flush=True)
                with (out/(job['name']+'.log')).open('a') as log:
                    result=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
                started+=1
                progress=status(out);json_write(out/'progress.json',progress)
                if result.returncode or state(out,job['name']) not in ('COMPLETED','PAUSED'):
                    raise RuntimeError(f'Job failed: {job["name"]}')
                if state(out,job['name'])=='PAUSED':
                    break


def main():
    p=argparse.ArgumentParser(description='Controlled synthetic glyph restoration experiments')
    sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('plan')
    q.add_argument('--manifest',type=Path,required=True)
    q.add_argument('--release-sha256',required=True)
    q.add_argument('--image-root',type=Path,required=True)
    q.add_argument('--gpu-lock',type=Path,required=True)
    q.add_argument('--max-train',type=int,default=10000)
    q.add_argument('--max-validation',type=int,default=2000)
    q.add_argument('--size',type=int,default=64)
    q.add_argument('--epochs',type=int,default=12)
    q.add_argument('--patience',type=int,default=4)
    q.add_argument('--batch-size',type=int,default=32)
    q.add_argument('--workers',type=int,default=2)
    q.add_argument('--cpu-threads',type=int,default=4)
    q=sub.add_parser('run')
    q.add_argument('--device',default='cuda')
    q.add_argument('--after-queue',type=Path)
    q.add_argument('--limit',type=int)
    sub.add_parser('status')
    for q in sub.choices.values():
        q.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.command=='plan':
        if min(args.max_train,args.max_validation,args.epochs,args.patience,args.batch_size,args.cpu_threads)<1 or args.workers<0 or args.size<16:
            p.error('Invalid experiment bounds')
        plan(args)
    elif args.command=='run':
        if args.limit is not None and args.limit<1:
            p.error('Limit must be positive')
        run(args)
    else:
        print(json.dumps(status(args.output.resolve()),indent=2))


if __name__=='__main__':
    main()
