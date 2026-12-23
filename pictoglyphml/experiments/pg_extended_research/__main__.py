from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from threadpoolctl import threadpool_limits

from .common import fresh, load_release, json_write, run_config

MODULE='pictoglyphml.experiments.pg_extended_research'
OPTIMISERS=('adamw','adam','sgd','momentum','nag','rmsprop')


def csvints(value):
    result=[int(x) for x in value.split(',')]
    if not result or any(x<1 for x in result):
        raise argparse.ArgumentTypeError('Expected comma-separated positive integers.')
    return result


def csvfloats(value):
    result=[float(x) for x in value.split(',')]
    if not result or any(x<=0 for x in result):
        raise argparse.ArgumentTypeError('Expected comma-separated positive numbers.')
    return result


def base(p):
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--release-sha256',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed',type=int,default=17)
    p.add_argument('--cpu-threads',type=int,default=4)


def cache_args(p):
    base(p)
    p.add_argument('--vectors',type=Path,required=True)
    p.add_argument('--vectors-sha256',required=True)
    p.add_argument('--vector-index',type=Path)
    p.add_argument('--vector-index-sha256')
    p.add_argument('--cache-key',default='ids')
    p.add_argument('--manifest-key',choices=['id','sha256'],default='id')
    p.add_argument('--profile',required=True)
    p.add_argument('--max-npz-gib',type=float,default=1.)
    p.add_argument('--max-train',type=int,default=10000)
    p.add_argument('--max-validation',type=int,default=1000)
    p.add_argument('--analysis-only',action='store_true')


def vision_args(p):
    base(p)
    p.add_argument('--image-root',type=Path,required=True)
    p.add_argument('--cohort-seed',type=int,default=17)
    p.add_argument('--device',default='cpu')
    p.add_argument('--gpu-lock',type=Path,help='Existing shared GPU lock; required for CUDA.')
    p.add_argument('--epochs',type=int,default=20)
    p.add_argument('--patience',type=int,default=5)
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--size',type=int,default=96)
    p.add_argument('--embedding-dim',type=int,default=128)
    p.add_argument('--max-train',type=int,default=0,help='0 = all eligible training records')
    p.add_argument('--max-validation',type=int,default=0)
    p.add_argument('--weight-decay',type=float,default=.01)
    p.add_argument('--momentum',type=float,default=.9)
    p.add_argument('--pretrain-epochs',type=int,default=10)
    p.add_argument('--pretrain-lr',type=float,default=.001)
    p.add_argument('--mask-ratio',type=float,default=.5)
    p.add_argument('--gan-epochs',type=int,default=10)
    p.add_argument('--gan-lr',type=float,default=.0002)
    p.add_argument('--export-embeddings',action='store_true')


def parser():
    p=argparse.ArgumentParser(description='PictoGlyph opt-in post-freeze research suite (development data only)')
    sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('geometry');cache_args(q)
    q.add_argument('--dimensions',type=csvints,default=[512,256,128,64,32])
    q.add_argument('--clusters',type=csvints,default=[8,16,32,64])
    q.add_argument('--cluster-methods',nargs='+',choices=['kmeans','full-kmeans','dbscan'],default=['kmeans','dbscan'])
    q.add_argument('--eps',type=csvfloats,default=[.2,.4,.6])
    q.add_argument('--min-samples',type=int,default=5)
    q.add_argument('--dbscan-max',type=int,default=3000)
    q.add_argument('--silhouette-max',type=int,default=3000)
    q.add_argument('--representatives',type=int,default=3)
    q.add_argument('--max-representatives',type=int,default=250)
    q.add_argument('--image-root',type=Path)
    q=sub.add_parser('visualise');cache_args(q);q.add_argument('--visual-max',type=int,default=2000)
    q=sub.add_parser('propagate');cache_args(q)
    q.add_argument('--reviews',type=Path)
    q.add_argument('--reviews-sha256')
    q.add_argument('--simulated-review',action='store_true')
    q.add_argument('--review-budget',type=int,default=64)
    q.add_argument('--neighbours',type=int,default=12)
    q.add_argument('--graph-iterations',type=int,default=100)
    q.add_argument('--max-graph',type=int,default=10000)
    q.add_argument('--threshold',type=float,default=.85)
    q=sub.add_parser('compress');cache_args(q)
    q=sub.add_parser('probe');cache_args(q);q.add_argument('--regularisation',type=csvfloats,default=[.1,1.,10.]);q.add_argument('--max-iterations',type=int,default=300)
    q=sub.add_parser('vision');vision_args(q)
    q.add_argument('--optimiser',choices=OPTIMISERS,default='adamw')
    q.add_argument('--lr',type=float,default=.001)
    q.add_argument('--pretrain',choices=['none','masked','denoise','contrastive'],default='none')
    q.add_argument('--synthetic-fraction',type=float,default=0)
    q.add_argument('--allow-synthetic',action='store_true')
    q.add_argument('--prune-fraction',type=float,default=0)
    q.add_argument('--pause-file',type=Path,help='Request cooperative pause at the next completed training epoch.')
    q.add_argument('--resume',action='store_true',help='Resume an explicitly paused run from its last epoch.')
    q=sub.add_parser('matrix');vision_args(q)
    q.add_argument('--seeds',type=csvints,default=[17,42,73])
    q.add_argument('--adaptive-lrs',type=csvfloats,default=[.0003,.001])
    q.add_argument('--sgd-lrs',type=csvfloats,default=[.01,.03])
    q.add_argument('--optimisers',nargs='+',choices=OPTIMISERS,default=list(OPTIMISERS))
    q.add_argument('--include-pretraining',action='store_true')
    q.add_argument('--include-gan',action='store_true')
    q.add_argument('--include-pruning',action='store_true')
    q.add_argument('--execute',action='store_true',help='Otherwise write plan only.')
    q.add_argument('--max-runs',type=int,default=60)
    q=sub.add_parser('report');q.add_argument('--runs',type=Path,required=True);q.add_argument('--output',type=Path,required=True)
    return p


def lock_context(args):
    import fcntl
    from contextlib import contextmanager
    @contextmanager
    def guard():
        if not args.device.startswith('cuda'):
            yield;return
        if args.gpu_lock is None:
            raise ValueError('CUDA requires --gpu-lock matching the existing shared GPU lock.')
        path=args.gpu_lock.resolve()
        if not path.parent.is_dir():
            raise ValueError('GPU lock parent must already exist.')
        with path.open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            yield
    return guard()


def matrix(args,rows,out):
    common=[]
    for key in ('manifest','release_sha256','image_root','device','gpu_lock','epochs','patience','batch_size','workers','size','embedding_dim','cohort_seed','max_train','max_validation','weight_decay','momentum','pretrain_epochs','pretrain_lr','mask_ratio','gan_epochs','gan_lr','cpu_threads'):
        value=getattr(args,key)
        if value is not None:
            common.extend(['--'+key.replace('_','-'),str(Path(value).resolve() if isinstance(value,Path) else value)])
    if len(args.adaptive_lrs)!=len(args.sgd_lrs):
        raise ValueError('Give adaptive and SGD families the same number of candidate learning rates.')
    if len(set(args.seeds))!=len(args.seeds) or len(set(args.optimisers))!=len(args.optimisers) or len(set(args.adaptive_lrs))!=len(args.adaptive_lrs) or len(set(args.sgd_lrs))!=len(args.sgd_lrs):
        raise ValueError('Seeds, optimisers and learning-rate grids must be unique.')
    arms=[]
    for seed in args.seeds:
        for opt in args.optimisers:
            grid=args.sgd_lrs if opt in ('sgd','momentum','nag') else args.adaptive_lrs
            for lr in grid:
                arms.append((f'opt-{opt}-lr{lr:g}-s{seed}',seed,opt,lr,[]))
        base_lr=args.adaptive_lrs[0]
        if 'adamw' not in args.optimisers and (args.include_pretraining or args.include_gan or args.include_pruning):
            arms.append((f'baseline-adamw-lr{base_lr:g}-s{seed}',seed,'adamw',base_lr,[]))
        if args.include_pretraining:
            for name in ('masked','denoise','contrastive'):
                arms.append((f'ssl-{name}-s{seed}',seed,'adamw',base_lr,['--pretrain',name]))
        if args.include_gan:
            arms.append((f'gan-s{seed}',seed,'adamw',base_lr,['--allow-synthetic','--synthetic-fraction','.25']))
        if args.include_pruning:
            arms.append((f'prune-s{seed}',seed,'adamw',base_lr,['--prune-fraction','.3']))
    if len(arms)>args.max_runs:
        raise ValueError(f'{len(arms)} planned runs exceed --max-runs; raise deliberately or choose fewer arms.')
    plan=[]
    for name,seed,opt,lr,extra in arms:
        cmd=[sys.executable,'-B','-m',MODULE,'vision',*common,'--output',str(out/name),'--seed',str(seed),'--optimiser',opt,'--lr',str(lr),*extra]
        if args.export_embeddings:
            cmd.append('--export-embeddings')
        plan.append({'name':name,'argv':cmd})
    json_write(out/'plan.json',{'status':'PLANNED','runs':plan,'execution':args.execute,'reserved_test_evaluated':False,'selection':'Compare all development runs; choose configurations on validation only, then define a new prospective holdout.'})
    print(f'{len(plan)} planned new development runs: {out / "plan.json"}',flush=True)
    if not args.execute:
        return
    status=[]
    for job in plan:
        print('Starting',job['name'],flush=True)
        with (out/(job['name']+'.log')).open('x') as log:
            child=subprocess.run(job['argv'],stdout=log,stderr=subprocess.STDOUT)
        status.append({'name':job['name'],'exit_code':child.returncode});json_write(out/'matrix_status.json',status)
        if child.returncode:
            raise RuntimeError(f'{job["name"]} failed; inspect its log. No remaining runs started.')


def report(args):
    from .common import csv_write
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    rows=[]
    for f in sorted(args.runs.rglob('summary.json')):
        data=json.loads(f.read_text())
        if data.get('status')!='COMPLETED_DEVELOPMENT' or data.get('reserved_test_evaluated') is not False:
            continue
        rows.append({'run':str(f.parent.relative_to(args.runs)),**{k:v for k,v in data.items() if k!='metrics'},**data['metrics']})
    if not rows:
        raise ValueError('No completed development summaries found.')
    csv_write(out/'vision_runs.csv',rows,sorted({k for r in rows for k in r}))
    pruned=[]
    for r in rows:
        f=args.runs/r['run']/'pruning.json'
        if f.is_file():
            p=json.loads(f.read_text()); pruned.append({'run':r['run'],'release_sha256':r['release_sha256'],'seed':r['seed'],'requested_fraction':r['prune_fraction'],'actual_zero_fraction':p['fraction_zero'],'before_top1':p['before']['top1'],'after_top1':p['after']['top1'],'before_mrr':p['before']['mrr'],'after_mrr':p['after']['mrr'],'dense_checkpoint_bytes':p['dense_checkpoint_bytes'],'pruned_dense_checkpoint_bytes':p['pruned_dense_checkpoint_bytes']})
    if pruned:
        csv_write(out/'pruning_runs.csv',pruned,list(pruned[0]))
    import collections,statistics
    grouped=collections.defaultdict(list)
    grouping_fields=('experiment_signature','release_sha256','cohort_sha256','optimiser','pretrain','pretrain_epochs','synthetic_fraction','gan_epochs','prune_fraction','weight_decay','lr')
    for r in rows:
        grouped[tuple(r[k] for k in grouping_fields)].append(r)
    summary=[]
    for key,rs in grouped.items():
        if len({r['seed'] for r in rs})!=len(rs):
            raise ValueError('Repeated seed/configuration; use separate reports for repeated experiments.')
        item={**dict(zip(grouping_fields,key)),'seeds':len(rs)}
        for metric in ['top1','top5','mrr','macro_f1_supported','loss_supported','wall_seconds']:
            vals=[r[metric] for r in rs];item[metric+'_mean']=statistics.mean(vals);item[metric+'_sd']=statistics.stdev(vals) if len(vals)>1 else None
        summary.append(item)
    csv_write(out/'vision_groups.csv',summary,sorted({k for r in summary for k in r}))
    json_write(out/'summary.json',{'status':'DEVELOPMENT_ONLY','run_count':len(rows),'groups':summary,'note':'Keep optimiser, learning rate, pretrain/synthetic settings, seed and release fixed for paired comparisons; no independent confirmation.'})


def main(argv=None):
    args=parser().parse_args(argv)
    if args.command=='report':
        return report(args)
    if args.cpu_threads<1:
        raise ValueError('CPU threads must be positive.')
    if args.command=='probe' and args.analysis_only:
        raise ValueError('Classifier probe requires training approval.')
    if args.command=='propagate' and (not 0<=args.threshold<=1 or args.neighbours<1 or args.graph_iterations<1 or args.analysis_only):
        raise ValueError('Propagation requires a training-approved release, valid threshold and neighbours.')
    if args.command=='geometry' and (args.dbscan_max<3 or args.silhouette_max<3 or args.min_samples<2 or args.representatives<1 or args.max_representatives<1):
        raise ValueError('Invalid bounded clustering settings.')
    rows=load_release(args.manifest,args.release_sha256,getattr(args,'analysis_only',False))
    if args.command=='vision' and args.resume:
        out=args.output.resolve()
        if out.is_relative_to(args.manifest.resolve().parent):
            raise ValueError('Output must be outside release directory.')
        previous=json.loads((out/'status.json').read_text())
        if previous['status']!='PAUSED' or not list(out.glob('*-latest.pt')):
            raise ValueError('Only cooperatively paused runs can be resumed.')
        if args.pause_file and args.pause_file.exists():
            raise ValueError('Remove the pause file before resuming.')
        from .common import environment
        config=json.loads((out/'configuration.json').read_text())
        current={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
        ignored={'resume','pause_file','gpu_lock','device'}
        if any(config.get(k)!=v for k,v in current.items() if k not in ignored) or environment()['code_sha256']!=config['code_sha256']:
            raise ValueError('Resume configuration or code differs.')
        if str(config['device']).split(':')[0]!=args.device.split(':')[0]:
            raise ValueError('Resume must use the same device type.')
    else:
        out=fresh(args.output,args.manifest)
        run_config(args,out,{'release_sha256':args.release_sha256,'development_rows':sum(r['partition']!='test' for r in rows)})
    try:
        with threadpool_limits(limits=args.cpu_threads):
            if args.command=='matrix':
                matrix(args,rows,out)
            elif args.command=='vision':
                from .vision import train
                from .checkpoint import TrainingPaused
                with lock_context(args):
                    json_write(out/'status.json',{'status':'RUNNING','reserved_test_evaluated':False})
                    try:
                        train(rows,args,out)
                    except TrainingPaused as exc:
                        json_write(out/'status.json',{'status':'PAUSED','reason':str(exc),'reserved_test_evaluated':False})
                        print(str(exc),flush=True)
                        return
            else:
                from .cache import cohort
                from .common import csv_write
                tr,va,ref,query,audit=cohort(args,rows)
                json_write(out/'cohort.json',audit)
                csv_write(out/'cohort.csv',tr+va,['id','sha256','group','partition','label','script','collection'])
                if args.command=='geometry':
                    from .geometry import projections,clusters
                    projections(out,tr,va,ref,query,args)
                    clusters(out,tr,ref,args)
                elif args.command=='visualise':
                    from .visualisation import run
                    run(out,tr,ref,args)
                elif args.command=='propagate':
                    from .annotation import propagate
                    propagate(out,tr,va,ref,query,args)
                elif args.command=='probe':
                    from .probe import probe
                    probe(out,tr,va,ref,query,args)
                elif args.command=='compress':
                    from .compression import compress
                    compress(out,tr,va,ref,query,args)
        json_write(out/'status.json',{'status':'PLANNED' if args.command=='matrix' and not args.execute else 'COMPLETED','reserved_test_evaluated':False})
    except BaseException as exc:
        json_write(out/'status.json',{'status':'FAILED','error':str(exc),'reserved_test_evaluated':False})
        raise


if __name__=='__main__':
    main()
