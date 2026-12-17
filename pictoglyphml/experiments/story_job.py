"""Build one queue job from a reviewed frozen split, without copying the test partition."""
import argparse, shutil
from pathlib import Path
from .research_story import verify_bundle, read, dump, sha

def build(source,output,arm,device='cuda:0',epochs=40,augmentation=None,augmentation_approval=None,optimizer='adamw',lr=.001):
    source,output=Path(source),Path(output);report=verify_bundle(source)
    if report['status']!='FROZEN_GROUPED_SPLIT': raise ValueError('Expected original frozen split')
    if arm not in ('learned_visual','learned_fused','shuffled_context','direct_fusion','keras_fusion') or epochs<1: raise ValueError('Invalid job')
    if optimizer not in ('adamw','adam','sgd','momentum','rmsprop') or not 0<lr<1: raise ValueError('Invalid optimiser configuration')
    if arm=='keras_fusion' and (optimizer!='adamw' or lr!=.001): raise ValueError('Keras optimiser sweep not implemented')
    approval=read(source/'source-approval.json')
    if approval.get('training_approved') is not True: raise ValueError('No training approval')
    if augmentation:
        if not augmentation_approval: raise ValueError('Explicit augmentation approval required')
        aug_review=read(augmentation_approval)
        if aug_review.get('training_approved') is not True or aug_review.get('augmentation_sha256')!=sha(augmentation) or aug_review.get('development_sha256')!=sha(source/'development.json') or not all(str(aug_review.get(k,'')).strip() for k in ('reviewer','evidence')): raise ValueError('Augmentation approval mismatch')
    output.mkdir(parents=True,exist_ok=False)
    for name in ('development.json','development.csv','source-approval.json'):shutil.copyfile(source/name,output/name)
    if augmentation:
        shutil.copyfile(augmentation,output/'augmentation.npz'); shutil.copyfile(augmentation_approval,output/'augmentation-approval.json')
    dump(output/'development-approval.json',{'training_approved':True,'groups_reviewed':True,'reserved_test_excluded':True,'reviewer':approval['reviewer'],'evidence':approval['evidence'],'snapshot_sha256':sha(output/'development.json'),'cohort_sha256':sha(output/'development.csv'),'augmentation_sha256':sha(output/'augmentation.npz') if augmentation else None,'parent_split_summary_sha256':sha(source/'summary.json')})
    dump(output/'job.json',{'arm':arm,'device':device,'epochs':epochs,'optimizer':optimizer,'lr':lr});dump(output/'summary.json',{'status':'FROZEN_GROUPED_SPLIT','kind':'DEVELOPMENT_JOB','parent_split_summary_sha256':sha(source/'summary.json'),'files':{p.name:sha(p) for p in output.iterdir()}})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--arm',required=True);p.add_argument('--device',default='cuda:0');p.add_argument('--epochs',type=int,default=40);p.add_argument('--augmentation',type=Path);p.add_argument('--augmentation-approval',type=Path);p.add_argument('--optimizer',default='adamw');p.add_argument('--lr',type=float,default=.001);a=p.parse_args();build(a.source,a.output,a.arm,a.device,a.epochs,a.augmentation,a.augmentation_approval,a.optimizer,a.lr)
