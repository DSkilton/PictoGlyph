"""Run a frozen development bundle with exclusive local CUDA access through the experiment queue."""
from __future__ import annotations
import argparse, json, os, subprocess, sys
from pathlib import Path
from .research_story import verify_bundle, sha


def run(source, output):
    import fcntl
    root=Path(source); report=verify_bundle(root); config=json.loads((root/'job.json').read_text())
    if sha(root/'job.json') != report['files'].get('job.json'): raise ValueError('Job configuration not frozen')
    if config['arm'] not in ('learned_visual','learned_fused','shuffled_context','direct_fusion','keras_fusion'): raise ValueError('Unknown model arm')
    device=config.get('device','cuda:0')
    if device not in ('cuda','cuda:0','cpu'): raise ValueError('Use cuda:0 or explicit cpu')
    lock=Path.home()/'.local/state/pictoglyph/gpu0.lock'; lock.parent.mkdir(parents=True,exist_ok=True)
    with lock.open('a') as f:
        if device.startswith('cuda'): fcntl.flock(f,fcntl.LOCK_EX)
        module='keras_fusion' if config['arm']=='keras_fusion' else 'observation_downstream'
        args=[sys.executable,'-B','-u','-m','pictoglyphml.experiments.'+module,'--snapshot',str(root/'development.json'),'--cohort',str(root/'development.csv'),'--approval',str(root/'development-approval.json'),'--output',str(output),'--device',device,'--arms',config['arm'],'--epochs',str(config.get('epochs',40)),'--tensorboard']
        if config['arm']!='keras_fusion': args+=['--optimizer',config.get('optimizer','adamw'),'--lr',str(config.get('lr',.001))]
        if 'augmentation.npz' in report['files']: args+=['--augmentation',str(root/'augmentation.npz')]
        subprocess.run(args,check=True)
        if os.environ.get('PICTOGLYPH_RESEARCH_DSN') and os.environ.get('PICTOGLYPH_PUBLISH_RESEARCH')=='1':
            from .story_persistence import publish
            print('Published research run:',publish(output,os.environ['PICTOGLYPH_RESEARCH_DSN'],root/'development.csv'),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.source,a.output)
if __name__=='__main__':main()
