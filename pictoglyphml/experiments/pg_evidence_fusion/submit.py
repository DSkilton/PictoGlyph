"""Submit one P21 process to Duncan's existing GPU Queue session."""
from hashlib import sha256
import argparse
import importlib.util
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
MODULE = 'pictoglyphml.experiments.pg_evidence_fusion'


def enqueue(queue, session, integrated, output, lock):
    if session.get('state') != 'ONLINE':
        raise RuntimeError('Check gpuq.session status and start the session worker before submitting')
    settings = queue.settings()
    if not lock.is_file() or not any(lock.samefile(p) for p in settings['locks']):
        raise RuntimeError(f'GPU Queue must have the existing PictoGlyph lock registered at {lock}')
    from .__main__ import _prior
    state = _prior(integrated)
    if not state.get('image_evaluation_requested') or len([x for x in state['studies'] if x.startswith('image-')]) != 15:
        raise ValueError('P21 needs all fifteen P18 image settings')
    if output.is_relative_to(integrated) or integrated.is_relative_to(output):
        raise ValueError('Keep the P18 folder separate')
    key = 'p21-' + sha256(str(output).encode()).hexdigest()[:32]
    command = [sys.executable,'-B','-u','-m',MODULE,'images','--integrated',str(integrated),'--output',str(output),'--device','cuda']
    job = queue.submit('pictoglyph', command, cwd=ROOT, key=key, name='P21 Hiragana evidence fusion', priority=50,
                       min_free_mib=2048, target='0')
    status = queue.get(job)['state']
    print(f"GPU Queue job {job}  {status}  {queue.logs / f'{job}.log'}")
    if settings['paused']:
        print('Queue is paused. Resume in the dashboard when ready.')
    if status in ('FAILED','CANCELLED','INTERRUPTED'):
        raise RuntimeError('Inspect the existing job log. Use a fresh image output for a deliberate retry.')
    return job


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--queue',type=Path,default=Path('/mnt/e/ml/projects/gpu-queue'))
    parser.add_argument('--integrated',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    os.umask(0o077)
    if not (args.queue/'gpuq/session.py').is_file() or importlib.util.find_spec('torch') is None:
        parser.error('Check the GPU Queue directory and activate the pictoglyph environment')
    sys.path.insert(0,str(args.queue.resolve()))
    from gpuq.queue import Queue, default_home
    from gpuq.session import _status
    home = default_home().expanduser().resolve()
    if not (home/'queue.sqlite3').is_file():
        parser.error('No existing Queue database. Check GPUQ_HOME and WSL account')
    output = args.output.resolve()
    integrated = args.integrated.resolve()
    lock = integrated.parent.parent/'experiments/eligible-embeddings.lock'
    job = enqueue(Queue(home), _status(home), integrated, output, lock)
    output.with_name(output.name+'.job').write_text(str(job)+'\n')


if __name__ == '__main__':
    main()
