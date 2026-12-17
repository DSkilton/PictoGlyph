from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from ..queue import QueueConfiguration, SQLiteJobRepository, TrainerRegistry, ReleaseValidator, GPUResourceManager, TrainingWorker, TrainingScheduler
from ..queue.models import SUCCESS
from ..queue.integrity import digest
from .data import MODES, ContextEncoder, load_context, read_csv

TRAINER = 'extended-visual'
MODULE = 'pictoglyphml.training.extended.train'
ROOT = Path('/srv/research/PictoGlyph/research')
MOUNT_UUID = 'e672aaa4-3ba0-40e3-8ac1-94b645c285e1'
OLD_LOCK = Path('/mnt/i/PictoGlyph/research/experiments/eligible-embeddings.lock')
GATE = ('ancient-cnn', 'hiragana-specialist-cnn', 'hiragana-specialist-consistency', 'hiragana-hybrid', 'hiragana-hybrid-contrastive', 'hiragana-hybrid-combined')
RELEASES = {'modern': ('modern-cnn', 'modern-v1', '2d51efc1b185310e15e490f287ca15c78d462ffca9d67d81d4bbf681e92347eb'), 'hiragana': ('ancient-cnn', 'hiragana-v1', 'a74c9130ce7179cc1406bd6315d7d6cb148aa4914b560cd1e32529fd658907c7')}
SPECS = (('modern-geometric-control-v1',130,'modern','geometric-control'),('modern-geometric-v1',131,'modern','geometric'),('hiragana-weighted-v1',132,'hiragana','weighted'),('hiragana-focal-v1',133,'hiragana','focal'),('hiragana-balanced-v1',134,'hiragana','balanced'),('hiragana-geometric-control-v1',135,'hiragana','geometric-control'),('hiragana-geometric-v1',136,'hiragana','geometric'),('hiragana-transfer-v1',137,'hiragana','transfer'),('hiragana-hierarchy-v1',138,'hiragana','hierarchical'))
OPTIONAL = (('hiragana-metadata-v1',139,'hiragana','metadata'),('hiragana-fusion-v1',140,'hiragana','fusion'),('hiragana-shuffled-context-v1',141,'hiragana','shuffled'),('hiragana-missing-context-v1',142,'hiragana','missing'),('hiragana-feedback-v1',143,'hiragana','feedback'))
COMMON = {'epochs':20,'batch_size':32,'size':96,'embedding_dim':128,'learning_rate':.001,'patience':5,'seed':17,'cpu_threads':2,'variant':'rgb'}


class ExtendedRegistry(TrainerRegistry):
    modules = dict(TrainerRegistry.modules, **{TRAINER: MODULE})

    def snapshot(self, trainer):
        if trainer != TRAINER:
            return super().snapshot(trainer)
        result = super().snapshot('visual')
        for p in sorted(Path(__file__).parent.glob('*.py')):
            result[str(p.relative_to(self.configuration.repository))] = digest(p)
        return result

    def validate_parameters(self, trainer, parameters):
        if trainer != TRAINER:
            return super().validate_parameters(trainer, parameters)
        if parameters.get('mode') not in MODES:
            raise ValueError('Unsupported extended mode')
        allowed = {'mode','source_checkpoint','source_sha256','context','context_sha256','feedback','feedback_sha256'}
        super().validate_parameters('visual', {k:v for k,v in parameters.items() if k not in allowed})
        required = {'transfer':('source_checkpoint','source_sha256'),'metadata':('context','context_sha256'),'fusion':('context','context_sha256'),'shuffled':('context','context_sha256'),'missing':('context','context_sha256'),'feedback':('feedback','feedback_sha256')}.get(parameters['mode'], ())
        if (set(parameters) & (allowed-{'mode'})) != set(required):
            raise ValueError('Unexpected or missing mode inputs')
        for key, sha in zip(required[::2], required[1::2]):
            p = Path(parameters[key]).resolve(strict=True)
            if not p.is_relative_to(self.configuration.root) or digest(p) != parameters[sha]:
                raise ValueError('Mode input outside research root or changed')

    def command(self, job):
        if job.trainer != TRAINER:
            return super().command(job)
        self.validate_parameters(job.trainer,job.parameters)
        return super().command(job)


def mount_guard():
    import subprocess
    if not Path('/srv/research').is_mount():
        raise ValueError('Native research disk not mounted')
    result = subprocess.check_output(['findmnt','-n','-o','UUID','-T','/srv/research'],text=True).strip()
    if result != MOUNT_UUID:
        raise ValueError('Wrong research disk UUID')


def parent_evidence(config, repo, cohort):
    parent, release, sha = RELEASES[cohort]
    job = repo.get(parent)
    if job.status not in SUCCESS or not job.approval:
        raise ValueError(f'Parent experiment not successful: {parent}')
    manifest = config.root/'releases'/f'{release}-approved'/'manifest.csv'
    image_root = config.root/'releases'/f'{release}-candidate'
    audit = config.root/'releases'/f'{release}-approved'/'approval.json'
    approval = job.approval
    if approval['manifest_sha256'] != sha or digest(manifest) != sha or digest(audit) != approval['audit_sha256']:
        raise ValueError('Frozen parent release or approval changed')
    evidence = json.loads(audit.read_text())
    if evidence['job_id'] != parent or evidence['reviewer'] != 'DS' or evidence['training_approved'] is not True:
        raise ValueError('Unexpected parent review scope')
    return manifest,image_root,audit,evidence,sha


def source_checkpoint(config, repo):
    path = config.checkpoints/'modern-cnn'/'best.pt'
    events = repo.show('modern-cnn')['events']
    expected = [e['detail'].get('best_checkpoint_sha256') for e in events if e['status'] in SUCCESS]
    if not expected or digest(path) != expected[-1]:
        raise ValueError('Modern checkpoint does not match recorded completion')
    return str(path), expected[-1]


def registration(config, repo, registry, context=None, feedback=None):
    specs = list(SPECS)
    if context:
        context = Path(context).resolve(strict=True)
        manifest,*_ = parent_evidence(config,repo,'hiragana')
        rows = read_csv(manifest)
        ContextEncoder([r for r in rows if r['partition']=='train'],[r for r in rows if r['partition']=='validation'],load_context(context,rows))
        specs.extend(OPTIONAL[:4])
    if feedback:
        feedback = Path(feedback).resolve(strict=True)
        from .train import feedback_weights
        manifest,*_ = parent_evidence(config,repo,'hiragana')
        feedback_weights(feedback,[r for r in read_csv(manifest) if r['partition']=='train'])
        specs.append(OPTIONAL[-1])
    for identifier,priority,cohort,mode in specs:
        parameters = dict(COMMON,mode=mode)
        if mode == 'transfer':
            parameters['source_checkpoint'],parameters['source_sha256'] = source_checkpoint(config,repo)
        if mode in {'metadata','fusion','shuffled','missing'}:
            parameters.update(context=str(context),context_sha256=digest(context))
        if mode == 'feedback':
            parameters.update(feedback=str(feedback),feedback_sha256=digest(feedback))
        registry.validate_parameters(TRAINER,parameters)
        dependencies = tuple(dict.fromkeys((*GATE, RELEASES[cohort][0])))
        existing = {r['id'] for r in repo.list()}
        if identifier not in existing:
            repo.add(identifier,identifier.replace('-',' ').title(),'Extended controlled development experiment; frozen release and no test evaluation',priority,TRAINER,dependencies,parameters)
            print('PLANNED:',identifier,flush=True)
        else:
            job = repo.get(identifier)
            if (job.parameters,job.dependencies,job.trainer,job.priority)!=(parameters,dependencies,TRAINER,priority):
                raise ValueError(f'Existing job differs: {identifier}')
            print('KEEP:',identifier,job.status,flush=True)
    if not context:
        print('BLOCKED: metadata/fusion/shuffled/missing context — reviewed nonconstant context CSV required',flush=True)
    if not feedback:
        print('BLOCKED: feedback — reviewed training-only error candidates required',flush=True)
    return specs


def approve(config,repo,registry,specs):
    validator=ReleaseValidator(config,registry)
    for identifier,_,cohort,_ in specs:
        job=repo.get(identifier)
        if job.status != 'PLANNED':
            continue
        manifest,image_root,parent_audit,evidence,sha=parent_evidence(config,repo,cohort)
        audit=dict(evidence,job_id=identifier,parent_approval_sha256=digest(parent_audit))
        audit['evidence'] += ' Same frozen publisher-labelled local MSc release; extended controlled training experiment.'
        path=manifest.parent/f'{identifier}-approval.json'
        if path.exists():
            if json.loads(path.read_text()) != audit:
                raise ValueError('Existing derived evidence differs')
        else:
            with path.open('x') as stream: json.dump(audit,stream,indent=2)
        print('Validating:',identifier,flush=True)
        repo.approve(job,validator.approval(job,manifest,image_root,sha,path,'DS'))
        print('READY:',identifier,flush=True)


def wait_gate(repo, timeout):
    end=time.monotonic()+timeout
    while True:
        states={i:repo.get(i).status for i in GATE}
        if any(s in {'FAILED','INTERRUPTED','CANCELLED'} for s in states.values()):
            raise ValueError(f'Existing experiment batch needs review: {states}')
        if all(s in SUCCESS for s in states.values()) and not repo.has_running():
            return
        if time.monotonic()>=end:
            raise ValueError('Existing batch did not finish within configured wait window; inspect queue')
        print('Waiting for existing drain:', states, flush=True)
        time.sleep(60)


def main():
    p=argparse.ArgumentParser(description='Extend existing approved GPU queue without modifying pinned modules')
    p.add_argument('action',choices=('register','run'))
    p.add_argument('--context',type=Path); p.add_argument('--feedback',type=Path)
    p.add_argument('--confirm-reviewed',action='store_true'); p.add_argument('--wait-hours',type=int,default=48)
    args=p.parse_args()
    if args.action=='run' and not args.confirm_reviewed:
        p.error('run requires explicit confirmation of reuse of local review scope')
    mount_guard()
    config=QueueConfiguration(ROOT,QueueConfiguration.defaults().repository,(OLD_LOCK,))
    if not config.database.is_file(): raise ValueError('Existing queue not found')
    repo=SQLiteJobRepository(config); registry=ExtendedRegistry(config)
    specs=registration(config,repo,registry,args.context,args.feedback)
    if args.action=='register': return 0
    wait_gate(repo,args.wait_hours*3600)
    approve(config,repo,registry,specs)
    scheduler=TrainingScheduler(repo,registry,ReleaseValidator(config,registry),GPUResourceManager(config),TrainingWorker(config))
    while True:
        mount_guard()
        result=scheduler.run_next()
        print(json.dumps(result,indent=2),flush=True)
        if result['status']=='GPU_LOCK_BUSY':
            time.sleep(30); continue
        if result['status'] not in SUCCESS:
            return 0 if result['status']=='NO_READY_JOB' else 1


if __name__=='__main__':
    raise SystemExit(main())
