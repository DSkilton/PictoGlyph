import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from pictoglyphml.training.extended.data import ContextEncoder, geometric, class_weights, load_context
from pictoglyphml.training.extended.metrics import ranks, classification
from pictoglyphml.training.extended.train import parser, run, feedback_weights, training_loss
from pictoglyphml.training.extended.queue_runner import ExtendedRegistry, TRAINER, COMMON, GATE
from pictoglyphml.training.queue import QueueConfiguration, TrainerRegistry
from pictoglyphml.training.visual_research.data import sha256


def test_geometry():
    x=torch.zeros(2,3,32,32); x[:,:,0:5]=1
    a=geometric(x,torch.Generator().manual_seed(17))
    b=geometric(x,torch.Generator().manual_seed(17))
    assert torch.equal(a,b) and not torch.equal(a,x) and a.min()>=0 and a.max()<=1


def test_losses():
    logits=torch.tensor([[2.,0.],[0.,2.],[1.,0.]])
    y=torch.tensor([0,1,0]); weights=class_weights(y,2)
    assert weights[1]>weights[0]
    assert training_loss('focal',logits,y,weights)<training_loss('control',logits,y,weights)
    report,confusion=classification(logits,y,2)
    assert report['macro_f1']==1 and confusion.sum()==3


def test_ranking():
    ref=torch.tensor([[1.,0.],[1.,0.],[0.,1.]])
    query=torch.tensor([[1.,0.],[0.,1.],[0.,1.]])
    summary,rank,nearest=ranks(ref,query,torch.tensor([0,1,1]),torch.tensor([1,1,2]),reference_batch=1,query_batch=2)
    assert rank==[2,1,0] and nearest==[0,2,2]
    assert summary['mrr']==.5


def fixture_release(tmp_path):
    rows=[]
    for i,part in enumerate(['train']*6+['validation']*4+['test']*2):
        image=np.full((32,32,3),255,dtype=np.uint8); image[3+i:8+i,5:15]=0
        p=tmp_path/f'{i}.png'; Image.fromarray(image).save(p)
        rows.append(dict(id=str(i),image_path=p.name,sha256=sha256(p),label=str(i%2),group=part,partition=part,material='unknown',representation='unknown',training_approved='true',sound_unicode=str(i%2)))
    path=tmp_path/'manifest.csv'
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    return rows,path


@pytest.mark.parametrize('mode',['geometric-control','geometric','weighted','focal','balanced','hierarchical','transfer','metadata','fusion','shuffled','missing','feedback'])
def test_end_to_end(tmp_path,mode):
    rows,manifest=fixture_release(tmp_path)
    extra=[]
    if mode=='transfer':
        from pictoglyphml.models.visual import GlyphCNN
        p=tmp_path/'source.pt';torch.save({'model':GlyphCNN(5,8).state_dict()},p)
        extra=['--source-checkpoint',str(p),'--source-sha256',sha256(p)]
    if mode in {'metadata','fusion','shuffled','missing'}:
        p=tmp_path/'context.csv'
        with p.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['id','sha256','region','reviewer','evidence']);w.writeheader();w.writerows([dict(id=r['id'],sha256=r['sha256'],region=str(i%3),reviewer='reviewer',evidence='synthetic fixture') for i,r in enumerate(rows[:10])])
        extra=['--context',str(p),'--context-sha256',sha256(p)]
    if mode=='feedback':
        p=tmp_path/'feedback.csv'
        with p.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['id','sha256','label','decision','reviewer','evidence']);w.writeheader();w.writerow(dict(id=rows[0]['id'],sha256=rows[0]['sha256'],label=rows[0]['label'],decision='confirm_label',reviewer='DS',evidence='fixture'))
        extra=['--feedback',str(p),'--feedback-sha256',sha256(p)]
    out=tmp_path/'output'
    args=parser().parse_args(['--manifest',str(manifest),'--image-root',str(tmp_path),'--release-sha256',sha256(manifest),'--output',str(out),'--mode',mode,'--epochs','1','--batch-size','2','--size','32','--embedding-dim','8','--cpu-threads','1',*extra])
    assert run(args)==0
    status=json.loads((out/'status.json').read_text()); assert status['status']=='COMPLETED' and status['test_evaluated'] is False
    with np.load(out/'development_embeddings.npz') as z: assert set(z['ids'])=={str(i) for i in range(10)}
    history=json.loads((out/'history.json').read_text()); assert history[0]['image_exposures']==(12 if mode in {'geometric','geometric-control'} else 6)


def test_context_and_feedback_reject_holdout(tmp_path):
    rows,_=fixture_release(tmp_path)
    with pytest.raises(ValueError,match='context'): ContextEncoder(rows[:6],rows[6:10],{})
    path=tmp_path/'context.csv';path.write_text(f'id,sha256,reviewer,evidence\n10,{rows[10]["sha256"]},DS,fixture\n')
    with pytest.raises(ValueError,match='held-out'):load_context(path,rows)
    path.write_text(f'id,sha256,label,decision,reviewer,evidence\n10,{rows[10]["sha256"]},0,confirm_label,DS,fixture\n')
    with pytest.raises(ValueError,match='training-only'): feedback_weights(path,rows[:6])


def test_registry(tmp_path):
    config=QueueConfiguration(tmp_path,Path(__file__).resolve().parents[3])
    registry=ExtendedRegistry(config)
    assert registry.snapshot('visual')==TrainerRegistry(config).snapshot('visual')
    assert any('extended/train.py' in k for k in registry.snapshot(TRAINER))
    registry.validate_parameters(TRAINER,dict(COMMON,mode='focal'))
    with pytest.raises(ValueError):registry.validate_parameters(TRAINER,dict(COMMON,mode='transfer'))


def test_extended_queue_approval_and_existing_history(tmp_path, monkeypatch):
    from pictoglyphml.training.extended import queue_runner as q
    from pictoglyphml.training.queue import SQLiteJobRepository, ReleaseValidator
    from pictoglyphml.training.queue.models import JobStatus
    root=tmp_path/'research';root.mkdir()
    config=QueueConfiguration(root,Path(__file__).resolve().parents[3])
    repo=SQLiteJobRepository(config);registry=ExtendedRegistry(config)
    for identifier in GATE:
        repo.add(identifier,identifier,'fixture',1,'visual')
        job=repo.get(identifier);repo.approve(job,{'version':2});assert repo.claim(repo.get(identifier),{})
        repo.finish(identifier,JobStatus.COMPLETED,{})
    before=repo.show(GATE[0])
    image_root=root/'images';image_root.mkdir();rows,manifest=fixture_release(image_root)
    from pictoglyphml.training.queue.validator import REVIEW_CHECKS
    sha=sha256(manifest);audit=root/'approval.json'
    evidence={'job_id':'ancient-cnn','manifest_sha256':sha,'reviewer':'DS','training_approved':True,'checks':dict.fromkeys(REVIEW_CHECKS,True),'evidence':'Synthetic fixture'}
    audit.write_text(json.dumps(evidence))
    monkeypatch.setattr(q,'SPECS',(('fixture-focal',132,'hiragana','focal'),))
    monkeypatch.setattr(q,'parent_evidence',lambda *a:(manifest,image_root,audit,evidence,sha))
    specs=q.registration(config,repo,registry);q.registration(config,repo,registry)
    assert repo.get('fixture-focal').status=='PLANNED'
    q.wait_gate(repo,1);q.approve(config,repo,registry,specs)
    job=repo.get('fixture-focal');assert job.status=='READY'
    ReleaseValidator(config,registry).verify(job)
    command,output=registry.command(job)
    assert q.MODULE in command and '--mode' in command and 'focal' in command
    assert repo.show(GATE[0])==before


def test_evidence_export(tmp_path):
    from pictoglyphml.training.extended.evidence import export_results, manuscript_context
    from pictoglyphml.training.queue import SQLiteJobRepository
    from pictoglyphml.training.queue.models import JobStatus
    root=tmp_path/'research';root.mkdir()
    config=QueueConfiguration(root,Path(__file__).resolve().parents[3]);repo=SQLiteJobRepository(config)
    image_root=root/'images';image_root.mkdir();rows,manifest=fixture_release(image_root)
    repo.add('ancient-cnn','Fixture','Fixture',1,'visual');job=repo.get('ancient-cnn')
    repo.approve(job,{'manifest':str(manifest),'manifest_sha256':sha256(manifest)})
    assert repo.claim(repo.get(job.id),{})
    folder=config.checkpoints/job.id;folder.mkdir(parents=True);(folder/'best.pt').write_bytes(b'fixture')
    (folder/'status.json').write_text(json.dumps({'status':'COMPLETED','test_evaluated':False}))
    (folder/'history.json').write_text('[]')
    repo.finish(job.id,JobStatus.COMPLETED,{'best_checkpoint_sha256':sha256(folder/'best.pt')})
    export_results(config,root/'export')
    records=json.loads((root/'export/results.json').read_text());assert len(records)==1 and records[0]['job_id']==job.id
    assert 'pictoglyph_research.experiment_result' in (root/'export/results.sql').read_text()
    template=root/'context.csv';manuscript_context(config,template)
    with template.open() as f: assert {r['group'] for r in csv.DictReader(f)}=={'train','validation'}
