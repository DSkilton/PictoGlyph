import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from pictoglyphml.training.context_research.encoding import ChronologyEncoder, shuffle_documents
from pictoglyphml.training.context_research.train import parser, run
from pictoglyphml.training.context_research.queue_runner import ChronologyRegistry, TRAINER, MODULE
from pictoglyphml.training.context_research import analysis
from pictoglyphml.training.extended import queue_runner as previous
from pictoglyphml.training.extended.data import load_context
from pictoglyphml.training.queue import QueueConfiguration, SQLiteJobRepository, ReleaseValidator, TrainerRegistry
from pictoglyphml.training.queue.models import JobStatus
from pictoglyphml.training.queue.integrity import digest


def fixture(root):
    rows, context = [], []
    for i in range(18):
        part = 'train' if i < 8 else 'validation' if i < 16 else 'test'
        group = f'{part}-{(i % 8)//4}' if part != 'test' else 'heldout'
        image = np.full((32,32,3),255,dtype=np.uint8)
        image[2+i:5+i,3:17] = 0
        path = root/f'{i}.png'; Image.fromarray(image).save(path)
        row = dict(id=str(i),image_path=path.name,sha256=digest(path),label=str(i%2),group=group,partition=part,material='unknown',representation='unknown',training_approved='true')
        rows.append(row)
        if part != 'test':
            first = group.endswith('0')
            start,end = (1700,1720) if part=='train' and first else (1800,1800) if part=='train' else (1750,1750) if first else ('','')
            context.append(dict(id=str(i),sha256=row['sha256'],representation='printed_text' if first else 'handwritten_text',date_start=str(start),date_end=str(end),reviewer='DS',evidence='synthetic fixture'))
    paths=[]
    for name,values in [('manifest',rows),('context',context)]:
        path=root/f'{name}.csv'
        with path.open('w',newline='') as stream:
            w=csv.DictWriter(stream,fieldnames=values[0]);w.writeheader();w.writerows(values)
        paths.append(path)
    return rows,*paths


def test_encoding_and_shuffle(tmp_path):
    rows,_,context=fixture(tmp_path)
    train,val=rows[:8],rows[8:16]
    encoder=ChronologyEncoder(train,val,load_context(context,rows),'range')
    assert encoder.center==1755 and encoder.fit['dated_validation_documents']==1
    a,b=encoder.encode(train),encoder.encode(val)
    assert a[0,-1]>0 and a[0,-2]==1 and b[4,-3:].eq(0).all()
    assert abs(float(b[0,-3])+.05)<1e-6
    shuffled,mapping=shuffle_documents(val,b,17)
    assert torch.equal(shuffled[:4],b[4:]) and all(k!=v for k,v in mapping.items())
    assert 'group' not in encoder.fields
    assert encoder.dimension==ChronologyEncoder(train,val,load_context(context,rows),'year').dimension+1


def test_reject_inconsistent(tmp_path):
    rows,_,context=fixture(tmp_path);reviewed=load_context(context,rows)
    reviewed['0']['date_start']='1600'
    with pytest.raises(ValueError,match='Inconsistent'):
        ChronologyEncoder(rows[:8],rows[8:16],reviewed,'range')


def train_fixture(root,manifest,context,output,encoding,mode):
    args=parser().parse_args(['--manifest',str(manifest),'--image-root',str(root),'--release-sha256',digest(manifest),'--output',str(output),'--mode',mode,'--encoding',encoding,'--context',str(context),'--context-sha256',digest(context),'--epochs','1','--batch-size','4','--size','32','--embedding-dim','8','--cpu-threads','1'])
    assert run(args)==0


@pytest.mark.parametrize('encoding,mode',[('year','metadata'),('year','fusion'),('range','metadata'),('range','fusion'),('range','shuffled'),('range','missing')])
def test_training(tmp_path,encoding,mode):
    rows,manifest,context=fixture(tmp_path);output=tmp_path/'output'
    train_fixture(tmp_path,manifest,context,output,encoding,mode)
    metrics=json.loads((output/'metrics.json').read_text())
    assert metrics['test_evaluated'] is False and metrics['total']==8
    assert metrics['checkpoint_sha256']==digest(output/'best.pt')
    with np.load(output/'development_embeddings.npz',allow_pickle=False) as vectors:
        assert set(vectors['ids'])=={r['id'] for r in rows[:16]}
    config=json.loads((output/'configuration.json').read_text())
    assert config['chronology_fit']['center_year']==1755
    if mode=='shuffled':assert config['shuffle_map']['validation']['validation-0']=='validation-1'


def test_registry(tmp_path):
    root=tmp_path/'research';root.mkdir();rows,manifest,context=fixture(root)
    config=QueueConfiguration(root,Path(__file__).resolve().parents[3]);registry=ChronologyRegistry(config)
    assert registry.snapshot('visual')==TrainerRegistry(config).snapshot('visual')
    assert registry.snapshot(previous.TRAINER)==previous.ExtendedRegistry(config).snapshot(previous.TRAINER)
    assert any('context_research/encoding.py' in k for k in registry.snapshot(TRAINER))
    params=dict(previous.COMMON,mode='fusion',encoding='year',context=str(context),context_sha256=digest(context))
    registry.validate_parameters(TRAINER,params)
    with pytest.raises(ValueError):registry.validate_parameters(TRAINER,dict(params,encoding='unknown'))
    repo=SQLiteJobRepository(config);repo.add('test-chronology','Test chronology','Fixture',1,TRAINER,(),params)
    job=repo.get('test-chronology')
    from pictoglyphml.training.queue.validator import REVIEW_CHECKS
    audit=root/'audit.json';audit.write_text(json.dumps(dict(job_id=job.id,manifest_sha256=digest(manifest),reviewer='DS',training_approved=True,checks=dict.fromkeys(REVIEW_CHECKS,True),evidence='synthetic')))
    validator=ReleaseValidator(config,registry);repo.approve(job,validator.approval(job,manifest,root,digest(manifest),audit,'DS'))
    job=repo.get(job.id);validator.verify(job)
    command,_=registry.command(job);assert MODULE in command and '--encoding' in command


def test_report_and_geometry(tmp_path):
    root=tmp_path/'research';root.mkdir();rows,manifest,context=fixture(root)
    config=QueueConfiguration(root,Path(__file__).resolve().parents[3]);repo=SQLiteJobRepository(config)
    identifier='hiragana-range-fusion-v1';repo.add(identifier,identifier,'Fixture',1,TRAINER)
    job=repo.get(identifier);repo.approve(job,{'manifest':str(manifest),'manifest_sha256':digest(manifest)})
    assert repo.claim(repo.get(identifier),{})
    output=config.checkpoints/identifier;train_fixture(root,manifest,context,output,'range','fusion')
    repo.finish(identifier,JobStatus.COMPLETED,{'best_checkpoint_sha256':digest(output/'best.pt')})
    analysis.report(config,root/'report')
    records=json.loads((root/'report/report.json').read_text())['runs']
    assert len(records)==1 and records[0]['summary']['trainer']==TRAINER
    assert (root/'report/dashboard.html').is_file() and (root/'report/per-document.csv').is_file()
    assert 'experiment_comparison' in (root/'report/comparison.sql').read_text()
    analysis.geometry(config,root/'geometry',[identifier],4,17,['pca'])
    assert (root/'geometry'/f'{identifier}-pca-3d.html').is_file()
    assert len(analysis.read_rows(root/'geometry/sample.csv'))==8
