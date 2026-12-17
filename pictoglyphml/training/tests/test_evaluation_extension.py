import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

from pictoglyphml.evaluation.extension.core import development, metrics, digest
from pictoglyphml.evaluation.extension.pooling_analysis import paired, load_ranks
from pictoglyphml.evaluation.extension.retrieval import LatentGraph, evaluation, staged_scores
from pictoglyphml.evaluation.extension.siglip import load_store, rank_vectors, MODEL, REVISION, ENCODER_SHA, DIMENSION
from pictoglyphml.evaluation.extension.folds import plan, train_fold
from pictoglyphml.evaluation.hierarchical_pooling import PrototypeBank


def records():
    return [{'id':f'{g}-{label}-{i}','group':f'd{g}','label':label,'partition':'train' if g<4 else 'validation','sha256':f'{g*100+ord(label)*10+i:064x}'} for g in range(6) for label in 'ab' for i in range(2)]


def test_partition_and_metrics():
    rows=records()
    assert development(rows)==rows
    with pytest.raises(ValueError):
        development(rows+[dict(rows[0],id='other',partition='test')])
    result=metrics([1,2,0],[rows[0],rows[1],rows[2]])
    assert result['top_1']==pytest.approx(1/3)
    assert result['balanced_top_1']==.25
    assert result['unsupported']==1


def test_paired():
    rows=records()[:4]
    a=dict(zip([r['id'] for r in rows],[1,2,2,1]))
    b=dict(zip(a,[2,1,1,1]))
    out=paired(rows,a,b,{'a':2,'b':200})
    overall=next(r for r in out if r['group_type']=='all')
    assert overall['corrected']==2 and overall['regressed']==1 and overall['net']==1
    assert {r['group'] for r in out if r['group_type']=='frequency'}=={'0-9','100-999'}


def test_rank_file_provenance(tmp_path):
    rows=records()[:1]
    path=tmp_path/'ranks.csv'
    path.write_text('id,label,group,rank\n'+','.join([rows[0]['id'],rows[0]['label'],rows[0]['group'],'1'])+'\n')
    assert load_ranks(path,{r['id']:r for r in rows})=={rows[0]['id']:1}
    with pytest.raises(ValueError):
        load_ranks(path,{})


def test_staged_and_latent():
    torch.set_num_threads(1)
    vec=torch.tensor([[1.,0.],[.8,.2],[0.,1.],[.2,.8]])
    bank=PrototypeBank(vec,torch.tensor([0,0,1,1]),['a','b','a','b'],{'a':'printed','b':'written'})
    q=torch.tensor([[1.,0.],[0.,1.]])
    scores,pairs,shortlist=staged_scores(bank,q,1)
    assert scores.argmax(1).tolist()==[0,1]
    assert pairs==4 and shortlist.tolist()==[[0],[1]]
    graph=LatentGraph(['a','b'],[[9,1],[1,9]],{'a':'printed','b':'written'},2)
    assert graph.score(['unknown']).abs().sum()==0
    assert graph.score(['printed'])[0,0]>graph.score(['printed'])[0,1]
    rows=[{'id':'x','label':'a','group':'c'},{'id':'y','label':'b','group':'d'}]
    result,_,counts,hit,mapping=evaluation(bank,q,torch.tensor([0,1]),rows,['printed','written'],['image-max','staged-1','latent','latent-shuffled'],graph)
    assert all(r==[1,1] for r in result.values()) and hit['staged-1']==2 and counts['staged-1']==12
    assert mapping=={'c':'d','d':'c'}


def test_siglip_exact_match(tmp_path):
    path=tmp_path/'queue.sqlite3'
    x=np.zeros(DIMENSION,dtype='<f4');x[0]=1
    y=x.copy();y[0]=0;y[1]=1
    with sqlite3.connect(path) as db:
        db.execute('CREATE TABLE config(id INTEGER,value TEXT)')
        db.execute('CREATE TABLE records(sha TEXT PRIMARY KEY,metadata TEXT,vector BLOB)')
        db.execute('INSERT INTO config VALUES(1,?)',(json.dumps({'profile':{'model':MODEL,'revision':REVISION,'encoder_sha256':ENCODER_SHA}}),))
        for key,vector in [('a',x),('b',y),('test',x)]:
            db.execute('INSERT INTO records VALUES(?,?,?)',(key,json.dumps({'image_sha256':key}),vector.tobytes()))
    found={}
    assert load_store(path,{'a','b'},found)['matching_records']==2
    assert set(found)=={'a','b'}
    ref=torch.from_numpy(np.stack([found['a'],found['b']]))
    rows=[{'label':'a','group':'d1'},{'label':'b','group':'d2'}]
    assert rank_vectors(ref,ref,rows,rows)==[1,1]
    with sqlite3.connect(path) as db:
        db.execute('UPDATE records SET vector=? WHERE sha=?',(y.tobytes(),'a'))
    with pytest.raises(ValueError):
        load_store(path,{'a'},found)


def test_group_folds():
    rows=records()
    assignments,summary=plan(rows,3)
    assert len(assignments)==6 and len(summary)==3
    assert sum(r['validation_images'] for r in summary)==len(rows)
    assert all(r['unsupported_queries']==0 for r in summary)
    with pytest.raises(ValueError):
        plan(rows+[dict(rows[0],partition='test')],3)


@pytest.mark.parametrize('mode',['cnn','weighted','hybrid'])
def test_fresh_training(tmp_path,mode):
    rows=[]
    for group in range(2):
        for label in ['a','b']:
            p=tmp_path/f'{group}-{label}.png'
            img=Image.new('RGB',(16,16),'white')
            draw=ImageDraw.Draw(img)
            draw.line((2,2,14,14) if label=='a' else (2,14,14,2),fill='black',width=2)
            img.save(p)
            rows.append({'id':p.stem,'group':str(group),'label':label,'partition':'train' if group==0 else 'validation','image_path':p.name,'sha256':digest(p)})
    folder=tmp_path/mode
    result=train_fold(rows[:2],rows[2:],tmp_path,mode,1,'cpu',1,folder)
    assert result['queries']==2 and result['unsupported']==0
    assert (folder/'final.pt').is_file() and (folder/'predictions.csv').is_file()
