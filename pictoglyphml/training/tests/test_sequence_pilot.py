import json
import pytest
from pictoglyphml.training.sequence.pilot import CHECKS, digest, load_release, vocabulary, context_encoder, examples, CountBaseline


def fixture(tmp_path, overlap=False):
    rows=[{'id':str(i),'group':'g0' if overlap and i==1 else f'g{i}','partition':p,'signs':s,'reading_order_verified':True,'source':'synthetic fixture','context':{'region':'r'}} for i,(p,s) in enumerate([('train',['a','b','a','b']),('validation',['b','a','b','a']),('test',['a','a','b','b'])])]
    path=tmp_path/'release.jsonl'; path.write_text('\n'.join(map(json.dumps,rows)))
    approval=tmp_path/'approval.json'; approval.write_text(json.dumps({'training_approved':True,'sha256':digest(path),'reviewer':'synthetic-test','checks':dict.fromkeys(CHECKS,True)}))
    return path,approval


def test_release(tmp_path):
    rows=load_release(*fixture(tmp_path)); assert len(rows)==3
    vocab=vocabulary(rows[:1]); enc,_=context_encoder(rows[:1]); x,c,y=examples(rows[:1],vocab,enc,2,'restore','genuine',17)
    assert x.shape==(2,4) and list(y)==[vocab['b'],vocab['a']]
    assert list(x[0])==[0,vocab['a'],vocab['a'],vocab['b']]
    a,b,t=examples(rows[1:2],vocab,enc,2,'restore','missing',17)
    result=CountBaseline(x,y,len(vocab)+2,2,'restore').evaluate(a,t)
    assert result['targets']==2 and result['coverage']==1


def test_group_leakage(tmp_path):
    with pytest.raises(ValueError,match='overlap'):
        load_release(*fixture(tmp_path,True))


def test_hash(tmp_path):
    path,approval=fixture(tmp_path);path.write_text(path.read_text()+'\n')
    with pytest.raises(ValueError,match='hash-matched'):
        load_release(path,approval)


def test_unseen_target():
    train=[{'signs':['a','b','a']}]; val=[{'signs':['a','z','b']}]; v=vocabulary(train);e,_=context_encoder(train)
    x,c,y=examples(train,v,e,2,'next','missing',17);a,b,t=examples(val,v,e,2,'next','missing',17)
    r=CountBaseline(x,y,len(v)+2,2,'next').evaluate(a,t)
    assert r['coverage']==.5 and r['top5_all']==.5
