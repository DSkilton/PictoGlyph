import hashlib
import json
import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from pictoglyphml.experiments import lire_followup as lf, lire_expansion as ex, visual_followup as vf, followup_reporting as fr
from pictoglyphml.training.sequence import pilot


def record(i,part,signs='ABCABCABCABC',group=None,region='R',material='M',date=100,edh='E'):
    return {'id':f'lire:{i}','group':group or f'g{i}','partition':part,'signs':list(signs),'context':{'language':'Latin','script':'Latin alphabet (transcription)','region':region,'material':material,'date_start':date,'date_end':date+20},'candidate_evidence':{'source_aliases':{'EDCS-ID':str(i),'EDH-ID':edh,'trismegistos_uri':None}},'source':'source','reading_order_verified':True}


@pytest.mark.parametrize('task',['next','restore'])
def test_original_checkpoint_replay(tmp_path,task):
    train=[record(i,'train','ABCABCABCABC' if i%2 else 'ABCCBAABCCBA') for i in range(6)]
    valid=[record(10,'validation','ACBACBACBACB')]
    vocab=pilot.vocabulary(train); encode,_=pilot.context_encoder(train)
    a=SimpleNamespace(seed=17,threads=1,device='cpu',batch=8,width=8,heads=2,epochs=2,patience=2,lr=.001)
    tr=pilot.examples(train,vocab,encode,3,task,'missing',17); va=pilot.examples(valid,vocab,encode,3,task,'missing',18)
    expected=pilot.train_neural(tr,va,len(vocab)+2,a,'missing',tmp_path)
    model=lf.FrozenTransformer(len(vocab)+2,len(encode({})),3*(2 if task=='restore' else 1),8,2)
    model.load_state_dict(torch.load(tmp_path/'missing.pt',weights_only=True),strict=True)
    actual,vectors=lf.infer(model,va,'cpu',batch=8,embeddings=True)
    assert vectors.shape==(expected['targets'],8)
    for k in ('top1_all','top5_all','mrr_all','nll_supported'):
        assert actual[k]==pytest.approx(expected[k],abs=1e-6)


def test_neighbourhood_control_and_test_exclusion():
    rows=[record(i,'train',region='R' if i<10 else 'S',date=100 if i<10 else 300,edh='E' if i<10 else None) for i in range(20)]
    rows.extend([record(30,'validation'),record(31,'test',region='Z')])
    vectors=np.array([[1.,0.] if i<10 or i==20 else [0.,1.] for i in range(len(rows))])
    result=lf.neighbourhood(rows,{'text':vectors},10)
    assert {r['id'] for r in result}=={'lire:30'}
    region=next(r for r in result if r['metric']=='shared_region' and r['control']=='unmatched')
    assert region['observed']==1 and region['random_baseline']==.5
    matched=next(r for r in result if r['metric']=='shared_region' and r['control'].startswith('matched'))
    assert matched['reference_pool']==10 and matched['observed']==matched['random_baseline']==1
    assert len(lf.aggregate(result))==12


def test_cross_pairs_no_cross_index_error():
    old=[{'id':'old','signs':list('ABCDABCDABCD')}]
    new=[{'id':'new1','signs':list('ABCDABCDABCD')},{'id':'new2','signs':list('XYZXYZXYZXYZ')}]
    matches=list(ex.cross_pairs(new,old))
    assert [(r['new_id'],r['original_id']) for r in matches]==[('new1','old')]
    assert matches[0]['cosine']==pytest.approx(1)


def test_expansion_filters_original_components(tmp_path,monkeypatch):
    import random
    rng=random.Random(17); pool=tmp_path/'pool'; pool.mkdir(); pilot_dir=tmp_path/'original'; pilot_dir.mkdir()
    def candidate(i,group,signs):
        r=record(i,'train',signs); return {'id':r['id'],'list_id':str(i),'signs':r['signs'],'source':'https://doi.org/10.5281/zenodo.7577788','context':r['context'],'source_aliases':{'EDCS-ID':str(i),'EDH-ID':None,'trismegistos_uri':None},'provisional_group':f'lire:component:{group}','training_approved':False,'reading_order_verified':False}
    first=candidate(0,0,'ABCDABCDABCD'); second=candidate(1,0,'ABCDEABCDEAB')
    rows=[first,second]+[candidate(i,i,''.join(rng.choices('ABCDEFGH',k=30))) for i in range(2,12)]
    p=pool/'candidates.jsonl'; p.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    (pool/'summary.json').write_text(json.dumps({'source_sha256':'a'*64}))
    old=pilot_dir/'draft.jsonl'; old.write_text(json.dumps(first)+'\n')
    monkeypatch.setattr(ex,'CANDIDATE_SHA',ex.digest(p)); monkeypatch.setattr(ex,'PILOT_SHA',ex.digest(old))
    result=ex.prepare(p,old,tmp_path/'out',limit=8)
    assert result['excluded_pool_rows']['original_pilot_component']==2
    assert result['draft_rows']==8 and result['training_approved'] is False
    assert all(r['provisional_group']!='lire:component:0' for r in map(json.loads,(tmp_path/'out/draft/draft.jsonl').open()))


def test_visual_retrieval_and_missing_metadata():
    tr=[{'id':'a','label':'A','group':'g1'},{'id':'b','label':'B','group':'g2'}]; va=[{'id':'c','label':'A','group':'g3'},{'id':'d','label':'C','group':'g4'}]
    values=np.array([[1.,0.],[0.,1.],[1.,0.],[0.,1.]])
    r=vf.retrieval(values,tr,va,'raw'); assert [v['rank'] for v in r]==[1,0]
    meta,fields=vf.metadata_vectors(tr,va,{'a':{'material':'paper'},'b':{'material':'stone'},'c':{'material':'paper'}})
    assert fields==['material'] and meta.shape==(4,4) and np.isfinite(meta).all()


def test_graph_version_rejects_corrupted_evidence(tmp_path):
    from pictoglyphml.knowledge_graph.graph import SCHEMA
    parent=tmp_path/'parent.sqlite3'
    with sqlite3.connect(parent) as db: db.executescript(SCHEMA)
    source=tmp_path/'report'; source.mkdir(); (source/'comparison.csv').write_text('representation,top1\nraw,0.1\n')
    (source/'summary.json').write_text(json.dumps({'manifest_sha256':'b'*64,'test_evaluated':False,'output_sha256':{'comparison.csv':fr.digest(source/'comparison.csv')}}))
    original=fr.digest(parent)
    report=fr.graph_version(parent,[source],tmp_path/'graph'); assert report['after']=={'node':3,'edge':2}; assert fr.digest(parent)==original
    (source/'comparison.csv').write_text('modified')
    with pytest.raises(ValueError,match='Evidence changed'): fr.graph_version(parent,[source],tmp_path/'invalid')
    assert not (tmp_path/'invalid').exists()


def test_notebook_preserves_source(tmp_path):
    import nbformat
    source=tmp_path/'main.ipynb'; nbformat.write(nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell('original')]),source)
    folder=tmp_path/'result'; folder.mkdir(); (folder/'summary.json').write_text('{"test_evaluated": false}')
    checksum=fr.digest(source); out=tmp_path/'copy.ipynb'; report=fr.notebook(source,out,[folder])
    n=nbformat.read(out,as_version=4); assert len(n.cells)==3 and n.cells[0].source=='original' and fr.digest(source)==checksum and report['executed'] is False
    compile(n.cells[-1].source,'evidence','exec')


def test_document_shuffle_keeps_whole_groups():
    rows=[{'group':'a'},{'group':'a'},{'group':'b'},{'group':'b'}]
    matrix=np.array([[1.,0.],[1.,0.],[0.,1.],[0.,1.]])
    actual=vf.shuffle_by_document(rows,matrix,17)
    assert np.array_equal(actual,matrix[::-1])
    with pytest.raises(ValueError,match='not constant'):
        vf.shuffle_by_document(rows,np.eye(4),17)


def test_frozen_sequence_pipeline(tmp_path,monkeypatch):
    import random
    rng=random.Random(9)
    rows=[record(i,'train' if i<20 else 'validation' if i<23 else 'test',''.join(rng.choices('ABCD',k=20)),region='R' if i%2 else 'S') for i in range(25)]
    release=tmp_path/'sequences.jsonl'; release.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    approval=tmp_path/'approval.json'; approval.write_text(json.dumps({'training_approved':True,'sha256':pilot.digest(release),'reviewer':'test','checks':dict.fromkeys(pilot.CHECKS,True)}))
    monkeypatch.setattr(lf,'RELEASE_SHA',pilot.digest(release)); monkeypatch.setattr(lf,'APPROVAL_SHA',pilot.digest(approval))
    tr=[r for r in rows if r['partition']=='train']; va=[r for r in rows if r['partition']=='validation']; vocab=pilot.vocabulary(tr); encode,cv=pilot.context_encoder(tr)
    neural=tmp_path/'neural'; neural.mkdir()
    torch.set_num_threads(1)
    for task in lf.TASKS:
        for seed in lf.SEEDS:
            folder=neural/f'{task}-seed-{seed}'; folder.mkdir(); protocol={'task':task,'seed':seed,'window':8,'width':128,'heads':4,'batch':256,'epochs':20,'patience':5,'lr':.001}; results={}
            for mode in lf.MODES:
                model=lf.FrozenTransformer(len(vocab)+2,len(encode({})),8*(2 if task=='restore' else 1),128,4)
                torch.save(model.state_dict(),folder/f'{mode}.pt'); metrics,_=lf.infer(model,pilot.examples(va,vocab,encode,8,task,mode,seed+1),'cpu'); metrics['epoch']=1; results[mode]=metrics; (folder/f'{mode}-history.json').write_text(json.dumps([metrics]))
            (folder/'summary.json').write_text(json.dumps({'release_sha256':lf.RELEASE_SHA,'approval_sha256':lf.APPROVAL_SHA,'code_sha256':pilot.digest(lf.Path(pilot.__file__)),'test_evaluated':False,'protocol':protocol,'vocabulary':vocab,'context_vocabulary':cv,'results':results}))
    plan=tmp_path/'plan.json'; assert len(lf.freeze(release,approval,neural,plan)['jobs'])==18
    dev=tmp_path/'dev'; assert lf.run(release,approval,plan,dev,'cpu')['test_evaluated'] is False
    assert 'lire:23' not in (dev/'rows.csv').read_text()
    from pictoglyphml.knowledge_graph.graph import SCHEMA
    parent=tmp_path/'parent.sqlite3'
    with sqlite3.connect(parent) as db: db.executescript(SCHEMA)
    graph=fr.graph_version(parent,[dev],tmp_path/'graph')
    assert graph['observation_imports'][str(dev)]=={'observations':23,'candidate_edges':90}
    with sqlite3.connect(tmp_path/'graph/knowledge-graph.sqlite3') as db:
        assert db.execute("SELECT count(*) FROM node WHERE kind='LIRETranscriptionObservation'").fetchone()[0]==23
    test=tmp_path/'test'; assert lf.run(release,approval,plan,test,'cpu',True)['test_evaluated'] is True
    assert len((test/'test-results.csv').read_text().splitlines())==21
    with (neural/'next-seed-17/missing.pt').open('ab') as f: f.write(b'changed')
    with pytest.raises(ValueError,match='changed'): lf.verify_plan(plan)


def test_visual_holdout_fixed_ensemble(tmp_path):
    import csv
    from PIL import Image
    from pictoglyphml.models.visual import GlyphCNN
    root=tmp_path/'research'; image_root=root/'releases/hiragana-v1-candidate'; image_root.mkdir(parents=True)
    rows=[]; assignments={}
    for i in range(5):
        assignments[f'g{i}']=i+1
        for label in ('A','B'): rows.append({'id':f'{i}-{label}','label':label,'group':f'g{i}','partition':'train','sha256':'unused','image_path':'unused'})
    image=Image.new('RGB',(12,12),'white'); image.save(image_root/'test.png'); test={'id':'test','label':'A','group':'test-group','partition':'test','sha256':vf.core.digest(image_root/'test.png'),'image_path':'test.png'}
    manifest=tmp_path/'manifest.csv'; vf.write_csv(manifest,[*rows,test])
    jobs=[]
    for fold in range(1,6):
        model=GlyphCNN(2,128)
        with torch.no_grad():
            for parameter in model.parameters(): parameter.zero_()
            model.classifier.bias[0]=2
        checkpoint=tmp_path/f'fold-{fold}.pt'; torch.save({'model':model.state_dict(),'classes':{'A':0,'B':1},'mode':'weighted','epochs':10,'size':96,'embedding':128},checkpoint)
        jobs.append({'fold':fold,'checkpoint':str(checkpoint),'checkpoint_sha256':vf.core.digest(checkpoint)})
    output=tmp_path/'result'; output.mkdir()
    result=vf.holdout(root,manifest,rows,assignments,{'jobs':jobs},output,'cpu')
    assert result['accuracy']==1 and result['mrr']==1 and result['queries']==1
    (image_root/'test.png').write_bytes(b'bad')
    with pytest.raises(ValueError,match='Test checksum mismatch'): vf.holdout(root,manifest,rows,assignments,{'jobs':jobs},output,'cpu')


def test_notebook_execution_switch_guard(tmp_path):
    import nbformat
    source=tmp_path/'main.ipynb'; nbformat.write(nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell('RUN_GPU_QUEUE = True')]),source)
    with pytest.raises(ValueError,match='not explicitly disabled'): fr.execute_notebook(source,tmp_path/'executed.ipynb',tmp_path)
