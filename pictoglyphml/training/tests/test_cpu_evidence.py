import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from pictoglyphml.knowledge_graph.consolidation import consolidate
from pictoglyphml.experiments.lire_geometry import representations, run
from pictoglyphml.training.sequence.pilot import CHECKS, digest

SCHEMA = '''CREATE TABLE node (id TEXT PRIMARY KEY, kind TEXT NOT NULL, properties TEXT NOT NULL); CREATE TABLE edge (id TEXT PRIMARY KEY, source TEXT NOT NULL REFERENCES node(id), relation TEXT NOT NULL, target TEXT NOT NULL REFERENCES node(id), properties TEXT NOT NULL);'''


def graph(path, extra, conflict=False):
    path.parent.mkdir()
    with sqlite3.connect(path) as db:
        db.executescript(SCHEMA)
        db.executemany('INSERT INTO node VALUES (?,?,?)',[('shared','Original','{"conflict":true}' if conflict else '{}'),(extra,'New','{}')])
        db.execute('INSERT INTO edge VALUES (?,?,?,?,?)',(extra+'-edge','shared','HAS',extra,'{}'))
    return path


def release(tmp):
    folder = tmp/'release'
    folder.mkdir()
    path, approval = folder/'sequences.jsonl', folder/'approval.json'
    texts = ['ABABACA','ABACABA','ACABACA','BABCABA','CABABCA','ABCABCA','CBACABA','BCABACA','ACABCAB','CABCABA','ZZZZZZZ']
    rows = [dict(id=str(i), group=str(i), partition='train' if i<8 else 'validation' if i<10 else 'test', signs=list(t), source='synthetic', reading_order_verified=True, context=dict(region='a' if i%2 else 'b', material=None, date_start=i, date_end=i+10, language='Latin')) for i,t in enumerate(texts)]
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    approval.write_text(json.dumps(dict(sha256=digest(path), training_approved=True, reviewer='synthetic test', checks=dict.fromkeys(CHECKS,True))))
    return path,approval,rows


def evidence(tmp,path,approval):
    files=[]
    for task,modes in [('next',['unigram','bigram','trigram']),('restore',['unigram','bigram','trigram','bidirectional'])]:
        target=12 if task=='next' else 10
        values=dict(targets=target,supported=target,coverage=1,top1_all=.2,top5_all=.5,top10_all=.7,mrr_all=.4)
        folder=tmp/task; folder.mkdir(); p=folder/'summary.json'; p.write_text(json.dumps(dict(task=task,partition='validation',test_evaluated=False,release_sha256=digest(path),approval_sha256=digest(approval),results={m:values for m in modes}))); files.append(p)
    return files


def test_merge(tmp_path):
    a=graph(tmp_path/'a'/'graph.db','a'); b=graph(tmp_path/'b'/'graph.db','b'); p,q,_=release(tmp_path); summaries=evidence(tmp_path,p,q)
    before=[digest(a),digest(b)]
    report=consolidate(a,b,p,q,summaries,tmp_path/'out')
    assert report['union']['node']['union']==3
    assert report['final']=={'node':13,'edge':11}
    assert [digest(a),digest(b)]==before
    with sqlite3.connect(tmp_path/'out'/'knowledge-graph.sqlite3') as db:
        assert db.execute('PRAGMA foreign_key_check').fetchall()==[]
        assert db.execute("SELECT COUNT(*) FROM node WHERE kind='SequenceStatisticalMeasurement'").fetchone()[0]==7


def test_conflict(tmp_path):
    a=graph(tmp_path/'a'/'graph.db','a'); b=graph(tmp_path/'b'/'graph.db','b',True); p,q,_=release(tmp_path); summaries=evidence(tmp_path,p,q)
    with pytest.raises(ValueError,match='Conflicting'):
        consolidate(a,b,p,q,summaries,tmp_path/'out')
    assert not (tmp_path/'out').exists()


def test_bad_evidence(tmp_path):
    a=graph(tmp_path/'a'/'graph.db','a'); b=graph(tmp_path/'b'/'graph.db','b'); p,q,_=release(tmp_path); summaries=evidence(tmp_path,p,q)
    d=json.loads(summaries[0].read_text()); d['test_evaluated']=True; summaries[0].write_text(json.dumps(d))
    with pytest.raises(ValueError,match='Unexpected statistical'):
        consolidate(a,b,p,q,summaries,tmp_path/'out')
    assert not (tmp_path/'out').exists()


def test_representations(tmp_path):
    _,_,rows=release(tmp_path); dev,mat=representations(rows)
    assert len(dev)==10 and all(r['partition']!='test' for r in dev)
    changed=[dict(r,signs=list('QQQQQQQ')) if r['partition']=='test' else r for r in rows]
    _,other=representations(changed)
    for key in mat:
        np.testing.assert_allclose(mat[key],other[key])


def test_html(tmp_path):
    p,q,_=release(tmp_path)
    report=run(p,q,tmp_path/'out',limit=10,nonlinear=False)
    assert report['sample_rows']==10 and len(report['projections'])==3
    for stem in report['projections']:
        assert (tmp_path/'out'/f'{stem}.html').stat().st_size>100000
        assert len((tmp_path/'out'/f'{stem}.csv').read_text().splitlines())==11
