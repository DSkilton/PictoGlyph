import csv
import json
import sqlite3

import numpy as np
import pytest

from pictoglyphml.knowledge_graph.retrieval import TrainingGraph, digest


def fixture(tmp_path):
    manifest = [{'id': str(i), 'partition': part, 'group': group, 'label': label, 'sha256': str(i)} for i, (part, group, label) in enumerate([('train','A','a'),('train','A','a'),('train','A','b'),('train','B','b'),('train','B','b'),('validation','C','a'),('validation','D','b'),('test','E','a')])]
    context = tmp_path/'context.csv'
    representations = {'A':'printed','B':'handwritten','C':'printed','D':'handwritten'}
    with context.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['id','sha256','representation','reviewer','evidence'])
        writer.writeheader()
        for r in manifest[:-1]:
            writer.writerow({'id':r['id'], 'sha256':r['sha256'], 'representation':representations[r['group']], 'reviewer':'reviewer', 'evidence':'catalogue'})
    path = tmp_path/'graph.sqlite3'
    with sqlite3.connect(path) as db:
        db.executescript('CREATE TABLE node(id TEXT PRIMARY KEY, kind TEXT, properties TEXT); CREATE TABLE edge(source TEXT, relation TEXT, target TEXT, properties TEXT);')
        def node(i,k,**p): db.execute('INSERT INTO node VALUES(?,?,?)',(i,k,json.dumps(p)))
        def edge(a,r,b,**p): db.execute('INSERT INTO edge VALUES(?,?,?,?)',(a,r,b,json.dumps(p)))
        node('source','ContextEvidence',context_sha256=digest(context))
        for g,rep in representations.items():
            node(g,'Manuscript',group=g,partition='train' if g in 'AB' else 'validation',release_sha256='release')
            node(g+'rep','MetadataAssertion',field='representation',value=rep,status='reviewed_catalogue_assertion')
            edge(g,'HAS_ASSERTION',g+'rep')
            edge(g+'rep','SUPPORTED_BY','source')
        for label in 'ab': node(label,'PublisherLabel',label=label,release_sha256='release')
        for g,l,c in [('A','a',2),('A','b',1),('B','b',2)]: edge(g,'TRAIN_LABEL_FREQUENCY',l,count=c,partition='train')
    return path, manifest, context


def test_graph_scores(tmp_path):
    path, manifest, context = fixture(tmp_path)
    graph = TrainingGraph.load(path, manifest, 'release', context)
    score, _ = graph.scores(['C','D'],'graph')
    assert score[0,0] > 0 > score[0,1]
    assert score[1,1] > 0 > score[1,0]
    shuffled, _ = graph.scores(['C','D'],'graph-shuffled')
    np.testing.assert_array_equal(score[::-1], shuffled)
    direct, _ = graph.scores(['C','D'],'representation')
    np.testing.assert_array_equal(direct, [[1,-1],[-1,1]])
    graph.representation['C'] = ''
    assert not graph.scores(['C','D'],'graph')[0][0].any()


def test_reject_leakage_and_changed_counts(tmp_path):
    path, manifest, context = fixture(tmp_path)
    with sqlite3.connect(path) as db:
        db.execute('INSERT INTO edge VALUES(?,?,?,?)',('C','TRAIN_LABEL_FREQUENCY','a',json.dumps({'partition':'train','count':1})))
    with pytest.raises(ValueError, match='Non-training'):
        TrainingGraph.load(path, manifest, 'release', context)
    with sqlite3.connect(path) as db:
        db.execute("DELETE FROM edge WHERE source='C' AND relation='TRAIN_LABEL_FREQUENCY'")
        db.execute("UPDATE edge SET properties=? WHERE source='A' AND target='a'",(json.dumps({'partition':'train','count':3}),))
    with pytest.raises(ValueError, match='frequencies'):
        TrainingGraph.load(path, manifest, 'release', context)
