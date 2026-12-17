import csv
import json
import sqlite3

import pytest

from pictoglyphml.knowledge_graph.graph import Graph, SCHEMA
from pictoglyphml.knowledge_graph.review import allocate, register, submit


def test_allocation_and_consensus(tmp_path):
    database=tmp_path/'graph.sqlite3'
    with sqlite3.connect(database) as db:
        db.executescript(SCHEMA)
        graph=Graph(db)
        for i in range(3):
            doc=graph.node('Manuscript',(i,),partition='validation')
            assertion=graph.node('MetadataAssertion',(i,),field='representation',value='printed')
            graph.edge(doc,'HAS_ASSERTION',assertion)
    output=tmp_path/'tasks.csv'
    allocate(database,output,5)
    tasks=list(csv.DictReader(output.open()))
    assert sum(t['bucket']=='targeted' for t in tasks)==4
    assert sum(t['bucket']=='audit' for t in tasks)==1
    task=tasks[0]['task_id']
    reviewers=[register(database,f'expert-{i}',institution,'operator checked credentials') for i,institution in enumerate(('A','a','B','C','D'))]
    for r in reviewers[:3]:
        assert submit(database,task,r,'Printed','catalogue')=='pending'
    assert submit(database,task,reviewers[3],' printed ','catalogue')=='agreement_candidate'
    with pytest.raises(ValueError,match='already contributed'):
        submit(database,task,reviewers[3],'printed','catalogue')
    assert submit(database,task,reviewers[4],'handwritten','catalogue')=='conflicting'
    with sqlite3.connect(database) as db:
        assert db.execute("SELECT count(*) FROM node WHERE kind='ReviewContribution'").fetchone()[0]==5
        assert db.execute("SELECT count(*) FROM node WHERE kind='MetadataAssertion'").fetchone()[0]==3
        assert all(not json.loads(p)['training_eligible'] for p, in db.execute("SELECT properties FROM node WHERE kind='ReviewAssessment'"))
        assert not db.execute('PRAGMA foreign_key_check').fetchall()
