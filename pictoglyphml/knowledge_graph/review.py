from __future__ import annotations

import argparse
import csv
import json
import random
import sqlite3
import unicodedata
from collections import defaultdict
from pathlib import Path

from .graph import FIELDS, Graph, canonical, require

TARGET_SHARE = 0.8
REQUIRED_REVIEWERS = 3
SEED = 17


def normalise(value):
    return ' '.join(unicodedata.normalize('NFKC', value).casefold().split())


def connect(path):
    require(path.is_file(), 'Existing knowledge graph required')
    return sqlite3.connect(path)


def candidates(db):
    result = []
    assertions = defaultdict(lambda: defaultdict(set))
    for source, payload in db.execute("SELECT e.source,n.properties FROM edge e JOIN node n ON n.id=e.target WHERE e.relation='HAS_ASSERTION' AND n.kind='MetadataAssertion'"):
        row = json.loads(payload)
        assertions[source][row['field']].add(row['value'])
    for identifier, payload in db.execute("SELECT id,properties FROM node WHERE kind='Manuscript' ORDER BY id"):
        for field in FIELDS:
            values = sorted(assertions[identifier][field])
            result.append((identifier, field, 'missing' if not values else 'conflicting' if len(values)>1 else 'audit', values, json.loads(payload)['partition']))
    query = """SELECT o.id,o.properties, MAX(CASE WHEN json_extract(p.properties,'$.agrees_with_publisher')=0 THEN 1 ELSE 0 END)
    FROM node o JOIN edge d ON d.target=o.id AND d.relation='DERIVED_FROM'
    JOIN node v ON v.id=d.source AND json_extract(v.properties,'$.fraction')=0
    JOIN edge e ON e.source=v.id AND e.relation='HAS_PREDICTION' JOIN node p ON p.id=e.target
    WHERE o.kind='ObservationReference' AND p.kind='Prediction' GROUP BY o.id,o.properties ORDER BY o.id"""
    for identifier, payload, disagrees in db.execute(query):
        labels = [json.loads(p)['label'] for p, in db.execute("SELECT n.properties FROM edge e JOIN node n ON n.id=e.target WHERE e.source=? AND e.relation='HAS_PUBLISHER_LABEL'", (identifier,))]
        result.append((identifier, 'publisher_label', 'model_disagreement' if disagrees else 'audit', labels, json.loads(payload)['partition']))
    return result


def allocate(database, output, count, seed=SEED):
    require(count>=5 and count%5==0, 'Choose a batch size divisible by five, at least five')
    with connect(database) as db:
        graph = Graph(db)
        db.execute('BEGIN IMMEDIATE')
        already = {(json.loads(p)['target'], json.loads(p)['field']) for p, in db.execute("SELECT properties FROM node WHERE kind='ReviewTask'")}
        pools = {'targeted': [], 'audit': []}
        for row in candidates(db):
            if row[:2] not in already:
                pools['audit' if row[2]=='audit' else 'targeted'].append(row)
        rng = random.Random(seed)
        for pool in pools.values():
            rng.shuffle(pool)
        target_count = int(count*TARGET_SHARE)
        require(len(pools['targeted'])>=target_count and len(pools['audit'])>=count-target_count, 'Insufficient distinct candidates for exact 80/20 allocation')
        selected = [('targeted', r) for r in pools['targeted'][:target_count]] + [('audit', r) for r in pools['audit'][:count-target_count]]
        rng.shuffle(selected)
        tasks = []
        for bucket, (target, field, reason, values, partition) in selected:
            task = graph.node('ReviewTask', (target, field), target=target, field=field, reason=reason, bucket=bucket, existing_values=values, partition=partition, training_eligible=False, seed=seed)
            graph.edge(task, 'REVIEWS', target)
            tasks.append(dict(task_id=task, target=target, field=field, reason=reason, bucket=bucket, partition=partition, existing_values=canonical(values)))
        with output.open('x', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(tasks[0]))
            writer.writeheader()
            writer.writerows(tasks)
    print(f'Allocated {target_count} targeted and {count-target_count} audit tasks: {output}')


def register(database, reviewer, institution, evidence):
    require(all(x.strip() for x in (reviewer, institution, evidence)), 'Operator-approved reviewer, institution identifier and verification evidence required')
    with connect(database) as db:
        graph = Graph(db)
        identifier = graph.node('ApprovedReviewer', (normalise(reviewer),), reviewer=reviewer, institution=normalise(institution), verification_evidence=evidence, verification_method='operator-attested', authenticated=False)
    print(identifier)
    return identifier


def submit(database, task, reviewer, proposed_value, evidence):
    require(normalise(proposed_value) and evidence.strip(), 'An assertion and evidence are required')
    with connect(database) as db:
        graph = Graph(db)
        db.execute('BEGIN IMMEDIATE')
        task_row = db.execute("SELECT properties FROM node WHERE id=? AND kind='ReviewTask'", (task,)).fetchone()
        reviewer_row = db.execute("SELECT properties FROM node WHERE id=? AND kind='ApprovedReviewer'", (reviewer,)).fetchone()
        require(task_row and reviewer_row, 'Unknown task or operator-approved reviewer')
        task_props, reviewer_props = json.loads(task_row[0]), json.loads(reviewer_row[0])
        require(not db.execute("SELECT 1 FROM node WHERE kind='ReviewContribution' AND json_extract(properties,'$.task')=? AND json_extract(properties,'$.reviewer')=?", (task,reviewer)).fetchone(), 'Reviewer has already contributed to this task')
        contribution = graph.node('ReviewContribution', (task, reviewer), task=task, reviewer=reviewer, institution=reviewer_props['institution'], value=proposed_value, normalised_value=normalise(proposed_value), evidence=evidence, training_eligible=False)
        graph.edge(contribution, 'RESPONDS_TO', task)
        graph.edge(contribution, 'CONTRIBUTED_BY', reviewer)
        votes = defaultdict(lambda: defaultdict(list))
        for identifier, payload in db.execute("SELECT id,properties FROM node WHERE kind='ReviewContribution' AND json_extract(properties,'$.task')=?", (task,)):
            props = json.loads(payload)
            votes[props['normalised_value']][props['institution']].append(identifier)
        qualifying = [v for v, institutions in votes.items() if len(institutions)>=REQUIRED_REVIEWERS]
        status = 'agreement_candidate' if len(votes)==1 and len(qualifying)==1 else 'conflicting' if len(votes)>1 else 'pending'
        assessment = graph.node('ReviewAssessment', (task, sorted(i for institutions in votes.values() for ids in institutions.values() for i in ids)), task=task, status=status, agreed_value=qualifying[0] if status=='agreement_candidate' else None, institution_counts={v:len(inst) for v,inst in votes.items()}, comparison='normalised exact text; semantic equivalence not established', training_eligible=False, partition=task_props['partition'])
        graph.edge(assessment, 'ASSESSES', task)
        for institutions in votes.values():
            for ids in institutions.values():
                for identifier in ids:
                    graph.edge(assessment, 'SUPPORTED_BY', identifier)
    print(status)
    return status


def main():
    parser = argparse.ArgumentParser(description='Evidence-only graph review workflow; operator CLI, not public authentication')
    commands = parser.add_subparsers(dest='action', required=True)
    for name in ('allocate','register','submit'):
        command = commands.add_parser(name)
        command.add_argument('--database',type=Path,required=True)
        if name=='allocate':
            command.add_argument('--output',type=Path,required=True)
            command.add_argument('--count',type=int,default=100)
            command.add_argument('--seed',type=int,default=SEED)
        else:
            for field in (('reviewer','institution','evidence') if name=='register' else ('task','reviewer','value','evidence')):
                command.add_argument('--'+field,required=True)
    args=parser.parse_args()
    if args.action=='allocate':
        allocate(args.database,args.output,args.count,args.seed)
    elif args.action=='register':
        register(args.database,args.reviewer,args.institution,args.evidence)
    else:
        submit(args.database,args.task,args.reviewer,args.value,args.evidence)


if __name__=='__main__':
    main()
