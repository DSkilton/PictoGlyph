import csv
import gzip
import json
import sqlite3

import pytest

from pictoglyphml.datasets.leakage_audit import CONTEXT_FEATURES, Release, ReleaseSpec, audit, context_audit, digest, graph_audit


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fixture(tmp_path):
    specs = []
    for name in ('modern', 'historical'):
        records = [dict(id=f'{name}-{p}', sha256=__import__('hashlib').sha256(f'{name}-{p}'.encode()).hexdigest(), group=f'{name}-{p}', partition=p, label='A', training_approved='true', source_member=f'{p}.jpg', source_archive=name) for p in ('train','validation','test')]
        path = tmp_path / 'releases' / name / 'manifest.csv'
        write_csv(path, records)
        specs.append(ReleaseSpec(name,digest(path)))
    context = tmp_path / 'context.csv'
    context_rows = [dict(id=r['id'],sha256=r['sha256'],**dict.fromkeys(CONTEXT_FEATURES,'printed'),reviewer='DS',evidence='catalogue') for r in records[:2]]
    write_csv(context,context_rows)
    graph = tmp_path / 'graph.sqlite3'
    with sqlite3.connect(graph) as db:
        db.executescript('CREATE TABLE node(id,kind,properties);CREATE TABLE edge(source,target,relation,properties);')
        for r in records[:2]:
            db.execute('INSERT INTO node VALUES (?,?,?)',(r['group'],'Manuscript',json.dumps(dict(group=r['group'],partition=r['partition'],release_sha256=specs[1].sha256))))
            db.execute('INSERT INTO node VALUES (?,?,?)',(r['id']+'-observation','ObservationReference',json.dumps(dict(record_id=r['id'],partition=r['partition'],crop_sha256=r['sha256'],release_sha256=specs[1].sha256))))
        db.execute('INSERT INTO node VALUES (?,?,?)',('label','PublisherLabel',json.dumps(dict(label='A',release_sha256=specs[1].sha256))))
        db.execute('INSERT INTO edge VALUES (?,?,?,?)',('historical-train','label','TRAIN_LABEL_FREQUENCY',json.dumps(dict(count=1,partition='train'))))
    reserved=tmp_path/'reserved.csv.gz'
    with gzip.open(reserved,'wt') as stream:
        stream.write('status,sha256\nHASHED,'+'f'*64+'\n')
    return specs,records,context,context_rows,graph,reserved


def test_clean_audit(tmp_path):
    specs,_,context,_,graph,reserved=fixture(tmp_path)
    result=audit(tmp_path,context,graph,reserved,tmp_path/'annotations'/'audit',specs,digest(reserved))
    assert result['status']=='STRUCTURAL_CHECKS_PASSED'
    assert result['graph']['train_frequency_edges_verified']==1
    assert result['test_images_read']==0


def test_reject_holdout_context_and_graph(tmp_path):
    specs,records,context,rows,graph,_=fixture(tmp_path)
    release=Release(tmp_path/'releases'/'historical'/'manifest.csv',specs[1])
    rows.append(dict(rows[0],id=records[2]['id'],sha256=records[2]['sha256']))
    write_csv(context,rows)
    with pytest.raises(ValueError,match='test'):
        context_audit(context,release)
    with sqlite3.connect(graph) as db:
        db.execute('UPDATE edge SET source=?',('historical-validation',))
    with pytest.raises(ValueError,match='Non-training'):
        graph_audit(graph,release)


def test_cross_partition_and_manifest_pin(tmp_path):
    specs,records,_,_,_,_=fixture(tmp_path)
    path=tmp_path/'releases'/'historical'/'manifest.csv'
    records[1]['sha256']=records[0]['sha256']
    records[1]['group']=records[0]['group']
    write_csv(path,records)
    with pytest.raises(ValueError,match='hash mismatch'):
        Release(path,specs[1])
    release=Release(path,ReleaseSpec('historical',digest(path)))
    assert release.issues['cross_partition_hashes']==1
    assert release.issues['cross_partition_groups']==1
