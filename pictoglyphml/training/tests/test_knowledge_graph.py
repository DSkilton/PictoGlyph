import csv
import json
import sqlite3
from pathlib import Path

import pytest

from pictoglyphml.knowledge_graph.graph import build, digest, export_postgres, review


def write(path, records):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for record in records for k in record)))
        writer.writeheader()
        writer.writerows(records)


def fixture(tmp):
    manifest, context, folder = tmp/'manifest.csv', tmp/'context.csv', tmp/'damage'
    folder.mkdir()
    records = [{'id': name, 'sha256': str(i)*64, 'label': label, 'group': group, 'partition': partition} for i, (name, label, group, partition) in enumerate([('train-a', 'a', 'training', 'train'), ('train-b', 'b', 'training', 'train'), ('val-a', 'a', 'validation-a', 'validation'), ('val-b', 'b', 'validation-b', 'validation'), ('secret', 'a', 'heldout', 'test')], 1)]
    write(manifest, records)
    write(context, [{'id': r['id'], 'sha256': r['sha256'], 'representation': 'printed', 'reviewer': 'DS', 'evidence': 'catalogue source'} for r in records[:-1]])
    sample = records[2:4]
    write(folder/'validation-sample.csv', sample)
    models = ('cnn', 'hybrid')
    fractions = (0., .5)
    predictions, routes, ranks = [], [], []
    for r in sample:
        for fraction in fractions:
            base = {'fraction': fraction, 'id': r['id'], 'group': r['group'], 'label': r['label']}
            for suite in ('visual', 'with_metadata'):
                names = list(models) + (['metadata_prior'] if suite == 'with_metadata' else [])
                routes.append({'suite': suite, 'fraction': fraction, 'id': r['id'], 'group': r['group'], 'selected_expert': names[0], **{f'weight_{name}': 1/len(names) for name in names}})
                for method in (*names, 'soft_gate'):
                    predictions.append({'suite': suite, 'method': method, **base, 'predicted': r['label'], 'correct': True})
            for mode in ('visual', 'context'):
                ranks.append({**base, 'mode': mode, 'rank': 1, 'nearest_id': 'train-'+r['label']})
    write(folder/'gate-predictions.csv', predictions)
    write(folder/'gate-routing.csv', routes)
    write(folder/'damage-context-ranks.csv', ranks)
    report = {'status': 'COMPLETE', 'test_evaluated': False, 'sample_sha256': digest(folder/'validation-sample.csv'), 'context_sha256': digest(context), 'sample_count': len(sample), 'fractions': fractions, 'seed': 17, 'experts': [{'job_id': name, 'release_sha256': digest(manifest), 'checkpoint_sha256': str(i)*64} for i, name in enumerate(models, 1)]}
    (folder/'report.json').write_text(json.dumps(report))
    return manifest, context, folder


def test_graph_and_review(tmp_path):
    manifest, context, folder = fixture(tmp_path)
    output = tmp_path/'graph'
    build(manifest, context, folder, output)
    database = output/'knowledge-graph.sqlite3'
    with sqlite3.connect(database) as db:
        assert db.execute("SELECT count(*) FROM node WHERE kind='Prediction'").fetchone()[0] == 20
        assert db.execute("SELECT count(*) FROM edge WHERE relation='WEIGHTED_EXPERT'").fetchone()[0] == 20
        assert db.execute("SELECT count(*) FROM edge WHERE relation='NEAREST_TRAIN_REFERENCE'").fetchone()[0] == 8
        assert db.execute("SELECT count(*) FROM node WHERE properties LIKE '%heldout%' OR properties LIKE '%secret%'").fetchone()[0] == 0
        observation = db.execute("SELECT id FROM node WHERE kind='ObservationReference' AND json_extract(properties,'$.record_id')='val-a'").fetchone()[0]
        train = db.execute("SELECT id FROM node WHERE kind='ObservationReference' AND json_extract(properties,'$.record_id')='train-a'").fetchone()[0]
    with pytest.raises(ValueError, match='validation analysis only'):
        review(database, train, 'DS', 'ambiguous', 'inspect')
    review(database, observation, 'DS', 'propose_correction', 'inspect strokes', 'b')
    with sqlite3.connect(database) as db:
        assert db.execute("SELECT json_extract(properties,'$.training_eligible') FROM node WHERE kind='HumanReview'").fetchone()[0] == 0
        assert db.execute("SELECT count(*) FROM edge WHERE relation='HAS_PUBLISHER_LABEL'").fetchone()[0] == 4
        assert not db.execute('PRAGMA foreign_key_check').fetchall()
    export_postgres(database, output/'graph.sql')
    assert 'COPY staging_node' in (output/'graph.sql').read_text()
    assert 'Graph identity conflict' in (output/'graph.sql').read_text()


def test_reject_holdout_and_hash(tmp_path):
    manifest, context, folder = fixture(tmp_path)
    records = list(csv.DictReader(context.open()))
    records.append({'id': 'secret', 'sha256': '5'*64, 'representation': 'printed', 'reviewer': 'DS', 'evidence': 'bad'})
    write(context, records)
    with pytest.raises(ValueError, match='hash mismatch'):
        build(manifest, context, folder, tmp_path/'bad-hash')
    report = json.loads((folder/'report.json').read_text())
    report['context_sha256'] = digest(context)
    (folder/'report.json').write_text(json.dumps(report))
    with pytest.raises(ValueError, match='Invalid context identity or partition'):
        build(manifest, context, folder, tmp_path/'bad-holdout')
    assert not (tmp_path/'bad-holdout'/'knowledge-graph.sqlite3').exists()


def test_reject_invalid_gate(tmp_path):
    manifest, context, folder = fixture(tmp_path)
    records = list(csv.DictReader((folder/'gate-routing.csv').open()))
    records[0]['weight_cnn'] = '0.9'
    write(folder/'gate-routing.csv', records)
    with pytest.raises(ValueError, match='Invalid gate weights'):
        build(manifest, context, folder, tmp_path/'bad-gate')


def test_ablation_evidence(tmp_path):
    manifest, context, folder = fixture(tmp_path)
    original = json.loads((folder/'report.json').read_text())
    original['per_class'] = 50
    (folder/'report.json').write_text(json.dumps(original))
    ablation = tmp_path/'ablation'
    ablation.mkdir()
    names = ['cnn', 'hybrid', 'metadata_prior']
    report = {**original, 'names': names, 'samples': 2, 'prior_report': str(folder), 'cache_sha256': '0'*64, 'combinations': 1, 'extra_image_only_control': 1}
    (ablation/'report.json').write_text(json.dumps(report))
    records = []
    for subset, members, policy in [('+'.join(names), names, 'image-and-availability'), ('cnn+hybrid|image-quality-only', names[:2], 'image-only')]:
        for fraction in original['fractions']:
            for method in ('uniform', 'confidence_router', 'fold_best_fixed', 'soft_gate', 'hard_gate'):
                records.append({'subset': subset, 'expert_count': len(members), 'quality_policy': policy, 'fraction': fraction, 'method': method, 'accuracy': .5, 'balanced_accuracy': .5, 'macro_f1': .5, 'val_loss': .7, 'oracle_accuracy': 1})
    write(ablation/'subset-comparison.csv', records)
    output = tmp_path/'graph-ablation'
    build(manifest, context, folder, output, ablation)
    with sqlite3.connect(output/'knowledge-graph.sqlite3') as db:
        assert db.execute("SELECT count(*) FROM node WHERE kind='ExpertSubset'").fetchone()[0] == 2
        assert db.execute("SELECT count(*) FROM node WHERE kind='SubsetMeasurement'").fetchone()[0] == 20
