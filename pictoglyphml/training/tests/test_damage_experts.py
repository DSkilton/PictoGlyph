import csv
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from pictoglyphml.evaluation import damage_experts as module
from pictoglyphml.training.queue.configuration import QueueConfiguration
from pictoglyphml.training.queue.integrity import digest
from pictoglyphml.models.visual import GlyphCNN
from pictoglyphml.models.specialist import ModelConfig, SpecialistModel


def test_fold_isolation():
    torch.set_num_threads(2)
    p = torch.rand(12, 3, 2, generator=torch.Generator().manual_seed(17)).softmax(2)
    quality = torch.rand(12, 5)
    labels = torch.tensor([0, 1]*6)
    groups = ['a']*4 + ['b']*4 + ['c']*4
    w, fixed, folds = module.crossfit(p, quality, labels, groups)
    changed = labels.clone()
    changed[:4] = 1 - changed[:4]
    w2, fixed2, _ = module.crossfit(p, quality, changed, groups)
    assert torch.equal(w[:4], w2[:4]) and torch.equal(fixed[:4], fixed2[:4])
    assert torch.allclose(w.sum(1), torch.ones(12))
    assert all(f['held_out_group'] not in f['fit_groups'] for f in folds)
    assert all(torch.allclose(v.sum(1), torch.ones(12)) for v in module.predictions(p, w, fixed).values())
    with pytest.raises(ValueError, match='disjoint'):
        module.fit_gate(p, quality, labels, groups, torch.tensor([0]), torch.tensor([1]))


def test_metadata_and_quality():
    ref = [{'group': 't1'}, {'group': 't2'}]
    query = [{'group': 'v1'}, {'group': 'v2'}]
    train = {'t1': ('printed_text', '', None), 't2': ('handwritten_text', '', None)}
    val = {'v1': ('printed_text', '', None), 'v2': ('handwritten_text', '', None)}
    p = module.metadata_probabilities(ref, query, torch.tensor([0, 1]), train, val, 2)
    assert p.argmax(1).tolist() == [0, 1]
    assert torch.allclose(p.sum(1), torch.ones(2))
    q = module.observable_quality(torch.ones(2, 3, 8, 8))
    assert q.shape == (2, 5) and torch.equal(q[:, 0], torch.ones(2))
    assert not q[:, 1:].any()


def test_end_to_end(tmp_path, monkeypatch):
    torch.set_num_threads(2)
    root = tmp_path/'research'
    images = root/'images'
    images.mkdir(parents=True)
    config = QueueConfiguration(root, Path(__file__).resolve().parents[3])
    rows = []
    for i, (partition, group) in enumerate([('train','t1'),('train','t2'),('validation','a'),('validation','a'),('validation','b'),('validation','b'),('validation','c'),('validation','c'),('test','holdout')]):
        path = images/f'{i}.png'
        if partition != 'test':
            Image.new('RGB', (32, 32), (i*20, 20, 20)).save(path)
        rows.append({'id': str(i), 'partition': partition, 'group': group, 'label': 'ab'[i%2], 'image_path': path.name, 'sha256': digest(path) if path.exists() else 'unused'})
    manifest = root/'manifest.csv'
    module.write_csv(manifest, rows)
    context = root/'context.csv'
    module.write_csv(context, [{'id': r['id'], 'sha256': r['sha256'], 'representation': 'printed_text' if r['group'] in {'t1','a'} else 'handwritten_text', 'reviewer': 'fixture', 'evidence': 'fixture'} for r in rows if r['partition'] != 'test'])
    jobs, items = [], {}
    classes = {'a': 0, 'b': 1}
    source = {f'pictoglyphml/{name}': digest(config.repository/f'pictoglyphml/{name}') for name in ['configuration/learning.py', 'training/visual_research/data.py', 'models/visual.py', 'models/specialist.py']}
    for name, trainer in [('cnn', 'visual'), ('hybrid', 'specialist')]:
        folder = root/'checkpoints'/name
        folder.mkdir(parents=True)
        settings = {'size': 32, 'variant': 'rgb', 'classes': classes, 'embedding_dim': 8}
        state = {'epoch': 1}
        if trainer == 'visual':
            model = GlyphCNN(2, 8)
        else:
            cfg = ModelConfig(2, architecture='hybrid', size=32, width=32, depth=1, heads=2, embedding=8)
            model = SpecialistModel(cfg)
            settings['model'] = asdict(cfg)
            state.update(config=asdict(cfg), classes=classes, release_sha256=digest(manifest))
        state['model'] = model.state_dict()
        torch.save(state, folder/'best.pt')
        vector_path = folder/'vectors.npz'
        np.savez(vector_path, ids=np.array([r['id'] for r in rows[:-1]]), vectors=np.arange(1, 65, dtype=np.float32).reshape(8, 8))
        job = {'id': name, 'trainer': trainer, 'status': 'COMPLETED', 'approval': {'image_root': str(images), 'code_sha256': source}}
        jobs.append(job)
        items[name] = {'settings': settings, 'folder': folder, 'vector_path': vector_path, 'vector_key': 'vectors', 'manifest': manifest, 'summary': {'job_id': name, 'checkpoint_sha256': digest(folder/'best.pt'), 'vectors_sha256': digest(vector_path), 'release_sha256': digest(manifest), 'best_epoch': 1}}
    monkeypatch.setattr(module, 'snapshot', lambda c: jobs)
    monkeypatch.setattr(module, 'completed_run', lambda c, j: items[j['id']])
    output = root/'output'
    module.run(config, output, ['cnn','hybrid'], context, 2, 50, 2, [0., .25])
    report = json.loads((output/'report.json').read_text())
    assert report['status'] == 'COMPLETE' and report['test_evaluated'] is False and report['sample_count'] == 6
    with (output/'damage-context.csv').open() as stream:
        assert len(list(csv.DictReader(stream))) == 8
    with (output/'gate-predictions.csv').open() as stream:
        assert all(r['id'] in {'2','3','4','5','6','7'} for r in csv.DictReader(stream))
    folds = json.loads((output/'gate-folds.json').read_text())
    assert len(folds) == 6 and all(f['held_out_group'] not in f['fit_groups'] for f in folds)
