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


from pictoglyphml.evaluation import expert_ablation as ab


def test_cache_and_ablation(tmp_path, monkeypatch):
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
    ablation = root/'ablation'
    ab.run(config, ablation, ['cnn','hybrid'], context, 2, 50, 2, [0., .25], 'all', prior_report=output)
    report = json.loads((ablation/'report.json').read_text())
    assert report['combinations'] == 7 and report['extra_image_only_control'] == 1 and not report['test_evaluated']
    cache = torch.load(ablation/'expert-probabilities.pt', weights_only=True)
    assert cache['probabilities'].shape == (12, 3, 2) and '8' not in cache['ids']
    original = list(csv.DictReader((output/'gate-comparison.csv').open()))
    subset = list(csv.DictReader((ablation/'subset-comparison.csv').open()))
    for r in original:
        if r['method'] != 'soft_gate':
            continue
        identifier = 'cnn+hybrid+metadata_prior' if r['suite'] == 'with_metadata' else 'cnn+hybrid|image-quality-only'
        compare = next(s for s in subset if s['subset'] == identifier and s['method'] == 'soft_gate' and s['fraction'] == r['fraction'])
        assert float(compare['accuracy']) == pytest.approx(float(r['accuracy']))
    for fold in json.loads((ablation/'subset-folds.json').read_text()):
        assert fold['held_out_group'] not in fold['fit_groups']
    ab.run(config, root/'reuse', [], None, 2, 50, 2, [0.], 'leave-one-out', cache_path=ablation/'expert-probabilities.pt')
    assert (root/'reuse'/'report.json').is_file()
    cache['test_evaluated'] = True
    with pytest.raises(ValueError, match='scope'):
        ab.validate_cache(cache)


def test_subset_counts():
    assert len(ab.subsets(6, 'all')) == 63
    assert len(ab.subsets(6, 'leave-one-out')) == 13
    assert len(ab.subsets(6, 'pairs')) == 28
    assert len(set(ab.subsets(3, 'pairs'))) == 7
